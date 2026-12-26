"""Check the sparse sampler's code generation and real projection data."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.sampler import byte_sampler, fused_byte_sampler, fused_sampler, patch_sampler  # noqa: E402
from tilelang.hexagon.runtime.session import Session, lower_kernels  # noqa: E402
from tilelang.hexagon.runtime.sequence import Run  # noqa: E402


@pytest.mark.parametrize("rows, workers", [(900, 4), (100, 6)])
def test_dma_sampler(rows, workers):
    with pytest.raises(ValueError):
        patch_sampler(10, workers)
    with pytest.raises(ValueError):
        patch_sampler(rows, 5)
    code = lower_kernels([(patch_sampler(rows, workers), [4])])[0][1]
    assert "sd_visible(" in code and "sd_partition(" in code
    assert "tl_hexagon_dma_async_submit" in code
    assert "tl_hexagon_dma_async_wait(tl_dma_async, 5)" in code
    assert code.count("tl_grid_sync(") == 3
    assert "sd_stage(" in code


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_HEAD_INPUTS") or not os.getenv("TL_SD_GOLDEN"),
    reason="requires a device, frame 003 and the corresponding sparse head captures",
)
def test_sampler_golden_device():
    folder = Path(os.environ["TL_SD_HEAD_INPUTS"])
    golden = Path(os.environ["TL_SD_GOLDEN"])
    with np.load(golden / "003.npz" if golden.is_dir() else golden) as frame:
        image = frame["packed.0"][0].astype("e")
        projection = frame["input.projection_mat"][0]
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(patch_sampler(n, workers), [4]) for n in (900, 100)]) as session:
        for fn, n in zip(session.kernels, (900, 100)):
            arrays = [image, np.load(folder / f"x{n}.npy"), np.load(folder / f"w{n}.npy"), projection]
            expected = np.load(folder / f"yagg{n}.npy")
            args = [session.buffer(a.nbytes) for a in arrays]
            for a, buf in zip(arrays, args):
                buf.write(np.ascontiguousarray(a))
            out = session.buffer(expected.nbytes)
            mid = n // 2 + 1
            session.run_sequence([Run(fn, (*args, out, start, count)) for start, count in ((0, mid), (mid, n - mid))])
            actual = np.frombuffer(out.read(), "f").reshape(expected.shape)
            assert np.linalg.norm(actual - expected) < 0.005 * np.linalg.norm(expected)
            args[-1].write(np.zeros_like(projection))
            session.run_sequence([Run(fn, (*args, out, 0, n))])
            assert not np.frombuffer(out.read(), "f").any()
            for buf in [*args, out]:
                buf.free()


def edge_case(byte):
    """One active camera and point per row. Three quarters of the mass falls on invalid views."""
    image = np.empty((89760, 256), "B" if byte else "e")
    quant = np.array([[0.5, 0.25, 0.125, 0.0625], [121, 110, 131, 137]], "f")
    levels = (0, 11264, 14080, 14784, 14960)
    for i in range(4):
        v = (i + 1) * (-1) ** i
        image.reshape(6, 14960, 256)[:, levels[i] : levels[i + 1]] = v / quant[0, i] + quant[1, i] if byte else v
    # Two interior probes, four exact exclusions, two exterior points and two partially padded points.
    uv = np.array(
        [
            [0.5, 0.5],
            [0.25, 0.625],
            [0, 0.5],
            [1, 0.5],
            [0.5, 0],
            [0.5, 1],
            [-0.001, 0.25],
            [1.001, 0.25],
            [1 / 704, 1 / 256],
            [1 - 1 / 704, 1 - 1 / 256],
        ],
        "f",
    )
    xyz = np.zeros((100, 300, 3), "f")
    xyz[3:13, 0, :2] = uv
    xyz[:, :, 2] = 1
    matrix = np.zeros((6, 4, 4), "f")
    matrix[0] = np.diag([704, 256, 1, 1])
    weights = np.zeros((100, 300, 6, 4, 8), "f")
    weights[3:13, 0, :4, :, :] = 1 / 16
    expected = np.zeros((10, 256), "f")
    expected[:2] = -2 / 16
    expected[-2:] = sum((0.5 + 1 / (4 << i)) ** 2 * (i + 1) * (-1) ** i for i in range(4)) / 16
    return image, xyz, weights, matrix, quant, expected


def test_byte_contract():
    code = lower_kernels([(byte_sampler(100, 4), [4])])[0][1]
    assert "sd_expand(" in code and "tl_hexagon_dma_async_submit" in code
    assert "uint8_t*" in code


@pytest.mark.parametrize("factory, rows, workers", [(fused_sampler, 900, 6), (fused_byte_sampler, 100, 4)])
def test_fused_contract(factory, rows, workers):
    code = lower_kernels([(factory(rows, workers), [4])])[0][1]
    assert "sd_camera_table(" in code and "sd_factors_for_samples(" in code
    assert code.count("tl_grid_sync(") == 4
    assert "tl_hexagon_dma_async_submit" in code


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device")
def test_sampler_edges_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    formats = [(False, False), (True, False), (False, True), (True, True)]
    kernels = [(patch_sampler(100, workers, byte=byte, fused=fused), [4]) for byte, fused in formats]
    with Session(kernels) as session:
        for (byte, fused), fn in zip(formats, session.kernels):
            image, xyz, weights, matrix, quant, expected = edge_case(byte)
            original = np.full((100, 256), -100, "f")
            data = [image, xyz, weights, matrix, original]
            if fused:
                # The first point has equal logits on all four levels.
                # Of four equally probable cameras only one is visible.
                bias = np.linspace(-10, 10, 4 * 300 * 8, dtype="f").reshape(4, 300, 8)
                logits = np.full((106, 4, 300, 8), -100, "f")
                logits[:100, :, 0] = 0
                logits[100:104] = bias
                data[2] = logits
                data.append(bias)
            if byte:
                data.append(quant)
            params = []
            for x in data:
                b = session.buffer(x.nbytes)
                b.write(x)
                params.append(b)
            args = (*params[:5], 3, 10, *params[5:])
            session.run_sequence([Run(fn, args)])
            got = np.frombuffer(params[4].read(), "f").reshape(100, 256)
            np.testing.assert_allclose(got[3:13], expected, atol=2.0e-5, rtol=0.002)
            np.testing.assert_array_equal(got[5:11], 0)
            np.testing.assert_array_equal(got[:3], original[:3])
            np.testing.assert_array_equal(got[13:], original[13:])
            for buf in params:
                buf.free()
