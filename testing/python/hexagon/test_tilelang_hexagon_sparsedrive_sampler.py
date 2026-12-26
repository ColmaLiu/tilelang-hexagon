"""Check the sparse sampler's code generation and real projection data."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.sampler import fused_byte_sampler, fused_sampler  # noqa: E402
from tilelang.hexagon.runtime.session import Session, lower_kernels  # noqa: E402
from tilelang.hexagon.runtime.sequence import Run  # noqa: E402


@pytest.mark.parametrize("rows, workers", [(900, 4), (100, 6)])
def test_dma_sampler(rows, workers):
    with pytest.raises(ValueError):
        fused_sampler(10, workers)
    with pytest.raises(ValueError):
        fused_sampler(rows, 5)
    code = lower_kernels([(fused_sampler(rows, workers), [4])])[0][1]
    assert "sd_visible(" in code and "sd_partition(" in code
    assert "tl_hexagon_dma_async_submit" in code
    assert "tl_hexagon_dma_async_wait(tl_dma_async, 5)" in code
    assert code.count("tl_grid_sync(") == 4


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_GOLDEN"),
    reason="requires a device and frame 003",
)
def test_sampler_golden_device():
    if not os.getenv("TL_SD_HEAD_INPUTS"):
        pytest.fail("Set TL_SD_HEAD_INPUTS to the frame 003 sampler captures described in HEADS.md")
    folder = Path(os.environ["TL_SD_HEAD_INPUTS"])
    golden = Path(os.environ["TL_SD_GOLDEN"])
    with np.load(golden / "003.npz" if golden.is_dir() else golden) as frame:
        image = frame["packed.0"][0].astype("e")
        projection = frame["input.projection_mat"][0]
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(fused_sampler(n, workers), [4]) for n in (900, 100)]) as session:
        for fn, n in zip(session.kernels, (900, 100)):
            # The capture stores probabilities, with separable camera and
            # query logits. Recover the two factors without fitting a bias.
            w = np.load(folder / f"w{n}.npy").reshape(n, -1, 6, 4, 8)
            queries = w.sum(axis=2)
            cameras = w.sum(axis=0)
            cameras /= cameras.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(queries[:, :, None] * cameras, w, rtol=5e-5, atol=1e-7)
            factors = np.concatenate([queries, cameras.swapaxes(0, 1)])
            logits = np.log(factors).transpose(0, 2, 1, 3).copy()
            arrays = [image, np.load(folder / f"x{n}.npy"), logits, projection, np.zeros_like(logits[0])]
            expected = np.load(folder / f"yagg{n}.npy")
            args = [session.buffer(a.nbytes) for a in arrays]
            for a, buf in zip(arrays, args):
                buf.write(np.ascontiguousarray(a))
            out = session.buffer(expected.nbytes)
            mid = n // 2 + 1
            session.run_sequence([Run(fn, (*args[:4], out, start, count, args[4])) for start, count in ((0, mid), (mid, n - mid))])
            actual = np.frombuffer(out.read(), "f").reshape(expected.shape)
            assert np.linalg.norm(actual - expected) < 0.005 * np.linalg.norm(expected)
            args[3].write(np.zeros_like(projection))
            session.run_sequence([Run(fn, (*args[:4], out, 0, n, args[4]))])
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
    expected = np.zeros((10, 256), "f")
    expected[:2] = -2 / 16
    expected[-2:] = sum((0.5 + 1 / (4 << i)) ** 2 * (i + 1) * (-1) ** i for i in range(4)) / 16
    return image, xyz, matrix, quant, expected


@pytest.mark.parametrize("rows, workers", [(100, 4), (900, 6)])
def test_byte_contract(rows, workers):
    code = lower_kernels([(fused_byte_sampler(rows, workers), [4])])[0][1]
    assert "sd_expand(" not in code
    if workers == 4:
        assert "sd_visible<true>" in code and "sd_partition<true, true>" in code
    else:
        assert "sd_visible(" in code and "sd_partition<true>" in code
    assert "sd_apply<true>" in code
    assert "Q6_Wuh_vmpyacc_WuhVubRub" in code
    assert "tl_hexagon_dma_async_context<2, 2>" in code
    assert "tl_hexagon_dma_async_wait(tl_dma_async, 1)" in code
    transfers = [line for line in code.splitlines() if "tl_hexagon_dma_async_submit(" in line]
    assert len(transfers) == 4
    for pitch in (176, 88, 44, 22):
        assert any(f"(uint32_t)3072, (uint32_t){pitch * 256}, (uint32_t)3072, (uint32_t)5, 3)" in line for line in transfers)
    assert code.count("tl_grid_sync(") == 4


@pytest.mark.parametrize("factory, rows, workers", [(fused_sampler, 900, 6), (fused_byte_sampler, 100, 4)])
def test_fused_contract(factory, rows, workers):
    code = lower_kernels([(factory(rows, workers), [4])])[0][1]
    assert "sd_camera_table(" in code and "sd_factors_for_samples(" in code
    assert code.count("tl_grid_sync(") == 4
    assert "tl_hexagon_dma_async_submit" in code


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device")
def test_sampler_edges_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    formats = (False, True)
    kernels = [(fused_sampler(100, workers, byte=byte), [4]) for byte in formats]
    with Session(kernels) as session:
        for byte, fn in zip(formats, session.kernels):
            image, xyz, matrix, quant, expected = edge_case(byte)
            original = np.full((100, 256), -100, "f")
            # The first point has equal logits on all four levels.
            # Of four equally probable cameras only one is visible.
            bias = np.linspace(-10, 10, 4 * 300 * 8, dtype="f").reshape(4, 300, 8)
            logits = np.full((106, 4, 300, 8), -100, "f")
            logits[:100, :, 0] = 0
            logits[100:104] = bias
            data = [image, xyz, logits, matrix, original, bias]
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


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_byte_sampler_channels_device():
    """One hot sample per group, across multiple fully visible row boundaries."""
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = np.random.default_rng(231)
    image = rng.integers(0, 256, (89760, 256), dtype=np.uint8)
    quant = np.array([[0.5, 0.25, 0.125, 0.0625], [0, 255, 3, 140]], "f")
    matrix = np.zeros((6, 4, 4), "f")
    matrix[2] = np.diag([704, 256, 1, 1])
    xyz = np.ones((100, 300, 3), "f")
    xyz[:, :, :2] = 0.5
    # The first group ends mid-vector. The others need its carried lanes.
    xyz[3, :7, 0] = -1
    logits = np.full((106, 4, 300, 8), -100, "f")
    logits[102] = 0
    ref = np.zeros((4, 256), "f")
    for row in range(4):
        for g, point in enumerate((30, 31, 32, 63, 159, 177, 257, 299)):
            level = g % 4
            width, height = 176 >> level, 64 >> level
            x, y = 1 + row, 1 + g % 3
            dx, dy = (0.25, 0.75) if g < 4 else (0.625, 0.375)
            if row == 3 and g == 7:
                # Last scalar point, at the right edge. The two middle
                # cumulative weights meet at a half step on the byte grid.
                x, y = width - 1, height - 2
                dx, dy = 0.5 - 0.001 * width, 1 - 13.5 / 254
            xyz[row + 3, point, :2] = [(x + dx + 0.5) / width, (y + dy + 0.5) / height]
            logits[row + 3, level, point, g] = 0
            index = 2 * 14960 + (0, 11264, 14080, 14784)[level] + y * width + x
            channels = slice(32 * g, 32 * (g + 1))
            for j, v in enumerate((1 - dy, dy)):
                for i, u in enumerate((1 - dx, dx)):
                    if x + i >= width:
                        continue
                    value = image[index + j * width + i, channels].astype("f")
                    ref[row, channels] += (value - quant[1, level]) * quant[0, level] * u * v

    with Session([(fused_byte_sampler(100, workers), [4])]) as session:
        arrays = (image, xyz, logits, matrix, np.zeros(9600, "f"), quant)
        args = [session.buffer(x.nbytes) for x in arrays]
        for b, x in zip(args, arrays, strict=True):
            b.write(x)
        out = session.buffer(100 * 256 * 4)
        session.kernels[0](*args[:4], out, 3, 4, *args[4:])
        got = np.frombuffer(out.read(), "f").reshape(100, 256)[3:7]
        for g in range(8):
            ch = slice(32 * g, 32 * (g + 1))
            np.testing.assert_allclose(got[:, ch], ref[:, ch], atol=1.6 * quant[0, g % 4], rtol=0)

        # The first half-camera can be completely empty while the second
        # still contains live points. Their bin links must survive.
        xyz[3:5, :, 0] = -1
        xyz[5, :8, 0] = -1
        args[1].write(xyz)
        session.kernels[0](*args[:4], out, 3, 4, *args[4:])
        tail = np.frombuffer(out.read(), "f").reshape(100, 256)[3:7]
        np.testing.assert_array_equal(tail[:2], 0)
        np.testing.assert_array_equal(tail[2:], got[2:])
