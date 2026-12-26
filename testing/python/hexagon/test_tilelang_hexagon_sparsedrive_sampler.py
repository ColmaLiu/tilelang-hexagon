"""Check the sparse sampler's code generation and real projection data."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.sampler import patch_sampler  # noqa: E402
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
    assert code.count("tl_grid_sync(") == 2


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
