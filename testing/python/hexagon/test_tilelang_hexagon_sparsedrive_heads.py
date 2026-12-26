"""Code generation contracts and an opt-in comparison with SparseDrive captures."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive import heads  # noqa: E402
from sparsedrive.bench_heads import checks, measure  # noqa: E402
from tilelang.hexagon.runtime.session import lower_kernels  # noqa: E402


def source(kernel):
    return lower_kernels([(kernel, [])])[0][1]


def test_select():
    with pytest.raises(ValueError):
        heads.top_indices(1, 2)
    assert "sd_top(" in source(heads.top_indices())
    with pytest.raises(AssertionError):
        checks("top", np.arange(2), np.array([1, 0]))


def test_centered_norm():
    with pytest.raises(ValueError):
        heads.layer_norm(width=17)
    s = source(heads.layer_norm())
    assert s.count("tl_hvx_reduce_rows<TL_REDUCE_SUM") == 2
    assert "tl_hvx_rsqrt" in s


@pytest.mark.parametrize("n", [900, 600])
def test_attention(n):
    s = source(heads.attention(keys=n))
    assert s.count("tl_hexagon_hmx_gemm<") == 2
    assert "TL_REDUCE_MAX" in s and "TL_REDUCE_SUM" in s
    # Combining the exponential with a write to Crouton can scalarize this loop.
    assert any("tl_hvx_exp(" in line and "logits" in line and "float64*" in line for line in s.splitlines())


@pytest.mark.parametrize("rows", [100, 900])
def test_sampling(rows):
    direct = source(heads.sampling(rows))
    query = source(heads.query_sampler(rows, workers=6))
    assert "sd_gather(" in query and "l2fetch(" in query
    patch = source(heads.sampling(rows, patches=True))
    assert "tl_hexagon_dma_async_submit" not in direct
    assert "tl_hexagon_dma_async_submit" in patch and "tl_hexagon_dma_async_wait" in patch
    assert "tl_grid_sync" in direct and patch.count("tl_grid_sync") >= 2
    ref = np.ones((rows, 256), "f")
    checks("sampling", ref.copy(), ref)
    with pytest.raises(AssertionError):
        checks("sampling", ref * 1.01, ref)


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_HEAD_INPUTS") or not os.getenv("TL_SD_GOLDEN"),
    reason="requires a device, frame 003 and the corresponding sparse head captures",
)
def test_golden_device():
    golden = Path(os.environ["TL_SD_GOLDEN"])
    path = golden / "003.npz" if golden.is_dir() else golden
    results = measure(path, Path(os.environ["TL_SD_HEAD_INPUTS"]), warm=0, reps=1)
    assert len(results) == 8
