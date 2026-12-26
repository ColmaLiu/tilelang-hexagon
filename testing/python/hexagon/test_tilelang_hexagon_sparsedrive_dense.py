"""Weight layout, camera broadcast and on-chip feed-forward checks."""

from pathlib import Path
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.dense import dense, feed_forward, tiles
from sparsedrive.camera import distribution
from tilelang.hexagon.runtime.session import Session, lower_kernels


def test_weight_tiles():
    x = np.arange(96 * 128, dtype="i").astype("e").reshape(96, 128)
    y = tiles(x).ravel()
    for n in (0, 1, 31, 32, 95):
        for k in (0, 1, 31, 33, 71, 127):
            i = ((n // 32) * 4 + k // 32) * 1024 + (k % 32 // 2) * 64 + (n % 32) * 2 + k % 2
            assert y[i] == x[n, k]
    with pytest.raises(ValueError):
        tiles(x.astype("f"))


@pytest.mark.parametrize("k", [256, 512])
def test_dense_source(k):
    plain, ffn = lower_kernels([(dense(k, k, False, 4), [4]), (feed_forward(k, 4), [0])])
    assert "tl_hexagon_hmx_gemm<" in plain[1]
    assert "tl_hexagon_dma_" in plain[1] and "tl_grid_sync" in plain[1]
    assert f"sd_load<{k}>" in plain[1]
    assert f"sd_hidden<{k * 2}>" in ffn[1]
    assert ffn[1].count("tl_hexagon_hmx_gemm<") == 3
    assert "tl_crouton_pack_transposed" not in ffn[1]


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_camera_device():
    rng = np.random.default_rng(55)
    with Session([(distribution(r, 4), [0]) for r in (100, 900)]) as session:
        for kernel, (r, p) in zip(session.kernels, [(100, 300), (900, 13)]):
            x = rng.normal(size=(r + 6, p * 32)).astype("f")
            b = rng.normal(size=(p * 32,)).astype("f")

            def upload(a):
                buf = session.buffer(a.nbytes)
                buf.write(a)
                return buf

            out = session.buffer(r * p * 192 * 4)
            kernel(out, upload(x), upload(b), 0, 4)
            ref = (x[:4, None] + (x[r:] - b)).reshape(4, -1, 8)
            ref = np.exp(ref - ref.max(axis=1, keepdims=True))
            ref /= ref.sum(axis=1, keepdims=True)
            ref = ref.reshape(4, 24, p, 8).transpose(0, 2, 1, 3)
            actual = np.frombuffer(out.read(ref.nbytes), "f").reshape(ref.shape)
            np.testing.assert_allclose(actual, ref, atol=1e-6, rtol=1e-4)
