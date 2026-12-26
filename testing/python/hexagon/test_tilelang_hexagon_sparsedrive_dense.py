"""Weight layout, camera broadcast and on-chip feed-forward checks."""

from pathlib import Path
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.dense import dense, feed_forward, tiles, camera_projection
from sparsedrive.refinement import predict_branch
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
    plain, ffn = lower_kernels([(dense(k, k, 4), [3]), (feed_forward(k, 4), [0])])
    assert "tl_hexagon_hmx_gemm<" in plain[1]
    assert "tl_hexagon_dma_" in plain[1] and "tl_grid_sync" in plain[1]
    assert f"sd_load<{k}>" in plain[1]
    assert f"sd_hidden<{k * 2}>" in ffn[1]
    assert ffn[1].count("tl_hexagon_hmx_gemm<") == (4 if k == 512 else 3)
    assert ("sd_projected_ffn((" in ffn[1]) == (k == 512)
    assert "static inline float sd_center_scale(" in ffn[1]
    assert "tl_crouton_pack_transposed" not in ffn[1]


@pytest.mark.parametrize("rows", [100, 900])
def test_camera_source(rows):
    ((_, src, *_),) = lower_kernels([(camera_projection(rows, 4), [3])])
    assert f"sd_camera_input<{rows}>" in src and "tl_hexagon_hmx_gemm<" in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_camera_device():
    rng = np.random.default_rng(55)
    shapes = [(100, 9600), (900, 416)]
    kernels = [fn for r, n in shapes for fn in ((camera_projection(r, 4), [3]), (dense(256, n, 4), [3]))]
    with Session(kernels) as session:
        for i, (r, n) in enumerate(shapes):
            kernel, projection = session.kernels[2 * i : 2 * i + 2]
            # One nonzero per output channel makes every product exactly representable.
            x, pos, cam = [rng.integers(-256, 257, (m, 256)).astype("f") / 256 for m in (r, r, 6)]
            bias = rng.integers(-256, 257, n).astype("f") / 256
            weight = np.zeros((n, 256), dtype="e")
            indices = np.arange(n) % 256
            weight[np.arange(n), indices] = 1
            rows = np.concatenate([x + pos, cam])
            expected = rows[:, indices] + bias
            out = session.buffer(expected.nbytes)

            def upload(a):
                buf = session.buffer(a.nbytes)
                buf.write(a)
                return buf

            w, b = upload(tiles(weight)), upload(bias)
            reference = session.buffer(expected.nbytes)
            projection(upload(rows), w, b, reference, r + 6)
            kernel(upload(x), w, b, out, upload(pos), upload(cam))
            actual = out.read()
            assert actual == reference.read()
            # HVX rounds through qfloat when adding the bias. Allow two FP32
            # steps at the maximum magnitude of 3, well below the 1/256 grid.
            np.testing.assert_allclose(np.frombuffer(actual, "f").reshape(-1, n), expected, rtol=0, atol=2**-21)


def test_prediction_source():
    ((_, source, *_),) = lower_kernels([(predict_branch(2, True, 4), [0])])
    assert "sd_prediction(" in source and "sd_next_layer(" in source
