"""Weight layout, camera broadcast and on-chip feed-forward checks."""

from pathlib import Path
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.dense import dense, feed_forward, tiles
from sparsedrive.camera import distribution, shared_distribution
from sparsedrive.attention_io import project_heads, merge_heads
from sparsedrive.attention_rows import attention_rows
from sparsedrive.bench_heads import checks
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
    plain, ffn = lower_kernels([(dense(k, k, False, 4), [4]), (feed_forward(k, 4), [0])])
    assert "tl_hexagon_hmx_gemm<" in plain[1]
    assert "tl_hexagon_dma_" in plain[1] and "tl_grid_sync" in plain[1]
    assert f"sd_load<{k}>" in plain[1]
    assert f"sd_hidden<{k * 2}>" in ffn[1]
    assert ffn[1].count("tl_hexagon_hmx_gemm<") == 3
    assert "tl_crouton_pack_transposed" not in ffn[1]


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
@pytest.mark.parametrize("method", [distribution, shared_distribution])
def test_camera_device(method):
    rng = np.random.default_rng(55)
    with Session([(method(r, 4), [0]) for r in (100, 900)]) as session:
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


def test_fused_source():
    first, last, branch, prob = lower_kernels(
        [(k, [0]) for k in (project_heads(4), merge_heads(4), predict_branch(2, True, 4), shared_distribution(100, 4))]
    )
    assert first[1].count("tl_hexagon_hmx_gemm<") == 4
    assert last[1].count("tl_hexagon_hmx_gemm<") == 2
    assert "sd_prediction(" in branch[1] and "sd_next_layer(" in branch[1]
    assert "sd_weight_row(" in prob[1] and "tl_grid_sync" in prob[1]


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_decoupled_device():
    rng = np.random.default_rng(97)

    def random(shape):
        return rng.standard_normal(shape, dtype=np.float32) * 0.08

    with Session([(project_heads(4), [0]), (merge_heads(4), [0])]) as session:

        def upload(a):
            b = session.buffer(a.nbytes)
            b.write(a)
            return b

        def matrix(n, k):
            w = random((n, k)).astype("e")
            b = random((n,))
            return (upload(tiles(w)), upload(b)), lambda x: (x.astype("e").astype("f") @ w.astype("f").T).astype("e").astype("f") + b

        qw, q = matrix(512, 512)
        kw, k = matrix(512, 512)
        vw, v = matrix(512, 512)
        pw, pre = matrix(512, 256)
        ow, project = matrix(512, 512)
        aw, post = matrix(256, 512)
        x, pos = random((69, 256)), random((69, 256))
        u, w = upload(x), upload(pos)
        out = [session.buffer(128 * 512 * 2) for _ in range(3)]
        pair = np.concatenate((x, pos), axis=1)

        def heads(y):
            return np.pad(y.reshape(-1, 8, 64).transpose(1, 0, 2), ((0, 0), (0, (-len(y)) % 64), (0, 0)))

        for cold, n in [(1, 69), (0, 51)]:
            session.kernels[0](*out, u, w, u, w, *qw, *kw, *vw, *pw, 69, n, cold)
            expected = (q(pair), k(pair[:n]), v(pair[:n] if cold else pre(x[:n])))
            for buf, y in zip(out, expected):
                ref = heads(y).astype("e").astype("f")
                got = np.frombuffer(buf.read(ref.size * 2), "e").reshape(ref.shape).astype("f")
                assert np.linalg.norm(ref - got) < 0.003 * np.linalg.norm(ref)
                np.testing.assert_array_equal(got[:, len(y) :], 0)
        values = random((69, 512))
        y = post(project(values) + pair)
        result = session.buffer(y.nbytes)
        session.kernels[1](result, upload(np.ascontiguousarray(heads(values))), u, w, *ow, *aw, 69)
        got = np.frombuffer(result.read(), "f").reshape(y.shape)
        assert np.linalg.norm(got - y) < 0.003 * np.linalg.norm(y)


@pytest.mark.parametrize("keys,workers", [(600, 4), (900, 6), (51, 4)])
def test_attention_row_source(keys, workers):
    _, s, *_ = lower_kernels([(attention_rows(900, keys, workers), [4])])[0]
    assert s.count("tl_hexagon_hmx_gemm<") == 2
    assert f"sd_attention_rows<{(keys + 63) // 64 * 64}>" in s
    assert "tl_hvx_exp_vsf(" in s


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_HEAD_INPUTS"), reason="requires device and attention captures"
)
def test_attention_rows_device():
    root = Path(os.environ["TL_SD_HEAD_INPUTS"])
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(attention_rows(900, n, workers), [4]) for n in (900, 600)]) as session:
        for fn, n in zip(session.kernels, (900, 600)):

            def get(k, n=n):
                x = np.load(root / f"{k}{n}.npy")
                return np.ascontiguousarray(np.pad(x, ((0, 0), (0, -x.shape[1] % 64), (0, 0))).reshape(-1, 64))

            args = []
            for data in (get("q"), get("k"), get("v"), np.pad(np.zeros(n, "f"), (0, -n % 64), constant_values=-1.0e30)):
                buf = session.buffer(data.nbytes)
                buf.write(data)
                args.append(buf)
            ref = get("y")
            out = session.buffer(ref.nbytes)
            fn(*args, out)
            checks(f"attention{n}", np.frombuffer(out.read(), "f"), ref)
