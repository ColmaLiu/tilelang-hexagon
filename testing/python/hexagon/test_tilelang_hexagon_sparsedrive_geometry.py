"""Test the short geometric projections, logits contract and map attention."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.geometry import embed_rows, point_projection
from sparsedrive.line_attention import line_attention
from sparsedrive.perception import Perception
from sparsedrive.resident import Program, Tensor
from sparsedrive.dense import tiles
from tilelang.hexagon.runtime.session import Session, lower_kernels


def test_logits_contract():
    weights = dict(modules={}, frame_graph={})
    with pytest.raises(ValueError):
        Program(weights, 4, optimized=True, sampler_logits=True)
    q = np.ones((2, 4), "f")
    p = Program(weights, 4, fused=True, sampler=object(), quantization=q, sampler_logits=True)
    g = Perception(p)
    points = Tensor(100, 900)
    logits = Tensor(106, 9600)
    bias = Tensor(1, 9600)
    out = g.sample(points, logits, bias)
    assert g.calls == [("", (p.sampler, 100), (p.image, points, logits, p.camera, out, 0, 100, bias, p.quant))]


def test_embedded_source():
    kernels = [embed_rows(16, 4), embed_rows(40, 4), point_projection(900, 4), point_projection(100, 4), line_attention(4)]
    sources = [item[1] for item in lower_kernels([(k, [0]) for k in kernels])]
    for src, count in zip(sources, [2, 2, 1, 1, 6]):
        assert src.count("tl_hexagon_hmx_gemm<") == count
        assert "tl_hexagon_dma_async_submit" in src
    assert "sd_project_points<13>" in sources[2] and "sd_project_points<300>" in sources[3]
    assert "tl_hvx_sigmoid_vsf(x)" in sources[2] and "sd_points<true>" in sources[2]
    assert "sd_attention_rows<128,128,32>" in sources[4]


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_line_attention_device():
    rng = np.random.default_rng(105)

    def data(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    w = (data(4, 256, 256) * 0.04).astype("e")
    bias = data(4, 256) * 0.02
    packed = np.concatenate([tiles(a) for a in w])
    with Session([(line_attention(4), [0])]) as session:

        def put(a):
            b = session.buffer(a.nbytes)
            b.write(a)
            return b

        params = put(packed)
        b = put(bias)
        x, pos = data(100, 256), data(100, 256)
        for n in (33, 100):
            key, kp = data(n, 256), data(n, 256)
            out = session.buffer(x.nbytes)
            mask = np.where(np.arange(128) < n, 0, -1.0e30).astype("f")
            session.kernels[0](out, put(x), put(pos), put(key), put(kp), params, b, put(mask), n)
            got = np.frombuffer(out.read(), "f").reshape(x.shape)

            def half(v):
                return v.astype("e").astype("f")

            def project(j, v):
                return half(half(v) @ w[j].astype("f").T) + bias[j]

            def heads(j, v):
                return half(project(j, v)).reshape(-1, 8, 32).transpose(1, 0, 2)

            q, k, v = heads(0, x + pos), heads(1, key + kp), heads(2, key)
            scores = half(q @ k.transpose(0, 2, 1)) / np.float32(np.sqrt(32.0))
            exp = np.exp(scores - scores.max(axis=2, keepdims=True))
            z = half(half(exp) @ v) / exp.sum(axis=2, keepdims=True)
            ref = project(3, z.transpose(1, 0, 2).reshape(100, 256)) + x
            assert np.linalg.norm(got - ref) < 0.003 * np.linalg.norm(ref)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_projected_points_device():
    rng = np.random.default_rng(12)

    def data(*shape):
        return rng.uniform(-0.5, 0.5, shape).astype("f")

    with Session([(point_projection(n, 4), [0]) for n in (100, 900)]) as s:

        def put(x):
            buf = s.buffer(x.nbytes)
            buf.write(x)
            return buf

        for kernel, (n, d, p, c) in zip(s.kernels, [(100, 40, 300, 640), (900, 11, 13, 64)]):
            x, a, b = data(n, 256), data(n, d), data(c)
            w = (data(c, 256) * 0.08).astype("e")
            if n == 900:
                b[:3] = [-100, 0, 100]
            offsets = (x.astype("e").astype("f") @ w.astype("f").T).astype("e").astype("f") + b
            ref = np.empty((n, p, 3), "f")
            if n == 100:
                prior = data(5)
                ref[:, :, :2] = np.repeat(a.reshape(n, 20, 2), 15, axis=1) + offsets[:, :600].reshape(n, p, 2)
                ref[:, :, 2] = np.tile(np.repeat(prior, 3), 20)
            else:
                prior = data(7, 3)
                ref[:, :7] = prior
                with np.errstate(over="ignore"):
                    ref[:, 7:] = 1 / (1 + np.exp(-offsets[:, :18].reshape(n, 6, 3))) - 0.5
                ref *= np.exp(a[:, None, 3:6])
                left, right = ref[:, :, 0].copy(), ref[:, :, 1].copy()
                ref[:, :, 0] = left * a[:, 7, None] - right * a[:, 6, None]
                ref[:, :, 1] = left * a[:, 6, None] + right * a[:, 7, None]
                ref += a[:, None, :3]
            out = s.buffer(ref.nbytes)
            kernel(out, put(x), put(tiles(w)), put(b), put(a), put(prior))
            got = np.frombuffer(out.read(), "f").reshape(ref.shape)
            np.testing.assert_allclose(got, ref, rtol=0.001, atol=0.002)


def test_packed_attention_source():
    from sparsedrive.attention_rows import attention_tiles
    from sparsedrive.attention_io import merge_tiles

    for workers, n in [(4, 900), (6, 600)]:
        (a, b) = lower_kernels([(attention_tiles(900, n, workers), [4]), (merge_tiles(workers), [0])])
        assert f"sd_attention_rows<{(n + 63) // 64 * 64},64,64,1>" in a[1]
        assert "sd_attention_tiles((&" in a[1]
        assert "sd_copy_tiles((&" in b[1]


def test_softmax_targets():
    from sparsedrive.camera import distribution
    from sparsedrive.projection import rows_kernel
    import re

    for _, src, *_ in lower_kernels([(distribution(100, 4), [0]), (rows_kernel(4), [0])]):
        assert re.search(r"TL_HEXAGON_IEEE_ARITHMETIC\s+static inline void\s+sd_(distribution|probability)\(", src)


def test_detection_refinement_source():
    from sparsedrive.refinement import box_branches
    from sparsedrive.attention_io import normalized_merge

    for n in (4, 6):
        a, b = lower_kernels([(box_branches(3, n), [0]), (normalized_merge(n), [0])])
        assert "sd_box_inputs((&" in a[1] and "sd_box_output((&" in a[1]
        assert a[1].count("sd_prediction((&") == 2
        assert "sd_normalized_merge((&" in b[1]


def test_half_conversion_targets():
    import re

    folder = Path(__file__).resolve().parents[3] / "examples" / "hexagon" / "sparsedrive"
    for file in ("attention_io", "attention_rows", "dense", "ffn", "geometry", "line_attention", "linear", "normalize", "refinement"):
        src = (folder / (file + ".h")).read_text()
        for block in src.split("\n}"):
            if "tl_hvx_convert_" in block:
                assert re.search(r"TL_HEXAGON_IEEE_ARITHMETIC\s+static inline", block), file


def test_regression_only():
    from sparsedrive.refinement import box_branches

    with pytest.raises(ValueError):
        box_branches(0, 4)
    for branches in (1, 2):
        src = lower_kernels([(box_branches(branches, 4), [0])])[0][1]
        assert "sd_box_output((" in src
        assert "tl_hexagon_hmx_gemm<" in src
