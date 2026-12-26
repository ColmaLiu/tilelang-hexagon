"""Test the short geometric projections, logits contract and map attention."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.geometry import detection_projection, embed_rows, point_projection
from sparsedrive.line_attention import line_attention
from sparsedrive.perception import Perception
from sparsedrive.resident import Program, Tensor
from sparsedrive.dense import tiles
from tilelang.hexagon.runtime.session import Session, lower_kernels


def test_logits_contract():
    weights = dict(modules={}, frame_graph={})
    with pytest.raises(ValueError):
        Program(weights, 5)
    q = np.ones((2, 4), "f")
    p = Program(weights, 4, quantization=q)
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
    assert "sd_position_scale<40>(" in sources[1] and "sd_embed_layer<40>" in sources[1]
    assert "sd_project_points<13>" in sources[2] and "sd_project_points<300>" in sources[3]
    assert "tl_hvx_sigmoid_vsf(x)" in sources[2] and "sd_points(" in sources[2]
    assert "sd_attention_softmax<128>" in sources[4]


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


def test_sampler_softmax_targets():
    from sparsedrive.sampler import fused_byte_sampler
    import re

    src = lower_kernels([(fused_byte_sampler(900, 4), [4])])[0][1]
    for name in ["sd_camera_table", "sd_factors_for_samples"]:
        assert re.search(rf"TL_HEXAGON_IEEE_ARITHMETIC\s+static inline void\s+{name}\(", src)


def test_detection_refinement_source():
    from sparsedrive.refinement import fused_boxes

    for n in (4, 6):
        (a,) = lower_kernels([(fused_boxes(3, n), [0])])
        assert "sd_box_inputs((&" in a[1] and "sd_box_output((&" in a[1]
        assert a[1].count("sd_prediction((&") == 2
        body = a[1].split("int32_t boxes_kernel(")[1]
        assert body.count("tl_grid_sync(") == 2 and body.count("tl_hexagon_dma_async_submit(") == 6
        first, ffn, boxes = body.split("tl_grid_sync(")
        assert first.count("tl_hexagon_dma_async_submit(") == 4
        assert ffn.rindex("tl_hexagon_dma_async_submit(") < ffn.index("tl_hexagon_hmx_gemm<")
        assert ffn.index("sd_residual((") < ffn.index("tl_hexagon_dma_async_wait(")
        assert "sd_box_inputs((" in boxes


def test_half_conversion_targets():
    import re

    folder = Path(__file__).resolve().parents[3] / "examples" / "hexagon" / "sparsedrive"
    for file in (
        "attention_fused",
        "attention_io",
        "attention_rows",
        "dense",
        "ffn",
        "geometry",
        "line_attention",
        "center",
        "normalize",
        "refinement",
    ):
        src = (folder / (file + ".h")).read_text()
        for block in src.split("\n}"):
            if "tl_hvx_convert_" in block:
                assert re.search(r"TL_HEXAGON_IEEE_ARITHMETIC\s+static inline", block), file


def test_regression_only():
    from sparsedrive.refinement import fused_boxes

    with pytest.raises(ValueError):
        fused_boxes(0, 4)
    for branches in (1, 2):
        src = lower_kernels([(fused_boxes(branches, 4), [0])])[0][1]
        assert "sd_box_output((" in src
        assert "tl_hexagon_hmx_gemm<" in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_fused_boxes_device():
    """Check all box outputs and the unmodified FFN result on a partial final tile."""
    from sparsedrive.dense import feed_forward
    from sparsedrive.refinement import fused_boxes

    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = np.random.default_rng(617)

    def floats(*shape):
        return rng.standard_normal(shape).astype("f")

    def weights(n, k):
        return tiles((floats(n, k) * 0.02).astype("e"))

    # Each branch sees two rounds of ReLU and layer norm. The extra
    # identity before each regression ReLU leaves positive values alone.
    identity = tiles(np.eye(256, dtype="e"))
    affine = np.zeros((8, 3, 256), "f")
    affine[:, 1] = 1
    pose = np.zeros(32, "f")
    pose[17] = 0.5
    pos = floats(900, 256)
    anchor = floats(900, 11)
    ffn = [
        floats(900, 256),
        floats(900, 256),
        np.ones(512, "f"),
        np.zeros(512, "f"),
        weights(1024, 512),
        floats(1024),
        weights(256, 1024),
        floats(256),
        weights(256, 512),
        floats(256),
        np.ones(256, "f"),
        np.zeros(256, "f"),
    ]
    projection = [weights(256, 256), floats(256)]
    box = [
        pos,
        anchor,
        np.stack([identity] * 8),
        affine,
        np.stack([tiles(np.eye(64, 256, dtype="e"))] * 3),
        np.zeros((3, 64), "f"),
        np.ones(11, "f"),
        pose,
    ]
    with Session([(feed_forward(512, workers), [0]), (fused_boxes(3, workers), [0])]) as s:

        def upload(v):
            b = s.buffer(v.nbytes)
            b.write(v)
            return b

        params = list(map(upload, ffn))
        proj = list(map(upload, projection))
        baseline, feature, out, cls, quality = [upload(np.full((900, n), np.nan, "f")) for n in (256, 256, 11, 10, 2)]
        s.kernels[0](baseline, *params, 900, *proj)
        s.kernels[1](feature, *params, *proj, out, cls, quality, *map(upload, box))
        assert feature.read() == baseline.read()
        x = np.frombuffer(feature.read(), "f").reshape(900, 256)
        assert np.isfinite(x).all()

        def reference(t):
            for _ in range(2):
                t = np.maximum(t.astype("e").astype("f"), 0)
                t = (t - t.mean(1, keepdims=True)) / np.sqrt(t.var(1, keepdims=True) + 1e-5)
            return t.astype("e").astype("f")

        embedded = reference(x + pos)
        delta = embedded[:, :11].copy()
        delta[:, 8:] *= 2
        for buf, ref in ((out, anchor + delta), (cls, reference(x)[:, :10]), (quality, embedded[:, :2])):
            actual = np.frombuffer(buf.read(), "f").reshape(ref.shape)
            assert np.isfinite(actual).all()
            assert np.linalg.norm(actual - ref) < 0.003 * np.linalg.norm(ref)


def test_detection_projection_source():
    for workers in (4, 6):
        ((_, src, *_),) = lower_kernels([(detection_projection(workers), [0])])
        assert src.count("tl_grid_sync(") == 1 and src.count("tl_hexagon_dma_async_submit(") == 2
        assert src.count("tl_hexagon_hmx_gemm<") == 2
        assert "sd_box_inputs((" in src and "sd_project_points<13>((" in src and "sd_store<416>((" in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_detection_projection_device():
    """Compare both complete outputs, including the six camera rows in the final tile."""
    from sparsedrive.dense import camera_projection

    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = np.random.default_rng(901)
    kernels = [(point_projection(900, workers), [0]), (camera_projection(900, workers), [3]), (detection_projection(workers), [0])]
    with Session(kernels) as s:

        def upload(*shape, weight=False):
            data = rng.uniform(-0.5, 0.5, shape).astype("f")
            if weight:
                data = tiles(data.astype("e"))
            buf = s.buffer(data.nbytes)
            buf.write(data)
            return buf

        x = upload(900, 256)
        offsets = [upload(64, 256, weight=True), upload(64), upload(900, 11), upload(7, 3)]
        logits = [upload(416, 256, weight=True), upload(416)]
        pos, cam = upload(900, 256), upload(6, 256)
        a, b = [s.buffer(900 * 39 * 4) for _ in range(2)]
        c, d = [s.buffer(906 * 416 * 4) for _ in range(2)]
        b.write(np.full((900, 39), np.nan, "f"))
        d.write(np.full((906, 416), np.nan, "f"))
        s.kernels[0](a, x, *offsets)
        s.kernels[1](x, *logits, c, pos, cam)
        s.kernels[2](b, x, *offsets, *logits, d, pos, cam)
        for old, new in ((a, b), (c, d)):
            result = new.read()
            assert np.isfinite(np.frombuffer(result, "f")).all()
            assert old.read() == result
