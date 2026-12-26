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
