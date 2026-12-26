"""Fused SparseDrive attention with independent projected and masked references."""

import os
from pathlib import Path
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.attention_fused import detection_attention
from sparsedrive.dense import tiles
from tilelang.hexagon.runtime.session import Session, lower_kernels


CASES = [(600, False), (900, False), (900, True)]


@pytest.mark.parametrize("workers", [4, 6])
def test_fused_attention_source(workers):
    kernels = lower_kernels([(detection_attention(n, post, workers), [0]) for n, post in CASES])
    for (n, post), (_, src, _, _) in zip(CASES, kernels, strict=True):
        width = (n + 63) // 64 * 64
        arena = re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src)
        assert arena and workers * int(arena[1]) + int(arena[2]) <= 8 * 1024 * 1024
        assert "tl_hmx_worker_scope" in src
        assert src.count("tl_grid_sync(") == 2
        assert src.count("sd_attention_product<") == 7
        softmax = re.search(rf"sd_attention_softmax<{width}>\(.*, (\w+)\);", src)
        assert softmax and f"{softmax[1]} = {132 // workers};" in src
        assert f"{softmax[1]} = 64;" in src
        assert f"sd_attention_kv<{width},true>" in src
        assert f"sd_attention_kv<{width},false>" in src
        assert ("sd_normalized_merge((" in src) == post


@pytest.mark.parametrize("shape", [(33, False, 4), (600, True, 4), (900, True, 2)])
def test_invalid_fused_attention(shape):
    with pytest.raises(ValueError):
        detection_attention(*shape)


def reference_case(n, post):
    rng = np.random.default_rng(762 + n + post)
    cold = n == 900 and not post

    def rand(*shape):
        return rng.standard_normal(shape, dtype="f")

    def half(x):
        return x.astype("e").astype("f")

    x, pos = rand(900, 256), rand(900, 256)
    key, kp = (x, pos) if n == 900 else (rand(n, 256), rand(n, 256))
    weights, args = [], [x, pos, key, kp]
    for j, (d, k) in enumerate([(512, 512)] * 3 + [(512, 256), (512, 512), (256, 512)]):
        # The previous-frame keys also exercise large negative differences.
        amp = 4 if j < 2 and n == 600 else 1
        w = (rand(d, k) * np.float32(amp / np.sqrt(k))).astype("e")
        b = rand(d) * 0.04
        weights.append((w.astype("f"), b))
        args.extend([tiles(w), b])
    if post:
        gamma, beta = 1 + rand(256) * 0.1, rand(256) * 0.05
        args[-1] = np.concatenate([args[-1], gamma, beta])

    def project(i, a):
        w, b = weights[i]
        return half(half(a) @ w.T) + b

    def heads(i, a):
        return half(project(i, a)).reshape(-1, 8, 64).transpose(1, 0, 2)

    query = np.concatenate([x, pos], axis=1)
    history = np.concatenate([key, kp], axis=1)
    q = heads(0, query)
    k = heads(1, history)
    v = heads(2, history if cold else project(3, key))
    result = []
    for h in range(8):
        scores = half(q[h] @ k[h].T) / 8
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        result.append(half(half(exp) @ v[h]) / exp.sum(axis=1, keepdims=True))
    out = project(5, project(4, np.concatenate(result, axis=1)) + query)
    if post:
        centered = out - out.mean(axis=1, keepdims=True)
        out = centered / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-5) * gamma + beta
    mask = np.pad(np.zeros(n, "f"), (0, -n % 64), constant_values=-1e30)
    return args + [mask], int(cold), out


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_fused_detection_attention_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    expected = [reference_case(*case) for case in CASES]
    with Session([(detection_attention(n, post, workers), [0]) for n, post in CASES]) as session:
        for fn, (args, cold, ref) in zip(session.kernels, expected, strict=True):
            output = session.buffer(ref.nbytes)
            output.write(np.full_like(ref, np.nan))
            inputs = []
            for a in args:
                b = session.buffer(a.nbytes)
                b.write(a)
                inputs.append(b)
            fn(output, *inputs, cold)
            got = np.frombuffer(output.read(), "f").reshape(ref.shape)
            assert np.isfinite(got).all()
            assert np.linalg.norm(got - ref) <= 0.005 * np.linalg.norm(ref)
            for buf in [output, *inputs]:
                buf.free()
