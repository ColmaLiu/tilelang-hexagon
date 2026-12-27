"""The staged Qwen3-MoE Q4 decode (engine/kernels/qwen3/decode_q4.py): its
arguments, its softmax routing and its lowering, and in hexagon-sim whole
runs against the host decode reference.

A run feeds the prompt and then the kernels' own tokens. Each step is checked
against BundleModel's decode arithmetic on those tokens: the logits, the
residual that each stage hands on, and the experts of each stage's last
layer.
"""

import json
import os
import re
import sys
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import lower_kernels

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/hexagon/llm"))
from engine.kernels import make_prefill  # noqa: E402
from engine.kernels.common.moe import route_softmax  # noqa: E402
from engine.kernels.common.q4 import NW  # noqa: E402
from engine.kernels.common.rope import rope_tables  # noqa: E402
from engine.kernels.qwen3 import decode_q4 as qwen  # noqa: E402
from engine.model.config import FULL, Config  # noqa: E402
from engine.model.tiny import tiny_qwen3_moe  # noqa: E402
from engine.weights import bundle, moe  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from llm_test_utils import near_tie_routes  # noqa: E402
from qwen3_moe_test_utils import QWEN3_30B_A3B  # noqa: E402

SIMULATOR = pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
MAX_POS, MAX_TOKENS = 256, 32
PROMPT = [1, 523, 77, 3001]
STEPS = 7  # four forced steps, then three greedy ones
SEED = 3  # of the tiny model, without near ties (check_run)
BITS = {"int4": 4, "int8": 8, "int32": 32, "float16": 16, "float32": 32}
# As for LFM2-MoE's decode (test_tilelang_hexagon_llm_lfm2_moe_decode.py):
# the largest differences from the reference, relative to the largest value.
TOL = 1e-3
# The kernels route from their own residual, the reference from its own. The
# int16 and fp16 roundings amplify tiny differences: scaling the reference's
# projections by 1 +- 1e-7 moves its router logits by up to 8e-4, and by
# 1 +- 1e-6, about the HVX functions' error, up to 1.1e-3 (its logits 5e-4).
# The kernels' differ by up to ROUTER_TOL. Experts closer than two of them
# may trade places.
ROUTER_TOL = 1.5e-3
# The accurate HVX exponential against fp64 rounded to fp32, for scores up to
# one. The library's tests hold it to 1e-5 relative.
EXP_ERROR = 4e-6


def _target(arch):
    return {"kind": "hexagon", "mcpu": "hexagon" + arch}


def bundle_shapes(c) -> dict:
    header, _, _ = bundle.declare(c.to_dict(), *build_tensors(c, {}))
    return {name: tuple(t["shape"]) for name, t in header["tensors"].items()}


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen3_30b_a3b")
    (path / "config.json").write_text(json.dumps(QWEN3_30B_A3B))
    c = Config.from_hf(path)
    return c, bundle_shapes(c)


def vtcm(src) -> tuple:
    """The bytes of a worker's arena, and of what the workers share."""
    return tuple(map(int, re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src).groups()))


# ---------------------------------------------------------------- lowering


def test_stage_shapes(real):
    c, shapes = real
    a, b = qwen.stage_shapes(c, shapes, range(6)), qwen.stage_shapes(c, shapes, range(38, 48))
    assert tuple(a) == qwen.kernel_args(c).bundle and "moe.bias" not in a and "ffn.w13" not in a
    assert a["moe.w13"] == (6 * 128, 1, 1536, 2048) and a["moe.w2"] == (6 * 128, 1, 2048, 768)
    assert a["moe.router"] == (6, 128, 2048) and a["out_proj"] == (6, 2, 2048, 2048) and a["attn.qkv"] == (6, 1, 5120, 2048)
    assert a["embed"] == (151936, 2048) and a["head"] == (1, 1, 1, 128)
    assert b["embed"] == (1, 128) and b["head"] == (1, 1, 152064, 2048) and b["moe.w13.scale"] == (1280, 1, 12, 32, 128)


def test_stages_reject_what_the_kernel_cannot_run(real):
    c, shapes = real
    with pytest.raises(ValueError, match="invalid Qwen3 stage"):
        qwen.stage_shapes(c, shapes, range(40, 49))
    with pytest.raises(ValueError, match="two selected experts each"):
        qwen.stage_shapes(replace(c, moe=replace(c.moe, top_k=4)), shapes, range(1))
    with pytest.raises(ValueError, match="moe.router shape"):
        qwen.stage_shapes(c, {**shapes, "moe.router": (48, 64, 2048)}, range(1))
    with pytest.raises(ValueError, match="no tensor-parallel decode"):
        qwen.make_decode(c, shapes, 4096, 4096, range(1), tensor_parallel=True)
    with pytest.raises(ValueError, match="no streamed KV"):
        qwen.make_decode(c, shapes, 4096, 4096, range(1), streamed_kv=True)
    # A stage's experts are one buffer below 2 GiB.
    with pytest.raises(ValueError, match="11 layers exceed one buffer, which holds 10 layers"):
        qwen.make_decode(c, shapes, 4096, 4096, range(11))
    with pytest.raises(ValueError, match="resident experts exceed one buffer"):
        make_prefill(c, shapes, 128, 4096, 4096, workers=4)


@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("layers", [range(10), range(10, 20), range(38, 48), None], ids=["first", "middle", "last", "whole"])
def test_30b_stages_lower(real, arch, layers):
    """Within the 8 MiB VTCM, at 4096 positions: a stage of the 30B, and a
    kernel with both ends, for which the model is cut to 10 layers."""
    c, shapes = real
    if layers is None:
        c = replace(c, layer_types=(FULL,) * 10)
        shapes, layers = bundle_shapes(c), range(10)
    func = qwen.make_decode(c, shapes, 4096, 4096, layers)
    _, src, params, _ = qwen.lower_stage(func, _target(arch), c)
    names = qwen.kernel_args(c).buffers
    assert len(params) == len(names) + 4  # count, pos0, n_forced and t
    registered = dict(zip(names, params))
    # The buffers of the one layer that any stage has.
    assert registered["moe.w13"].shape == [128, 1, 1536, 2048] and registered["moe.router"].shape == [1, 128, 2048]
    assert registered["part"].shape == [8, 2048] and registered["mix"].shape == [1, 4096]
    arena, shared = vtcm(src)
    print(f"\n{arch} {layers}: worker arena {arena} B, {shared} B shared, {len(src)} B of source")
    assert shared == 128 * 2048 * 4 and NW * arena + shared <= 8 << 20
    # In attention's loop over key blocks, then after attention, out_proj and
    # the experts. The head's loop has one every 16 of a worker's 594 blocks,
    # the 592nd is among the last three, which are unrolled, and one more
    # comes before the proposals merge.
    assert src.count("tl_cooperative_checkpoint(") == 4 + 3 * (layers.stop == c.layers)
    assert "tl_hvx_exp(" in src and not re.search(r"[^_a-z]exp\(", src)


# ---------------------------------------------------------------- routing


def _routing_kernel(rows, E, top_k, fast):
    @T.prim_func
    def routing(
        logit: T.Tensor((rows, E), "float32"),
        s_out: T.Tensor((rows, E), "float32"),
        sel_out: T.Tensor((rows, top_k), "int32"),
        wts_out: T.Tensor((rows, top_k), "float32"),
    ):
        if fast:
            T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            s = T.alloc_fragment((1, E), "float32")
            score = T.alloc_fragment((1, E), "float32")
            idx = T.alloc_fragment((1, E), "float32")
            best = T.alloc_fragment((1,), "float32")
            besti = T.alloc_fragment((1,), "float32")
            sel = T.alloc_local((top_k,), "int32")
            wts = T.alloc_local((top_k,), "float32")
            for r in T.serial(rows):
                route_softmax(lambda j, r=r: logit[r, j], s, score, idx, best, besti, sel, wts, E, top_k)
                for j in T.Parallel(E):
                    s_out[r, j] = s[0, j]
                for k in T.unroll(top_k):
                    sel_out[r, k] = sel[k]
                    wts_out[r, k] = wts[k]

    return routing


@pytest.mark.parametrize("arch", ["v79", "v73"])
def test_softmax_routing_stays_accurate_under_fast_math(arch):
    ((_, src, _, _),) = lower_kernels([(_routing_kernel(4, 128, 8, True), [])], target=_target(arch))
    assert "tl_hvx_exp(" in src and "tl_hvx_exp_fast" not in src and not re.search(r"[^_]exp\(", src)
    assert "tl_hvx_div_fast" not in src and "((double)" in src


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("fast", [False, True], ids=["ieee", "fast_math"])
def test_softmax_routing_matches_the_model(arch, fast, tmp_path):
    """The experts are the model's exactly, ties included, and the weights too
    from the device's own exponentials."""
    from test_tilelang_hexagon_llm_qwen3_decode_sim import _simulate

    rows, calls, E, top_k = 128, 6, 128, 8
    logits = np.random.default_rng(30).normal(0, 2.5, (calls, rows, E)).astype(np.float32)
    logits[0, ::4, [3, 70, 127]] = logits[0, ::4].max(-1) + 1  # three tie at the top
    last = logits[1]
    last[0] = 0.5  # all equal
    last[1] = -1
    last[1, 60:66] = 5
    last[1, [2, 90, 91]] = 1  # three tie for the last two places
    last[2] = -500  # the rest vanish next to the best
    last[2, 9] = 500
    last[3] = np.linspace(-90, 0, E)  # through the smallest normal numbers
    cases = [
        [torch.from_numpy(rows_), torch.zeros(rows, E), torch.zeros(rows, top_k, dtype=torch.int32), torch.zeros(rows, top_k)]
        for rows_ in logits
    ]
    out = _simulate(tmp_path, arch, _routing_kernel(rows, E, top_k, fast), cases, 3)
    s, sel, wts = (np.stack([o[i].numpy() for o in out]) for i in range(3))
    want = moe.softmax_scores(logits)
    error = np.abs(s.astype(np.float64) - want).max()
    ref_sel, ref_wts = moe.route_softmax(want, logits, top_k)
    print(f"\n{arch}: exp within {error:.1e}, weights within {np.abs(wts - ref_wts).max():.1e} of the model's")
    assert error <= EXP_ERROR
    own_sel, own_wts = moe.route_softmax(s, logits, top_k)
    assert np.array_equal(sel, own_sel) and np.array_equal(sel, ref_sel)
    assert np.array_equal(wts.view(np.int32), own_wts.view(np.int32))
    assert np.abs(wts - ref_wts).max() <= 1e-6 and np.abs(wts.sum(-1) - 1).max() <= 1e-6
    assert sel[1, 1].tolist() == [60, 61, 62, 63, 64, 65, 2, 90] and sel[1, 0].tolist() == list(range(8))


# ---------------------------------------------------------------- whole runs


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    c, w = tiny_qwen3_moe(SEED)
    path = str(tmp_path_factory.mktemp("qwen3_moe_decode") / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w))
    return c, path


def stage_arguments(c, header, path, layers) -> tuple:
    """The kernel's buffer arguments {name: (shape, dtype)}, and their initial
    bytes: its slices of the bundle, the RoPE tables, a poisoned KV cache,
    the prompt and greedy sampling. The rest starts as NaN."""
    shapes = {name: tuple(t["shape"]) for name, t in header["tensors"].items()}
    args, D, V, last = qwen.kernel_args(c), c.dim, c.vocab, layers.stop == c.layers
    n, KV = len(layers), c.kv_heads
    out = {name: (shape, header["tensors"][name]["dtype"]) for name, shape in qwen.stage_shapes(c, shapes, layers).items()}
    tables = dict(zip(("cos", "sin"), rope_tables(c, MAX_POS)))
    out |= {name: (tuple(t.shape), "float32") for name, t in tables.items()}
    out |= {"kv_k": ((n * KV, MAX_POS, 128), "float16"), "kv_v": ((n * KV * 4, MAX_POS, 32), "float16")}
    out |= {"x": ((1, D), "float32"), "mix": ((1, c.heads * c.head_dim), "float32"), "part": ((c.moe.top_k, D), "float32")}
    out |= {"cand": ((NW, 4), "float32"), "tokens": ((MAX_TOKENS,), "int32"), "logits": ((1, V if last else 32), "float32")}
    out |= {"scores": ((MAX_TOKENS,), "float32"), "sampling": ((2,), "float32"), "xs": ((1, D), "float32")}
    assert tuple(out) == args.buffers
    data = {}
    for name, (shape, dtype) in out.items():
        size = prod(shape) * BITS[dtype] // 8
        t = header["tensors"].get(name)
        if name in args.stacks or (t is not None and tuple(t["shape"]) == shape):
            raw = bundle.read_tensor(path, header, name).contiguous().view(torch.uint8).reshape(-1).numpy()
            entry = len(raw) // c.layers
            raw = raw[layers.start * entry : layers.stop * entry] if name in args.stacks else raw
        elif name in tables:
            raw = tables[name].numpy()
        elif name == "tokens":
            raw = np.full(shape, -1, np.int32)
            raw[: len(PROMPT)] = PROMPT
        elif name == "sampling":
            raw = np.zeros(shape, np.float32)
        elif dtype == "float16":
            raw = np.full(size // 2, np.nan, np.float16)
        else:
            raw = np.full(size // 4, np.nan, np.float32) if size % 4 == 0 else np.zeros(size, np.uint8)
        raw = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
        assert raw.nbytes == size, (name, raw.nbytes, size)
        data[name] = raw
    return out, data


def _rel(got, want) -> float:
    return float(np.abs(np.asarray(got, np.float64) - want).max() / np.abs(want).max())


def fp16_attention(q, k, v, mask):
    """The kernel's binary16 roundings in attention (common/attention.attend),
    which the decode reference leaves out: the scaled queries, the KV cache,
    the probabilities relative to the best, and the output."""
    scores = (q * q.shape[-1] ** -0.5).half().float() @ k.half().float().transpose(1, 2)
    scores = scores.masked_fill(mask, float("-inf"))
    p = torch.exp(scores - scores.amax(-1, keepdim=True))
    return (p.half().float() @ v.half().float() / p.sum(-1, keepdim=True)).half().float()


def reference(path, tokens, steps) -> list:
    """BundleModel's decode arithmetic, with fp16_attention, on
    tokens[:steps]: each step's logits, each layer's output residual, and its
    router logits."""
    model = BundleModel(path).decode_model
    model._attention_values = fp16_attention
    hidden, routers = {}, {}

    def record_layer(i, x, state, slot):
        out = type(model)._layer(model, i, x, state, slot)
        hidden[i] = out[-1].numpy().copy()
        return out

    def record_route(i, x):
        routers[i] = moe.router_logits(x.numpy(), model.w[f"model.layers.{i}.feed_forward.gate.weight"].numpy())[-1]
        return type(model)._route(model, i, x)

    model._layer, model._route = record_layer, record_route
    state, out = model.new_state(), []
    with torch.no_grad():
        for t in range(steps):
            logits = model.decode(int(tokens[t]), state).numpy()
            out.append({"logits": logits, "hidden": dict(hidden), "routers": dict(routers)})
    return out


def check_run(c, path, parts, run, label=""):
    """Check the tokens, logits, scores and residuals of a run, and that each
    stage's last layer ran the reference's experts, with their weights:
    ``part`` holds each slot's weighted output."""
    tokens = run["steps"][-1]["tokens"]
    assert tokens[: len(PROMPT)].tolist() == PROMPT
    ref = reference(path, tokens, len(run["steps"]))
    model, K = BundleModel(path).decode_model, c.moe.top_k
    stats = {"logits": 0.0, "xs": 0.0, "parts": 0.0}
    routers = 0.0
    chosen = set()
    for t, (dev, want) in enumerate(zip(run["steps"], ref)):
        # SEED leaves no doubt about which experts are selected.
        for layer, logits in want["routers"].items():
            best = np.sort(logits.astype(np.float64))[::-1]
            assert best[K - 1] - best[K] > 2 * ROUTER_TOL, f"step {t} layer {layer}: a near tie, choose another seed"
        for i, layers in enumerate(parts):
            last = layers.stop - 1
            p = f"model.layers.{last}."
            x = torch.from_numpy(dev["x"][i].reshape(1, -1).copy())
            hf = model.normalize(x, model.w[p + "ffn_norm.weight"], c.eps)
            own = moe.router_logits(hf.numpy(), model.w[p + "feed_forward.gate.weight"].numpy())[0]
            routers = max(routers, float(np.abs(own.astype(np.float64) - want["routers"][last]).max()))
            sel, wts = (r[0].numpy() for r in type(model)._route(model, last, hf))
            ref_sel, _ = moe.route_softmax(moe.softmax_scores(want["routers"][last]), want["routers"][last], K)
            assert set(sel) == set(ref_sel), f"{label} step {t} layer {last}"
            near_tie_routes(sel, ref_sel, want["routers"][last], 2 * ROUTER_TOL)
            chosen.add((last, *sel.tolist()))
            xq, sa = moe.quantize(hf[0].numpy())
            for k, e in enumerate(sel):
                q = f"{p}feed_forward.experts.{e}."
                w13 = torch.cat([model.w[q + "w1.weight"], model.w[q + "w3.weight"]]).double().numpy()
                y = moe.linear(model.w[q + "w2.weight"].double().numpy(), *moe.hidden(w13, xq, sa))
                stats["parts"] = max(stats["parts"], _rel(dev["part"][i].reshape(K, -1)[k], wts[k] * y))
        stats["logits"] = max(stats["logits"], _rel(dev["logits"].reshape(-1), want["logits"]))
        if t + 1 >= len(PROMPT):
            assert tokens[t + 1] == np.argmax(want["logits"]), f"{label} step {t}"
        else:
            logp = torch.log_softmax(torch.from_numpy(want["logits"]).double(), -1)[PROMPT[t + 1]].item()
            assert abs(dev["scores"][t] - logp) <= 1e-3 * abs(logp), f"{label} step {t}"
        if len(parts) > 1:
            stats["xs"] = max(stats["xs"], _rel(dev["xs"].reshape(-1), want["hidden"][parts[-2].stop - 1]))
    print(
        f"\n{label}: "
        + ", ".join(f"{k} {v:.2e}" for k, v in stats.items())
        + f", router logits {routers:.2e}, {len(chosen)} different routes"
    )
    assert max(stats.values()) <= TOL and routers <= ROUTER_TOL, (stats, routers)
    assert len(chosen) > len(parts)
    return stats


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("cuts", [(), (2,), (1, 2)], ids=["one_stage", "two_stages", "three_stages"])
def test_stages_match_the_reference(tiny_bundle, arch, cuts, tmp_path):
    from test_tilelang_hexagon_llm_lfm2_moe_decode_sim import simulate

    c, path = tiny_bundle
    header = bundle.read_header(path)
    shapes = {name: tuple(t["shape"]) for name, t in header["tensors"].items()}
    bounds = (0, *cuts, c.layers)
    parts = [range(a, b) for a, b in zip(bounds, bounds[1:])]
    kernels = []
    for i, layers in enumerate(parts):
        func = qwen.make_decode(c, shapes, MAX_POS, MAX_TOKENS, layers).with_attr("global_symbol", f"stage{i}")
        name, src, _, _ = qwen.lower_stage(func, _target(arch), c)
        kernels.append((name, src, *stage_arguments(c, header, path, layers), f"{len(layers)}, 0, {len(PROMPT)}, t"))
    run = simulate(tmp_path, arch, kernels, STEPS)
    check_run(c, path, parts, run, f"{arch}, {len(parts)} stage(s)")
