"""Bundle packing for RTN and GPTQ checkpoints."""

from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import torch

from ..model.config import Config
from ..model.reference import LazyWeights
from . import bundle
from .gptq import _Q4Store
from .q4_layout import BLOCK, GROUP, HEAD_ALIGNMENT, SLICE, Q4Layout
from .rtn import rtn

ZERO_GROUP_SCALE = 2.0**-14  # the smallest normal fp16


class Projection(NamedTuple):
    """A stacked Q4 projection of the bundle. Each entry (a layer, or an
    expert) concatenates the rows of its checkpoint tensors."""

    name: str
    keys: list  # [entry] -> the names of its tensors
    rows: int
    cols: int
    width: int  # of a K-slice, at most


class Stack(NamedTuple):
    """A stacked fp32 tensor of the bundle, one checkpoint tensor an entry."""

    name: str
    keys: list
    shape: tuple  # of an entry


def expert_width(c: Config) -> int:
    """The K-slice of an expert's w2. LFM2-MoE's is half an expert wide, so
    that its dense layers' ffn.w2 shares the stream block shape. Qwen3-MoE
    has no dense layers, and its smaller experts' w2 is one slice."""
    return c.moe.ff if c.is_qwen3 else c.moe.ff // 2


def projections(c: Config) -> list:
    """The bundle's Q4 projections, in its order.

    A MoE adds its experts, stacked on a flattened (MoE layer, expert) axis:
    entry l * experts + e."""
    D, F = c.dim, c.ff
    conv = [i for i in range(c.layers) if not c.is_attention(i)]
    attn = list(c.attention_layers)
    dense = [i for i in range(c.layers) if not c.is_moe_layer(i)]
    Q, KV = c.heads * c.head_dim, c.kv_heads * c.head_dim

    def layer_keys(layers, parts):
        return [[f"model.layers.{i}.{part}.weight" for part in parts(i)] for i in layers]

    out = []
    if conv:
        out.append(Projection("conv.in_proj", layer_keys(conv, lambda i: ["conv.in_proj"]), 3 * D, D, SLICE))
    if attn:
        qkv = layer_keys(attn, lambda i: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])
        out.append(Projection("attn.qkv", qkv, Q + 2 * KV, D, SLICE))
        if c.head_gate:
            gate = layer_keys(attn, lambda i: ["self_attn.gate_proj"])
            out.append(Projection("attn.gate", gate, math.ceil(c.heads / BLOCK) * BLOCK, D, SLICE))
    out_proj = layer_keys(range(c.layers), lambda i: ["self_attn.out_proj" if c.is_attention(i) else "conv.out_proj"])
    out.append(Projection("out_proj", out_proj, D, Q if attn else D, SLICE))
    if dense:
        out.append(Projection("ffn.w13", layer_keys(dense, lambda i: ["feed_forward.w1", "feed_forward.w3"]), 2 * F, D, SLICE))
        out.append(Projection("ffn.w2", layer_keys(dense, lambda i: ["feed_forward.w2"]), D, F, expert_width(c) if c.is_moe else SLICE))
    if c.is_moe:
        experts = [f"model.layers.{i}.feed_forward.experts.{e}." for i in c.moe_layers for e in range(c.moe.experts)]
        out.append(Projection("moe.w13", [[p + "w1.weight", p + "w3.weight"] for p in experts], 2 * c.moe.ff, D, SLICE))
        out.append(Projection("moe.w2", [[p + "w2.weight"] for p in experts], D, c.moe.ff, expert_width(c)))
    return out


def stacks(c: Config) -> list:
    """The bundle's fp32 stacks, in its order after the embedding: the norms,
    the conv taps, and the routers as exact copies of their bf16 weights."""
    D, HD = c.dim, c.head_dim
    every, attn = range(c.layers), c.attention_layers
    conv = [i for i in every if not c.is_attention(i)]

    def stack(name, key, layers, *shape):
        return Stack(name, [f"model.layers.{i}.{key}" for i in layers], shape)

    out = [stack("op_norm", "operator_norm.weight", every, D), stack("ffn_norm", "ffn_norm.weight", every, D)]
    if c.sandwich_norm:
        out += [stack("post_op_norm", "post_operator_norm.weight", every, D), stack("post_ffn_norm", "post_ffn_norm.weight", every, D)]
    if attn:
        out += [stack("q_norm", "self_attn.q_layernorm.weight", attn, HD), stack("k_norm", "self_attn.k_layernorm.weight", attn, HD)]
    if conv:
        out.append(stack("conv", "conv.conv.weight", conv, c.conv_taps, D))
    if c.is_moe:
        out.append(stack("moe.router", "feed_forward.gate.weight", c.moe_layers, c.moe.experts, D))
        if c.moe.expert_bias:
            out.append(stack("moe.bias", "feed_forward.expert_bias", c.moe_layers, c.moe.experts))
    return out


def stack_entry(stack: Stack, t: torch.Tensor) -> torch.Tensor:
    """An entry of `stack` from its checkpoint tensor."""
    if stack.name == "conv":  # depthwise [dim, 1, taps]
        t = t[:, 0, :].t()
    if t.shape != stack.shape:
        raise ValueError(f"{stack.name} has shape {tuple(t.shape)}, expected {stack.shape}")
    return t.float().contiguous()


def pack_entry(p: Projection, layout: Q4Layout, parts: list) -> tuple:
    """An entry's packed codes and fp16 scales from the (codes, scales, ...)
    of its tensors."""
    codes = torch.cat([part[0] for part in parts])
    sc = torch.cat([part[1] for part in parts])
    if p.name == "attn.gate":  # one row a head
        pad = (0, 0, 0, p.rows - len(codes))
        codes = torch.nn.functional.pad(codes, pad, value=2 ** (layout.bits - 1))
        sc = torch.nn.functional.pad(sc, pad)
    if codes.shape != (p.rows, p.cols):
        raise ValueError(f"{p.name} has shape {tuple(codes.shape)}, expected {(p.rows, p.cols)}")
    levels = codes.sub_(2 ** (layout.bits - 1))
    # An all-zero group's scale is arbitrary: the smallest normal fp16 keeps normal_scales for the prefill paths.
    zero = (levels.view(*sc.shape, layout.group) == 0).all(-1)
    return layout.pack(levels), layout.pack_scales(torch.where(zero, ZERO_GROUP_SCALE, sc))


EXPERTS = ("moe.w13", "moe.w2")


def build_tensors(c: Config, weights, q: dict | _Q4Store | None = None, *, expert_records: bool = False):
    """Pack GPTQ results `q`, or round the checkpoint to nearest as it is read.
    Only the current projection's fp16 scales wait for the codes to be written.

    The checkpoint's tensors are read only when their data is written.

    `expert_records` puts a MoE's experts into records (bundle.py), which a
    pool of experts needs. Qwen3-MoE's always are."""
    if expert_records and not c.is_moe:
        raise ValueError(f"{c.family} has no experts to put into records")
    records = c.is_moe and (expert_records or c.is_qwen3)
    if c.is_moe:
        _check_moe_layout(c, q)
    D, V = c.dim, c.vocab
    tensors, quant = {}, {}
    # The disk-backed Qwen3 projections use the same format as RTN. Their
    # scales are classified during packing and both vocabulary matrices use RTN.
    eager = q is not None and not isinstance(q, _Q4Store)

    def projection(p: Projection):
        """One entry at a time (a layer, or an expert)."""
        name, keys = p.name, p.keys
        bits, group = q[keys[0][0]][2:] if eager else (4, GROUP)
        layout = Q4Layout.projection(len(keys), p.rows, p.cols, p.width, bits, group)
        normal = eager and all(bundle.scales_are_normal(q[k][1].half()) for layer in keys for k in layer)
        quant[name] = {**layout.quant, "normal_scales": normal}
        scales = []

        def chunks():
            scales.clear()
            for entry in keys:
                codes, sc = pack_entry(p, layout, [rtn(weights[k].float(), bits, group) if q is None else q[k] for k in entry])
                scales.append(sc)
                yield codes
                del codes
            quant[name]["normal_scales"] = all(bundle.scales_are_normal(sc) for sc in scales)

        def scale_chunks():
            yield from scales
            scales.clear()

        in_record = (True,) if records and name in EXPERTS else ()
        tensors[name] = (chunks, f"int{bits}", layout.shape, "panel", *in_record)
        tensors[name + ".scale"] = (scale_chunks, "float16", layout.scale_shape, "row_major", *in_record)

    for p in projections(c):
        projection(p)

    head_layout = Q4Layout.head(c, q["lm_head.weight"][2] if eager else 8)
    hb, padded = head_layout.bits, head_layout.rows
    head_scale = torch.zeros(padded, dtype=torch.float16)
    embed_scale = torch.empty(V, dtype=torch.float32)

    def rows(key, bits, scale):
        if not eager:
            w = weights.stored(key) if isinstance(weights, LazyWeights) else weights[key]
        for span in head_layout.spans(0, V):
            if not eager:
                codes, sc, _, _ = rtn(w[span].float(), bits, None)
            else:
                codes, sc = q[key][0][span], q[key][1][span]
            scale[span] = sc[:, 0]
            yield (codes - 2 ** (bits - 1)).view(torch.int8)

    def head():
        for levels in rows("lm_head.weight", hb, head_scale):
            if not c.tied and len(levels) % HEAD_ALIGNMENT:
                levels = torch.nn.functional.pad(levels, (0, 0, 0, padded - V))
            yield head_layout.pack(levels)
        quant["head"]["normal_scales"] = bundle.scales_are_normal(head_scale)

    normal = eager and padded == V and bundle.scales_are_normal(q["lm_head.weight"][1].half())
    tensors["head"] = (head, f"int{hb}", head_layout.shape, "panel")
    tensors["head.scale"] = (head_scale, "float16", head_layout.scale_shape, "row_major")
    quant["head"] = {**head_layout.quant, "normal_scales": normal}
    if not c.tied:
        quant["head"]["padded_rows"] = padded
    key = "lm_head.weight" if c.tied else "model.embed_tokens.weight"
    tensors["embed"] = (lambda: rows(key, hb if c.tied else 8, embed_scale), "int8", (V, D), "row_major")
    tensors["embed.scale"] = (embed_scale, "float32", (V,), "row_major")

    for st in stacks(c):
        # Bound now: the loop goes on before the data is read.
        data = partial(lambda st: (stack_entry(st, weights[key]) for key in st.keys), st)
        tensors[st.name] = (data, "float32", (len(st.keys), *st.shape), "row_major")
    if c.is_moe and c.moe.scoring == "sigmoid" and not c.moe.expert_bias:
        shape = (len(c.moe_layers), c.moe.experts)
        tensors["moe.bias"] = (torch.zeros(shape), "float32", shape, "row_major")
    tensors["final_norm"] = (lambda: weights["model.embedding_norm.weight"].float(), "float32", (D,), "row_major")
    return tensors, quant


def _check_moe_layout(c: Config, q):
    """Each expert's w2 has K-slices of whole scale groups, and both expert
    matrices have whole row blocks."""
    m, family = c.moe, c.family
    if q is not None:
        raise ValueError(f"{family} bundles use round to nearest (quantize.py --rtn)")
    width = GROUP * m.ff // expert_width(c)
    if m.ff % width or (2 * m.ff) % BLOCK or c.dim % BLOCK:
        raise ValueError(f"{family} Q4 needs an expert width divisible by {width} and a dimension divisible by {BLOCK}")
