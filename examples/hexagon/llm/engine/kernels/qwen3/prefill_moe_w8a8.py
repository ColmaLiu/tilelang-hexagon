"""One batch through a Qwen3-MoE stage. The attention is Qwen3's with
more queries per KV head and an output projection wider than the residual.
Every FFN runs the shared expert loop with unbiased softmax routing."""

from types import SimpleNamespace

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout

from ...model.config import FULL
from ...weights.q4_layout import SLICE
from ..common.kv import POS_BLOCK, kv_layouts, kv_plan
from ..common.moe_prefill import expert_loop, norm_route, pool_state, routing_state
from ..common.rope import RopeLayout
from ..common.w8a8 import B, R, ATT, DOWN_ROWS, gate_unroll, workspace_view
from . import decode_q4 as stage
from . import prefill_w8a8 as attn

SLAB = 512


def buffer_args(c, pool):
    return (
        *stage.kernel_args(c).stacks,
        "embed",
        "embed.scale",
        "cos",
        "sin",
        "kv_k",
        "kv_v",
        "batch_x",
        "hid",
        "queries",
        "codes",
        "expert_out",
        "tokens",
        *(("pool",) if pool else ()),
    )


def schedule(c, shapes, tb, workers):
    if tb not in (128, 256, 512, 1024) or workers not in (4, 6) or (workers == 6 and tb > 512):
        raise ValueError("Qwen3-MoE needs 4 or 6 workers and 128/256/512/1024 rows (at most 512 on 6 workers)")
    D, F, Q = c.dim, c.moe.ff, c.heads * c.head_dim
    parts, width = shapes["out_proj"][1::2]
    if parts not in (1, 2) or parts * width != Q or width > SLICE:
        raise ValueError("Qwen3-MoE needs one or two output projection slices")
    if max(D, F) > SLICE or any(shapes[k][1] != 1 for k in ("attn.qkv", "moe.w13", "moe.w2")):
        raise ValueError("Qwen3-MoE needs single-slice QKV and experts")
    # Two converted panels suffice for a head or one column of out_proj.
    # Split the eight queries of a KV head into jobs that fit beside the
    # shared router and both slices of packed activations.
    group = c.heads // c.kv_heads
    heads = max(i for i in range(1, (2 if tb == 1024 else 4) + 1) if group % i == 0)
    return SimpleNamespace(
        tb=tb,
        workers=workers,
        d=D,
        parts=1,
        out_parts=parts,
        out_width=width,
        group=heads,
        splits=group // heads,
        parts_e=1,
        fq_e=F,
        slab_e=min(tb, SLAB),
    )


def scratch_shapes(c, tb):
    D, Q = c.dim, c.heads * c.head_dim
    # The last w2 store can extend to the end of a whole slab.
    return {
        "hid": ((tb, max(Q, c.moe.ff)), "float16"),
        "queries": ((c.heads, tb, c.head_dim), "float16"),
        "codes": ((tb, D), "uint8"),
        "expert_out": ((tb * c.moe.top_k + min(tb, SLAB), D), "float32"),
    }


def expert_buffers(bf, codes, expert_out, expert_gate_unroll):
    """Reuse the attention panels and arena after the out_proj barrier."""
    plan = bf.plan
    return SimpleNamespace(
        worker=bf.worker,
        expert_gate_unroll=expert_gate_unroll,
        tp=False,
        profile=False,
        f_col=0,
        eps=bf.eps,
        x=bf.x,
        hid=bf.hid,
        codes=codes,
        expert_out=expert_out,
        work=bf.work,
        aq=bf.aq,
        sa=bf.sa,
        weights={k: p.tile for k, p in bf.panels.items()},
        up_weight=bf.panels[plan.d].w[1],
        sw=bf.sw[0],
        bias=bf.bias[0],
        shift=bf.shift[0],
        narrow=bf.narrow[0],
        out_ring=workspace_view(bf.work, (2 * R, B), "float16", bf.offset),
        down_ring=T.alloc_shared((2, DOWN_ROWS, plan.fq_e), "float16"),
        down_codes=T.alloc_shared((DOWN_ROWS, plan.fq_e), "uint8"),
        acc=bf.acc,
        down_col=workspace_view(bf.work, (plan.slab_e, B), "float32", bf.offset),
    )


@T.macro
def boundary(bf, times, batch, layer, index: int, page=None):
    T.dma_wait()
    T.sync_grid()


def make_prefill(c, shapes, tb, max_pos, max_tokens, layers=None, *, workers, target=None, slots=None, by_layer=False):
    """The decode stage's weights and KV, with the experts in `slots` records
    when pooled. A pool request uses stage-relative layer numbers.
    With `by_layer`, the argument before pos0 selects a layer of this
    stage or the whole stage (-1)."""
    layers = range(c.layers) if layers is None else layers
    sh = stage.stage_shapes(c, shapes, layers)
    if not 0 < max_pos <= 40960 or max_pos % POS_BLOCK or max_tokens <= 0:
        raise ValueError("Qwen3 needs a positive token capacity and 256-aligned context up to 40960")
    plan = schedule(c, sh, tb, workers)
    L, D, KH, HD = len(layers), c.dim, c.kv_heads, c.head_dim
    E, top_k = c.moe.experts, c.moe.top_k
    if slots is None:
        if by_layer:
            raise ValueError("a layer at a time needs a pool")
        if stage.expert_layers(sh["moe.w13"], c) < L:
            raise ValueError("Qwen3-MoE stage's resident experts exceed one buffer")
    else:
        if not 0 < slots <= min(c.layers * E, ((1 << 31) - 1) // (D * c.moe.ff)):
            raise ValueError("invalid number of expert slots")
        for key in stage.kernel_args(c).stacks:
            if key.startswith("moe.w"):
                sh[key] = (slots, *sh[key][1:])
    rows = kv_plan(c, max_pos, layers)[2]
    split_v = attn.split_v_dma(rows, target)
    expert_gate_unroll = gate_unroll(target)
    first = layers.start == 0
    rope = RopeLayout(c)
    scratch = scratch_shapes(c, tb)
    panel_counts = {plan.fq_e: 1, plan.out_width: plan.out_parts, D: 2}
    # Leave room for two converted panels, both raw slots and the
    # conversion factors. The epilogue shares its space with the w2 slab.
    # Flash uses the entire arena between projections.
    arena = (608 if tb == 1024 else 640) * 1024
    offset = (3 * B + 6) * SLICE
    run_experts = expert_loop(c, plan, L, workers, 1, boundary, boundary)

    @T.prim_func
    def prefill(
        qkv_w: T.Tensor(sh["attn.qkv"], "int4"),
        qkv_s: T.Tensor(sh["attn.qkv.scale"], "float16"),
        out_w: T.Tensor(sh["out_proj"], "int4"),
        out_s: T.Tensor(sh["out_proj.scale"], "float16"),
        e13_w: T.Tensor(sh["moe.w13"], "int4"),
        e13_s: T.Tensor(sh["moe.w13.scale"], "float16"),
        e2_w: T.Tensor(sh["moe.w2"], "int4"),
        e2_s: T.Tensor(sh["moe.w2.scale"], "float16"),
        op_norm: T.Tensor(sh["op_norm"], "float32"),
        ffn_norm: T.Tensor(sh["ffn_norm"], "float32"),
        q_norm: T.Tensor(sh["q_norm"], "float32"),
        k_norm: T.Tensor(sh["k_norm"], "float32"),
        router: T.Tensor(sh["moe.router"], "float32"),
        embed: T.Tensor(sh["embed"], "int8"),
        embed_s: T.Tensor(sh["embed.scale"], "float32"),
        rope_cos: T.Tensor(rope.shape(max_pos), "float32"),
        rope_sin: T.Tensor(rope.shape(max_pos), "float32"),
        kv_k: T.Tensor((KH, rows, HD), "float16"),
        kv_v: T.Tensor((KH, rows, HD), "float16"),
        x: T.Tensor((tb, D), "float32"),
        hid: T.Tensor(*scratch["hid"]),
        queries: T.Tensor(*scratch["queries"]),
        codes: T.Tensor(*scratch["codes"]),
        expert_out: T.Tensor(*scratch["expert_out"]),
        tokens: T.Tensor((max_tokens,), "int32"),
        pool: T.Tensor((32,), "int32"),
        first_record: T.int32,
        only: T.int32,
        pos0: T.int32,
        n: T.int32,
        batch: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(workers, num_workers=workers, cooperative=True) as w:
            T.annotate_dma_only(x, hid, codes, expert_out)
            T.annotate_write_through(kv_k, kv_v, queries)
            bf = attn.buffers(
                plan, w, x, hid, None, c.eps, False, split_v, 0, False, 0, 0, arena=arena, offset=offset, panel_counts=panel_counts
            )
            out_plan = SimpleNamespace(**{**vars(plan), "parts": plan.out_parts})
            bo = SimpleNamespace(**{**vars(bf), "plan": out_plan})
            be = expert_buffers(bf, codes, expert_out, expert_gate_unroll)
            rt = routing_state(tb, E, D, top_k)
            experts = None if slots is None else pool_state(pool, first_record, E, slots, repeat=only >= 0 if by_layer else None, layers=L)
            io = SimpleNamespace(
                k=kv_k, v=kv_v, queries=queries, cos=rope_cos, sin=rope_sin, span=rope.spans[FULL].start, q_norm=q_norm, k_norm=k_norm
            )
            fa = attn.flash_workspace(bf.work, plan.group, split_v)
            mapping = attn.layouts(bf, (qkv_w, out_w, e13_w, e2_w))
            mapping.update(kv_layouts(kv_k, kv_v))
            mapping.update(kv_layouts(fa.k, fa.v))
            for buf in (fa.s, fa.p, fa.q, queries):
                mapping[buf] = make_hmx_activation_layout(buf)
            T.annotate_layout(mapping)
            base = pos0 + batch * tb
            valid = T.min(n - batch * tb, tb)
            if first and (only <= 0 if by_layer else True):
                ew = workspace_view(bf.work, (D,), "int8")
                erow = workspace_view(bf.work, (D,), "float32", D)
                for wave in T.serial(T.ceildiv(T.ceildiv(valid, ATT) * ATT - w, workers)):
                    row = T.min(wave * workers + w, tb - 1)
                    token = T.min(T.max(tokens[T.min(batch * tb + row, n - 1)], 0), c.vocab - 1)
                    T.copy(embed[token, :], ew)
                    for k in T.Parallel(D):
                        erow[k] = T.Cast("float32", ew[k]) * embed_s[token]
                    T.dma_copy(erow, x[row, :])
                    T.dma_wait()
                T.sync_grid()
            for layer in T.serial(
                T.min(T.max(only, 0), L - 1) if by_layer else 0,
                T.Select(only < 0, L, T.min(only + 1, L)) if by_layer else L,
            ):
                attn.pack_rows(bf, x, 0, op_norm, layer, valid, 1, D, True)
                T.dma_wait()
                T.sync_grid()
                attn.qkv(bf, qkv_w, qkv_s, layer, valid, base, io)
                T.sync_grid()
                attn.flash(bf, io, fa, layer, base, valid, plan.group, KH * plan.splits, max_pos, plan.splits)
                T.sync_grid()
                attn.pack_rows(bo, hid, 0, None, layer, valid, plan.out_parts, plan.out_width, False)
                T.sync_grid()
                if w == 0:
                    T.dma_copy(router[layer, :, :], rt.rv)
                attn.residual_columns(bo, out_w, out_s, layer, valid, 0, False)
                T.dma_wait()
                T.sync_grid()
                norm_route(be, rt, ffn_norm, layer, None, layer, valid, D, workers)
                T.sync_grid()
                run_experts(be, be, rt, e13_w, e13_s, e2_w, e2_s, experts, layer, valid, w, None, batch, layer, None, tb, n)

    if not by_layer:
        params = list(prefill.params)
        del params[-4]  # only
        buffers = prefill.buffer_map
        if slots is None:
            page = params[-5]
            del params[-5:-3]
            buffers = {k: v for k, v in buffers.items() if not k.same_as(page)}
        prefill = type(prefill)(params, prefill.body, prefill.ret_type, buffers, prefill.attrs)
    prefill = prefill.with_attr("hexagon.batch_panel_loads", 1)
    return prefill.with_attr("global_symbol", f"prefill_qwen3_moe_{layers.start}_{layers.stop}")
