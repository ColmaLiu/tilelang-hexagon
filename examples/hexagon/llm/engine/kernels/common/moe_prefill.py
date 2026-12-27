"""The parts of a mixture-of-experts W8A8 prefill that do not depend on the
model: the rows of a batch grouped by expert.

- ``count_routes`` and ``route_table`` sort a batch's routes by expert, all
  workers sharing the work, into the state of ``routing_state``;
- ``gather`` packs an expert's rows for the GEMM;
- ``expert_down`` runs an expert's w2, whose rows go to the expert's place in
  ``expert_out``;
- ``combine_rows`` adds each token's experts to the residual in top-k order.

`rt` is the state of ``routing_state``. `bf` holds a worker's buffers: codes
[tb, D] uint8, expert_out [slots, D] fp32 and x [tb, D] fp32, the batch's
quantized FFN input, the experts' outputs by expert and the residual; its
workspace (work) and packed rows (aq, sa); and what common/w8a8.py takes.

The experts' weights can be in a record pool (common/moe.py) with fewer slots
than a batch has experts (``pool_state``). Its kernel runs them one after
another, all workers on each:

- once the table is complete, worker 0 requests every expert with rows, in
  the order in which they run (``request_experts``);
- each worker waits for an expert after a grid barrier that follows the
  request, and before its first DMA from the weights (``wait_expert``);
- after the expert's last pass every worker drains its DMA and meets the
  others. Only DMA reads the weights, and it fetches ahead only within the
  expert, so nothing reads the slot any more and worker 0 releases it
  (``release_expert``).

So one slot is enough here. The agent reads as many experts ahead as other
slots allow. A pool that also serves a decode needs its top_k.

Grid barriers, which are the kernel's resource checkpoints, lie on both sides
of each wait. A call with many misses waits long in all, but between two
checkpoints for one expert only.
"""

from types import SimpleNamespace

from tilelang.hexagon import language as T

from .gang import ready
from .moe import route, route_softmax, router_logits
from .profile_prefill import EPILOGUE, GEMM, WEIGHT_WAIT, finish, start, wait, QUANTIZE, ROUTER_LOGITS, ROUTES, MOE_PHASES, MOE_COUNTERS
from .w8a8 import (
    ATT,
    B,
    R,
    fetch_panel,
    gemm_chunk,
    prepare,
    workspace_view,
    OUTLINE,
    activation_code,
    quant_multipliers,
    gate_up,
    quantize_down,
)

ROUTE_ROWS = 8  # consecutive rows that a worker routes: a group of routing_state's counts
GATHER = 8  # expert rows a gather wave: one DMA each
COMBINE = 2  # rows a combine wave: each with its top-k expert rows


NORM_BYTES = 108  # a norm pass's workspace, a column: 8-row ring, rows, codes and weight (LFM2's quantize)
# A worker's profile timestamps after the three that profile_prefill.start
# keeps (_clock): the last barrier's exit, and the current expert's start.
MARK, EXPERT = 3, 4


def route_bytes(D: int, E: int) -> int:
    """A routing pass's workspace: LFM2's norm pass's, then the router
    logits of a group of rows."""
    return NORM_BYTES * D + ROUTE_ROWS * E * 4


@T.macro
def norm_route(bf, rt, norm, layer, bias, mi, valid, K: int, nw: int):
    """The FFN-norm pass of a MoE layer, eight rows of the residual a wave:
    each row normalized, routed (rt.sel, rt.wts) and quantized, its codes to
    bf.codes and its scale to rt.sa. LFM2's quantize normalizes and codes the
    rows alike."""
    nrows = ROUTE_ROWS
    E = int(rt.rv.shape[0])
    top_k = int(rt.sel.shape[1])
    src = bf.x
    ring = workspace_view(bf.work, (2, nrows, K), "float32")
    rows = workspace_view(bf.work, (nrows, K), "float32", 8 * nrows * K)
    qrows = workspace_view(bf.work, (nrows, K), "uint8", 12 * nrows * K)
    weight = workspace_view(bf.work, (K,), "float32", 13 * nrows * K)
    # The router logits, behind LFM2's quantize's buffers.
    logit = workspace_view(bf.work, (nrows, E), "float32", NORM_BYTES * K)
    T.copy(norm[layer, :], weight)
    stats = T.alloc_shared((nrows,), "float32")
    den = T.alloc_shared((32,), "float32")
    scales = T.alloc_shared((32,), "float32")
    rec = T.alloc_shared((32,), "float32")
    groups = T.ceildiv(valid, ATT) * (ATT // nrows)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        first = T.min(bf.worker * nrows, int(src.shape[0]) - nrows)
        T.dma_copy(src[first : first + nrows, :K], ring[0, :, :])
    for wave in T.serial(waves):
        row = T.min((wave * nw + bf.worker) * nrows, int(src.shape[0]) - nrows)
        slot = wave % 2
        if wave + 1 < waves:
            after = T.min(row + nw * nrows, int(src.shape[0]) - nrows)
            T.dma_copy(src[after : after + nrows, :K], ring[(wave + 1) % 2, :, :])
            # The last wave's codes store completes too: qrows is free.
            wait(bf, 1)
        else:
            wait(bf)
        # The norm and the codes count as quantize, as in LFM2's pass.
        start(bf, 0)
        for i, k in T.Parallel(nrows, K):
            rows[i, k] = ring[slot, i, k] * ring[slot, i, k]
        T.reduce_sum(rows, stats, dim=1)
        for i in T.Parallel(32):
            rec[i] = T.rsqrt(stats[i % nrows] * T.float32(1 / K) + T.float32(bf.eps))
        for i, k in T.Parallel(nrows, K):
            rows[i, k] = ring[slot, i, k] * rec[i] * weight[k]
        finish(bf, 0, QUANTIZE)
        start(bf, 0)
        router_logits(rt.rv, rows, logit)
        finish(bf, 0, ROUTER_LOGITS)
        start(bf, 0)
        for r in T.serial(nrows):
            if bias is None:
                route_softmax(lambda j, r=r: logit[r, j], rt.s, rt.score, rt.idx, rt.best, rt.besti, rt.sel_r, rt.wts_r, E, top_k)
            else:
                route(
                    lambda j, r=r: logit[r, j],
                    lambda j: bias[mi, j],
                    rt.s,
                    rt.score,
                    rt.idx,
                    rt.best,
                    rt.besti,
                    rt.sel_r,
                    rt.wts_r,
                    E,
                    top_k,
                )
            for k in T.unroll(top_k):
                rt.sel[row + r, k] = rt.sel_r[k]
                rt.wts[row + r, k] = rt.wts_r[k]
        count_routes(rt, row // nrows, valid)
        finish(bf, 0, ROUTES)
        start(bf, 0)
        T.reduce_absmax(rows, stats, dim=1)
        for i in T.Parallel(32):
            peak = stats[i % nrows]
            den[i] = T.Select(peak > 0, peak, T.float32(1))
            scales[i] = peak * T.float32(1 / 127)
        T.copy(scales[:nrows], rt.sa[row : row + nrows])
        quant_multipliers(den, rec, 0)
        for i, k in T.Parallel(nrows, K, annotations={OUTLINE: 1}):
            v = rows[i, k] * rec[i]
            qrows[i, k] = activation_code(v, "float32", "int32")
        T.dma_copy(qrows, bf.codes[row : row + nrows, :])
        finish(bf, 0, QUANTIZE)
    wait(bf)


def routing_state(tb: int, E: int, D: int, top_k: int) -> SimpleNamespace:
    """The routing state of a batch of tb rows, in a kernel body: the layer's
    router (rv) and the rows' scales (sa), routes (sel, wts), each group of
    ROUTE_ROWS rows' counts of routes by expert (groups) and routing table
    (offsets, toks, tw, pos) in the VTCM that every worker reads, and a
    worker's routing fragments."""
    return SimpleNamespace(
        rv=T.alloc_global((E, D), "float32", scope="global.vtcm"),
        sa=T.alloc_global((tb,), "float32", scope="global.vtcm"),
        sel=T.alloc_global((tb, top_k), "int32", scope="global.vtcm"),
        wts=T.alloc_global((tb, top_k), "float32", scope="global.vtcm"),
        pos=T.alloc_global((tb, top_k), "int32", scope="global.vtcm"),
        toks=T.alloc_global((tb * top_k,), "int32", scope="global.vtcm"),
        tw=T.alloc_global((tb * top_k,), "float32", scope="global.vtcm"),
        offsets=T.alloc_global((E + 1,), "int32", scope="global.vtcm"),
        groups=T.alloc_global((tb // ROUTE_ROWS, E), "int32", scope="global.vtcm"),
        s=T.alloc_fragment((1, E), "float32"),
        score=T.alloc_fragment((1, E), "float32"),
        idx=T.alloc_fragment((1, E), "float32"),
        best=T.alloc_fragment((1,), "float32"),
        besti=T.alloc_fragment((1,), "float32"),
        sel_r=T.alloc_local((top_k,), "int32"),
        wts_r=T.alloc_local((top_k,), "float32"),
    )


def in_order_sum(values):
    """values[0] + values[1] + ..., added in that order."""
    total = values[0]
    for v in values[1:]:
        total = total + v
    return total


def clamp(v, hi):
    return T.max(0, T.min(v, hi))


@T.macro
def count_routes(rt, g, valid):
    """rt.groups[g, e]: how many routes of row group g's valid rows go to
    expert e, for the routing table."""
    E = int(rt.groups.shape[1])
    counts = T.alloc_local((E,), "int32")
    for e in T.vectorized(E):
        counts[e] = 0
    for r in T.serial(ROUTE_ROWS):
        if g * ROUTE_ROWS + r < valid:
            for k in T.unroll(int(rt.sel.shape[1])):
                e = clamp(rt.sel[g * ROUTE_ROWS + r, k], E - 1)
                counts[e] = counts[e] + 1
    for e in T.vectorized(E):
        rt.groups[g, e] = counts[e]


@T.macro
def route_table(rt, valid, worker, nw: int):
    """The routing table of the batch's routes (count_routes' groups), the
    workers sharing it: each expert's count and the offset of its rows,
    which are in token order; the token (toks) and the weight (tw) of each
    row; and the row of each token's k-th expert (pos). Each worker places
    the rows of the groups it routed, g = worker + i * nw, each expert's
    from its offset plus the earlier groups' counts."""
    E = int(rt.groups.shape[1])
    top_k = int(rt.sel.shape[1])
    last = int(rt.toks.shape[0]) - 1
    groups = T.ceildiv(valid, ROUTE_ROWS)
    begin = T.alloc_local((E + 1,), "int32")
    fill = T.alloc_local((E,), "int32")
    for e in T.vectorized(E):
        fill[e] = 0
    for g in T.serial(groups):
        for e in T.vectorized(E):
            fill[e] = fill[e] + rt.groups[g, e]
    begin[0] = 0
    for e in T.serial(E):
        begin[e + 1] = begin[e] + fill[e]
        fill[e] = begin[e]
    if worker == 0:
        for e in T.serial(E + 1):
            rt.offsets[e] = begin[e]
    for g in T.serial(groups):
        if g % nw == worker:
            for r in T.serial(ROUTE_ROWS):
                t = g * ROUTE_ROWS + r
                if t < valid:
                    for k in T.serial(top_k):
                        e = clamp(rt.sel[t, k], E - 1)
                        p = T.min(fill[e], last)
                        rt.toks[p] = t
                        rt.tw[p] = rt.wts[t, k]
                        rt.pos[t, k] = p
                        fill[e] = fill[e] + 1
        else:
            for e in T.vectorized(E):
                fill[e] = fill[e] + rt.groups[g, e]


@T.macro
def gather(bf, rt, offset, count, K: int, nw: int):
    """Rows [0, count) of bf.aq and bf.sa: the codes and scales of an
    expert's rows, tokens rt.toks[offset : offset + count], by DMA waves of
    GATHER single-row copies into a two-slot ring. A last partial wave
    repeats the expert's last row."""
    G = GATHER
    tb = int(bf.codes.shape[0])
    ring = workspace_view(bf.work, (2, G, K), "uint8")
    last = offset + count - 1
    groups = T.ceildiv(count, G)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        for i in T.unroll(G):
            tok = clamp(rt.toks[clamp(T.min(offset + bf.worker * G + i, last), int(rt.toks.shape[0]) - 1)], tb - 1)
            T.dma_copy(bf.codes[tok, :K], ring[0, i, :])
    for wave in T.serial(waves):
        g = wave * nw + bf.worker
        if wave + 1 < waves:
            for i in T.unroll(G):
                tok = clamp(rt.toks[clamp(T.min(offset + (g + nw) * G + i, last), int(rt.toks.shape[0]) - 1)], tb - 1)
                T.dma_copy(bf.codes[tok, :K], ring[(wave + 1) % 2, i, :])
            wait(bf, G)
        else:
            wait(bf)
        row = T.min(g * G, tb - G)
        T.copy(ring[wave % 2, :, :], bf.aq[row : row + G, :K])
        for i in T.serial(G):
            bf.sa[row + i] = rt.sa[clamp(rt.toks[clamp(T.min(offset + g * G + i, last), int(rt.toks.shape[0]) - 1)], tb - 1)]


def _spans(span: int) -> list:
    """The row counts of store_rows' copies: ATT * 2^i below span, then span."""
    return [ATT << i for i in range(span.bit_length()) if ATT << i < span] + [span]


def _covers(count, spans: list, i: int):
    """Whether spans[i] is the smallest of `spans` that covers count rows."""
    above = count > spans[i - 1] if i else count > 0
    return T.And(above, count <= spans[i]) if i + 1 < len(spans) else above


@T.macro
def store_rows(src, out, at, col, count, span: int):
    """Rows [at, at + count) of out's 64 columns from col, from src's first
    rows: one copy of the smallest span (_spans) that covers them. DMA
    extents are static, so the rows past count are written too: out has
    room for them, and a later expert's rows overwrite them."""
    spans = _spans(span)
    for i in list(range(len(spans))):
        if _covers(count, spans, i):
            first = T.min(T.max(at, 0), int(out.shape[0]) - spans[i])
            T.dma_copy(src[0 : spans[i], :], out[first : first + spans[i], col : col + B])


@T.macro
def expert_down(bf, W, S, index, first, count, col, step, has_next, next_col, slab: int, parts: int, K: int, at):
    """w2 of an expert for its rows [first, first + count) (packed by
    quantize_down), 64 output columns from col: the sums over the K-slices
    to rows at + first, ... of bf.expert_out. LFM2's down adds the same sums
    to the residual instead."""
    tile = bf.weights[K]
    acc, ycol = bf.acc, bf.down_col
    if step == 0:
        fetch_panel(bf, W, S, index, 0, col, tile, 0)
    for part in T.serial(parts):
        # Slots alternate across columns too, so the last slice of one column
        # prefetches the first panel of the next.
        slot = (step * parts + part) % 2
        if parts > 1 and part == 0 and step > 0:
            # With two or more slices the previous store can stay in flight. ycol is written
            # only in the last slice, after the next wait.
            wait(bf, 1, WEIGHT_WAIT)
        else:
            wait(bf, 0, WEIGHT_WAIT)
        if part + 1 < parts:
            fetch_panel(bf, W, S, index, part + 1, col, tile, 1 - slot)
        elif has_next:
            fetch_panel(bf, W, S, index, 0, next_col, tile, 1 - slot)
        # In line, as gate/up converts: as a function of its own the
        # conversion of an 896-column slice took 11 % more in hexagon-sim.
        prepare(bf, tile, slot, tile.w, bf.sw, bf.bias, bf.shift, K, outline=False)
        # Whole 64-row tiles: an expert's rows are rarely whole 128-row blocks.
        for chunk in T.serial(T.ceildiv(count, R)):
            row = chunk * R
            src_row = part * slab + row
            start(bf, 0)
            gemm_chunk(bf.aq, src_row, tile.w, bf.narrow, bf.bias, bf.shift, K)
            finish(bf, 0, GEMM)
            start(bf, 0)
            # In the single-slice epilogue four live rows can spill the
            # first product as qf32 on v79. Reloading it loses precision
            # before conversion to float32 and the second multiply.
            unroll = 2 if parts == 1 else 4
            for i in T.serial(R, annotations={"hexagon.unroll_count": unroll}):
                for j in T.Parallel(B):
                    v = T.Cast("float32", bf.narrow[i, j]) * bf.sa[src_row + i] * bf.sw[j]
                    total = T.if_then_else(part == 0, v, acc[row + i, j] + v) if parts > 1 else v
                    if part + 1 == parts:
                        ycol[row + i, j] = total
                    else:
                        acc[row + i, j] = total
            finish(bf, 0, EPILOGUE)
    # The caller drains the last store before its barrier.
    start(bf, 0)
    store_rows(ycol, bf.expert_out, at + first, col, count, slab)
    finish(bf, 0, EPILOGUE)


def _columns(first, D: int) -> slice:
    return slice(None) if first is None else slice(first, first + D)


@T.macro
def combine_rows(bf, rt, valid, D: int, nw: int, first=None):
    """Each valid row t of the residual plus its experts' rows, in top-k
    order: x[t] + (((y[pos[t, 0]] + y[pos[t, 1]]) + y[pos[t, 2]]) + ...),
    COMBINE rows a wave, the next wave's rows by DMA while a wave adds. A
    gang member adds its D columns of the residual, those from `first`."""
    G = COMBINE
    top_k = int(rt.pos.shape[1])
    x, out = bf.x, bf.expert_out
    tb = int(x.shape[0])
    xin = workspace_view(bf.work, (2, G, D), "float32")
    yin = workspace_view(bf.work, (2, G * top_k, D), "float32", 2 * G * D * 4)
    groups = T.ceildiv(valid, G)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        row = T.min(bf.worker * G, tb - G)
        T.dma_copy(x[row : row + G, _columns(first, D)], xin[0, :, :])
        for i in T.unroll(G):
            for k in T.unroll(top_k):
                T.dma_copy(out[clamp(rt.pos[T.min(row + i, valid - 1), k], int(out.shape[0]) - 1), :], yin[0, i * top_k + k, :])
    for wave in T.serial(waves):
        row = T.min((wave * nw + bf.worker) * G, tb - G)
        slot = wave % 2
        # This wave's rows, and the store of the last wave's from the other slot.
        wait(bf)
        if wave + 1 < waves:
            after = T.min(row + nw * G, tb - G)
            T.dma_copy(x[after : after + G, _columns(first, D)], xin[(wave + 1) % 2, :, :])
            for i in T.unroll(G):
                for k in T.unroll(top_k):
                    T.dma_copy(
                        out[clamp(rt.pos[T.min(after + i, valid - 1), k], int(out.shape[0]) - 1), :], yin[(wave + 1) % 2, i * top_k + k, :]
                    )
        start(bf, 0)
        for i, j in T.Parallel(G, D):
            xin[slot, i, j] = xin[slot, i, j] + in_order_sum([yin[slot, i * top_k + k, j] for k in range(top_k)])
        finish(bf, 0, EPILOGUE)
        T.dma_copy(xin[slot, :, :], x[row : row + G, _columns(first, D)])
    wait(bf)


def pool_state(control, first, E: int, slots: int, *, repeat=None, layers=0) -> SimpleNamespace:
    """A worker's state of a record pool, in a kernel body: the pool's control
    buffer, the record of the first expert of the kernel's first MoE layer,
    the ids of a request, and, for the experts of the request that have run,
    their count (order) and the last one's slot (got). A repeated scan
    asks to keep this layer and names the next of the stage's MoE layers."""
    return SimpleNamespace(
        control=control,
        repeat=repeat,
        layers=layers,
        first=first,
        slots=slots,
        ids=T.alloc_local((E,), "int32"),
        order=T.alloc_local((1,), "int32"),
        got=T.alloc_local((1,), "int32"),
    )


@T.macro
def prefetch_experts(pool, layer):
    """Name all experts of MoE layer `layer` as the next ones. The agent looks
    at them once each expert of the last request has a slot, so they take none
    from it, and their reads run when no requested one waits."""
    E = int(pool.ids.shape[0])
    for e in T.serial(E):
        pool.ids[e] = pool.first + layer * E + e
    T.evaluate(T.call_extern("int32", "tl_pool_prefetch_scan", pool.control.access_ptr("rw"), pool.ids.access_ptr("r"), E))


@T.macro
def request_experts(pool, rt, layer):
    """Ask for the experts of MoE layer `layer` that have rows in the table."""
    E = int(rt.groups.shape[1])
    n = T.alloc_local((1,), "int32")
    n[0] = 0
    for e in T.serial(E):
        if rt.offsets[e + 1] > rt.offsets[e]:
            pool.ids[T.min(n[0], E - 1)] = pool.first + layer * E + e
            n[0] = n[0] + 1
    if pool.repeat is None:
        T.evaluate(T.call_extern("int32", "tl_pool_request_scan", pool.control.access_ptr("rw"), pool.ids.access_ptr("r"), n[0]))
    else:
        group = T.Select(pool.repeat, E, 0)
        T.evaluate(T.call_extern("int32", "tl_pool_request_scan", pool.control.access_ptr("rw"), pool.ids.access_ptr("r"), n[0], group))
        if T.And(pool.repeat, layer + 1 < pool.layers):
            prefetch_experts(pool, layer + 1)


@T.macro
def wait_expert(bf, pool):
    """Wait for the next expert of the request, whose slot is expert_slot."""
    start(bf, 1)
    pool.got[0] = T.call_extern("int32", "tl_pool_wait", pool.control.access_ptr("rw"), pool.order[0])
    finish(bf, 1, WEIGHT_WAIT)


def expert_slot(pool):
    """The slot of the expert that wait_expert waited for, within bounds that
    DMA lowering can prove. Only an expression after the wait reads it."""
    return clamp(pool.got[0], pool.slots - 1)


@T.macro
def release_expert(bf, pool):
    """End the use of the expert that wait_expert returned, by all workers."""
    if bf.worker == 0:
        T.evaluate(T.call_extern("int32", "tl_pool_release", pool.control.access_ptr("rw"), pool.order[0]))
    pool.order[0] = pool.order[0] + 1


@T.macro
def settle(bf):
    """In a gang, end a phase's transfers under its ready(). The queue's
    plan does not relate that condition to a later wait, and would carry
    the copies through the layer loop."""
    if bf.tp:
        wait(bf)


def expert_loop(c, plan, Lm, workers, members, boundary, meet, *, profile=False, prefetch=False):
    """Build the shared expert loop. A gang exchanges hidden rows between
    two passes. A single process can finish each expert and release its slot
    immediately. The caller supplies its phase and barrier accounting."""
    D, E, top_k = c.dim, c.moe.experts, c.moe.top_k
    LD, LFe = D // members, c.moe.ff // members
    tb, parts_e, fq_e = plan.tb, plan.parts_e, plan.fq_e
    tp = members > 1
    phase = {name: i for i, name in enumerate(MOE_PHASES)}
    rows_word = len(MOE_PHASES) * (1 + len(MOE_COUNTERS))
    cycles_word = rows_word + E

    # `at` is the expert's first row in expert_out. In a gang (bf.tp) also in
    # bf.hid, which then holds every expert's hidden rows.
    # With a `pool`, `index` does not count: the wait gives the expert's slot.
    @T.macro
    def gate_expert(bf, rt, W, S, index, at, valid, times, batch, layer, pool=None):
        """An expert's `valid` rows from codes, then its hidden rows."""
        if ready(bf, valid > 0):
            gather(bf, rt, at, valid, D, workers)
            settle(bf)
        boundary(bf, times, batch, layer, phase["gather"])
        if pool is not None and valid > 0:
            wait_expert(bf, pool)
        if ready(bf, valid > 0):
            for wave in T.serial(T.ceildiv(LFe // B, workers)):
                col = (wave * workers + bf.worker) * B
                if col < LFe:
                    # 64-row blocks: an expert has 32 rows at
                    # the median, and padding them to 128
                    # computed 2.27 rows for each at 512.
                    gate_up(
                        bf, W, S, index if pool is None else expert_slot(pool), col, wave,
                        valid, D, LFe, workers, None, R, at if tp else None, bf.f_col,
                    )  # fmt: skip
            settle(bf)
        boundary(bf, times, batch, layer, phase["gate/up"])

    @T.macro
    def down_expert(bf, rt, W, S, index, at, valid, batch_valid, times, batch, layer):
        """An expert's `valid` weighted output rows from its hidden rows, in a
        batch of `batch_valid` rows."""
        for stripe in T.serial(T.ceildiv(batch_valid, plan.slab_e)):
            row0 = T.min(stripe * plan.slab_e, tb - plan.slab_e)
            rows = T.min(valid - row0, plan.slab_e)
            if ready(bf, rows > 0):
                quantize_down(
                    bf, row0, rows, plan.slab_e, parts_e, fq_e, workers,
                    lambda i, at=at, row0=row0: rt.tw[clamp(at + row0 + i, tb * top_k - 1)], R, at if tp else None,
                )  # fmt: skip
                settle(bf)
            boundary(bf, times, batch, layer, phase["hidden quantize"])
            if ready(bf, rows > 0):
                for wave in T.serial(T.ceildiv(LD // B, workers)):
                    col = (wave * workers + bf.worker) * B
                    if col < LD:
                        expert_down(
                            bf, W, S, index, row0, rows, col, wave, col + workers * B < LD, col + workers * B,
                            plan.slab_e, parts_e, fq_e, at,
                        )  # fmt: skip
                settle(bf)
            boundary(bf, times, batch, layer, phase["down"])

    @T.macro
    def run_experts(bf, be, rt, e13_w, e13_s, e2_w, e2_s, experts, mi, valid, w, times, batch, layer, page, batch_rows, n):
        if ready(bf):
            route_table(rt, valid, w, workers)
        meet(bf, times, batch, layer, phase["routing table"])
        if experts is not None:
            experts.order[0] = 0
            if w == 0:
                request_experts(experts, rt, mi)
                # The next batch starts with the first layer again.
                if prefetch and T.Or(mi + 1 < Lm, (batch + 1) * batch_rows < n):
                    prefetch_experts(experts, T.Select(mi + 1 < Lm, mi + 1, 0))
        # Every worker meets at every barrier, whatever an
        # expert's count: the grid's control flow must not
        # depend on data. An expert without rows does nothing.
        for e in T.serial(E):
            # An expert takes a row at most once: at most tb rows.
            count = T.min(rt.offsets[e + 1] - rt.offsets[e], tb)
            at = rt.offsets[e]
            index = clamp(mi * E + e, Lm * E - 1)
            if profile:
                bf.start[EXPERT] = bf.start[MARK]
            gate_expert(be if tp else bf, rt, e13_w, e13_s, index, at, count, times, batch, layer, experts)
            if not tp:
                place = index if experts is None else expert_slot(experts)
                down_expert(be, rt, e2_w, e2_s, place, at, count, valid, times, batch, layer)
            if experts is not None and count > 0:
                release_expert(bf, experts)
            if profile:
                times[batch, layer, w, rows_word + e] = T.Cast("int64", count)
                times[batch, layer, w, cycles_word + e] = bf.start[MARK] - bf.start[EXPERT]
        if tp:
            # An expert's stores cover whole 64-row blocks and so
            # write into the next experts' rows. Those experts
            # store later, after a grid barrier, and the peer
            # writes other columns: here every row is complete.
            meet(bf, times, batch, layer, phase["gate/up"], page)
            for e in T.serial(E):
                count = T.min(rt.offsets[e + 1] - rt.offsets[e], tb)
                at = rt.offsets[e]
                index = clamp(mi * E + e, Lm * E - 1)
                if profile:
                    bf.start[EXPERT] = bf.start[MARK]
                down_expert(be, rt, e2_w, e2_s, index, at, count, valid, times, batch, layer)
                if profile:
                    times[batch, layer, w, cycles_word + e] += bf.start[MARK] - bf.start[EXPERT]
        if ready(bf):
            combine_rows(bf, rt, valid, LD, workers, bf.d_col if tp else None)
            settle(bf)
        boundary(bf, times, batch, layer, phase["combine"], page)

    return run_experts
