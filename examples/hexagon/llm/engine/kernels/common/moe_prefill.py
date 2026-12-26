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

from .profile_prefill import EPILOGUE, GEMM, WEIGHT_WAIT, finish, start, wait
from .w8a8 import ATT, B, R, fetch_panel, gemm_chunk, prepare, workspace_view

ROUTE_ROWS = 8  # consecutive rows that a worker routes: a group of routing_state's counts
GATHER = 8  # expert rows a gather wave: one DMA each
COMBINE = 2  # rows a combine wave: each with its top-k expert rows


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
        if part == 0 and step > 0:
            # The previous column's store stays in flight: ycol is written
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
            for i in T.serial(R, annotations={"hexagon.unroll_count": 4}):
                for j in T.Parallel(B):
                    v = T.Cast("float32", bf.narrow[i, j]) * bf.sa[src_row + i] * bf.sw[j]
                    total = T.if_then_else(part == 0, v, acc[row + i, j] + v)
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


def pool_state(control, first, E: int, slots: int) -> SimpleNamespace:
    """A worker's state of a record pool, in a kernel body: the pool's control
    buffer, the record of the first expert of the kernel's first MoE layer,
    the ids of a request, and, for the experts of the request that have run,
    their count (order) and the last one's slot (got)."""
    return SimpleNamespace(
        control=control,
        first=first,
        slots=slots,
        ids=T.alloc_local((E,), "int32"),
        order=T.alloc_local((1,), "int32"),
        got=T.alloc_local((1,), "int32"),
    )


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
    T.evaluate(T.call_extern("int32", "tl_pool_request_scan", pool.control.access_ptr("rw"), pool.ids.access_ptr("r"), n[0]))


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
