"""Shared W8A8 workspace, panel preparation, GEMM and activation quantization."""

import math
from types import SimpleNamespace

from tilelang.hexagon import language as T
from tilelang.hexagon.target import hexagon_arch

from ...weights.q4_layout import BLOCK, GROUP, scale_block
from .profile_prefill import (
    HIDDEN_PEAK,
    HIDDEN_SUBMIT,
    PREPARE,
    WEIGHT_SUBMIT,
    finish,
    start,
    wait,
    EPILOGUE,
    FALLBACK_CHUNKS,
    FAST_CHUNKS,
    GATE_MAP,
    GATE_WAIT,
    GEMM,
    QUANTIZE,
    WEIGHT_WAIT,
)

B = R = 64
PANELS_PER_BLOCK = BLOCK // B
ATT = 128
# Compute nests that spill in the worker's lambda print as functions of their
# own (hexagon.outline): each then gets its own register allocation.
OUTLINE = "hexagon.outline"


def workspace_view(storage, shape, dtype, offset=0):
    """A typed view into a worker's phase-local VTCM allocation."""
    bits = {"int4": 4, "int8": 8, "int16": 16, "uint8": 8, "float16": 16, "float32": 32}[dtype]
    size = (bits * math.prod(shape) + 7) // 8
    assert offset % 128 == 0 and offset + size <= int(storage.shape[0])
    addr = T.handle_add_byte_offset(T.address_of(storage[0]), offset)
    return T.make_tensor_from_addr(addr, shape, dtype, storage_scope="shared.dyn")


@T.macro
def quant_multipliers(den, result, extra: int):
    """FP32 quotient refinement on a normalized positive row maximum."""
    lanes = int(result.shape[0])
    m = T.alloc_shared((lanes,), "float32")
    mbits = T.view(m, dtype="uint32")
    dbits = T.view(den, dtype="uint32")
    qbits = T.view(result, dtype="uint32")
    for i in T.Parallel(lanes):
        mbits[i] = (dbits[i] & T.uint32(0x7FFFFF)) | T.uint32(0x3F800000)
    for i in T.Parallel(lanes):
        # Split each operand into exactly representable FP32 digits. The
        # products in the quotient residual use at most 24 significant bits.
        d = T.Cast("float32", T.Cast("int32", m[i] * T.float32(2048))) * T.float32(1 / 2048)
        # Bias fast division upward by less than a digit. Its product with d
        # is exact, so the comparison recovers floor(2032/d) on either target.
        digit = T.Cast("float32", T.Cast("int32", T.float32(2032) / d + T.float32(0.125)))
        h = (digit - T.Select(digit * d > T.float32(2032), T.float32(1), T.float32(0))) * T.float32(1 / 16)
        rem = (T.float32(127) - h * d) - h * (m[i] - d)
        inv = h * T.float32(1 / 127)
        result[i] = h + rem * (inv * (T.float32(2) - m[i] * inv))
    for i in T.Parallel(lanes):
        # Restore the denominator's exponent and the power-of-two numerator
        # scale. Every subnormal denominator overflows for these numerators.
        exponent = T.uint32(127 + extra) - (dbits[i] >> 23)
        qbits[i] = T.min(qbits[i] + (exponent << 23), T.uint32(0x7F800000))


def weight_tile(work, offset, K):
    # Both raw slots and the paired int8 panel stay live while preparing weights.
    panel = B * K
    return SimpleNamespace(
        w=workspace_view(work, (B, K), "int8", offset),
        raw=workspace_view(work, (2, B, K), "int4", offset + panel),
        groups=workspace_view(work, (2, *scale_block(K, B)), "float16", offset + 2 * panel),
        factor=workspace_view(work, scale_block(K, B), "int16", offset + 2 * panel + 4 * K),
    )


@T.macro
def fetch_panel(bf, W, S, layer, part, col, tile, slot):
    start(bf, 0)
    block = T.min(T.max(col // B, 0), int(W.shape[2]) // B - 1)
    T.dma_copy(W[layer, part, block * B : (block + 1) * B, :], tile.raw[slot, :, :])
    T.dma_copy(
        S[layer, part, block // PANELS_PER_BLOCK, :, block % PANELS_PER_BLOCK * B : (block % PANELS_PER_BLOCK + 1) * B],
        tile.groups[slot, :, :],
    )
    finish(bf, 0, WEIGHT_SUBMIT)


@T.macro
def prepare(bf, tile, slot, weight, scale, bias, shift, K: int, outline: bool = True):
    """Convert the resident panel while DMA fills the other raw slot."""
    start(bf, 0)
    bits = T.view(tile.groups, dtype="uint16")
    magnitude = T.view(tile.factor, dtype="uint16")
    maxima = T.alloc_shared((B,), "uint16")
    half_max = T.view(maxima, dtype="float16")
    reciprocal = T.alloc_shared((B,), "float32")
    factor = tile.factor
    for g, j in T.Parallel(K // GROUP, B):
        magnitude[g, j] = bits[slot, g, j] & T.uint16(0x7FFF)
    T.reduce_max(magnitude, maxima, dim=0)
    den = T.alloc_shared((B,), "float32")
    for j in T.Parallel(B):
        maximum = T.Cast("float32", half_max[j])
        scale[j] = maximum
        den[j] = T.max(maximum, T.float32(1e-30))
    quant_multipliers(den, reciprocal, 5)
    for g, j in T.Parallel(K // GROUP, B):
        v = T.Cast("float32", tile.groups[slot, g, j]) * reciprocal[j]
        factor[g, j] = T.Cast("int16", v + T.Select(v < 0, T.float32(-0.5), T.float32(0.5)))
    for j, k in T.Parallel(B, K, annotations={OUTLINE: 1} if outline else None):
        weight[j, k] = T.Cast("int8", (T.Cast("int16", tile.raw[slot, j, k]) * factor[k // GROUP, j] + T.int16(128)) >> 8)
    sums = T.alloc_shared((B,), "int32")
    l1 = T.alloc_shared((B,), "int32")
    T.reduce_sum(weight, sums, dim=1)
    T.reduce_abssum(weight, l1, dim=1)
    T.copy(l1, den)
    exponent = T.view(den, dtype="int32")
    for j in T.Parallel(B):
        # L1 is exactly representable in FP32 (K <= 2048). Its biased
        # exponent minus 134 is bit_length(128 * L1) - 15.
        p = T.max((exponent[j] >> 23) - 134, 0)
        shift[j] = p
        bias[j] = ((1 << p) >> 1) - 128 * sums[j]
        scale[j] = (scale[j] * T.Cast("float32", 1 << p)) * T.float32(8 / 127)

    finish(bf, 0, PREPARE)


@T.macro
def gemm_chunk(aq, row, weight, narrow, bias, shift, K: int):
    acc = T.alloc_shared((R, B), "int32")
    T.gemm(aq[row : row + R, :K], weight, acc, transpose_B=True, clear_accum=True)
    for i, j in T.Parallel(R, B):
        narrow[i, j] = T.Cast("int16", (acc[i, j] + bias[j]) >> shift[j])


def activation_code(value, dtype, integer):
    rounded = T.Cast(integer, value + T.Select(value < 0, T.Cast(dtype, -0.5), T.Cast(dtype, 0.5)))
    return T.Cast("uint8", T.min(T.max(rounded, T.Cast(integer, -127)), T.Cast(integer, 127)) + T.Cast(integer, 128))


@T.macro
def quantize_hidden(ring, slot, rec, qrows, off=0, scale_stride=1, scale_col=0):
    # The row loop reads its multipliers as scalars. Read them from local
    # copies: a scalar load of VTCM waits for the vector stores that wrote it.
    # The half multipliers convert in one register: a scalar conversion is a
    # library call, which also spills the vectors of the row loop.
    n = int(rec.shape[0])
    assert 64 % n == 0 or n % 64 == 0
    lanes = -(-n // 64) * 64
    mult = T.alloc_local((n,), "float32")
    hmult = T.alloc_local((lanes,), "float16")
    for i in T.vectorized(n):
        mult[i] = rec[i]
    for i in T.vectorized(lanes):
        # Finite for every row. Only the rows of multipliers <= 65504 read it.
        hmult[i] = T.Cast("float16", T.min(rec[i % n], T.float32(65504)))
    for i in T.serial(int(qrows.shape[0]), annotations={OUTLINE: 1}):
        # The peak is taken from the same half row. Its largest
        # scaled magnitude is at most 127 plus half rounding error.
        if mult[i * scale_stride + scale_col] <= T.float32(65504):
            for k in T.Parallel(int(qrows.shape[1])):
                v = ring[slot, i, off + k] * hmult[i * scale_stride + scale_col]
                qrows[i, k] = activation_code(v, "float16", "int16")
        else:
            for k in T.Parallel(int(qrows.shape[1])):
                v = T.Cast("float32", ring[slot, i, off + k]) * mult[i * scale_stride + scale_col]
                qrows[i, k] = activation_code(v, "float32", "int32")


@T.macro
def hidden_peaks(bf, ring, slot, stats, rows: int, parts: int, K: int):
    # Each row/slice is contiguous in the DMA input. Take its maximum before
    # coding. A constant byte offset keeps each side of the ring contiguous.
    start(bf, 2)
    for side in list(range(2)):
        if slot == side:
            addr = T.handle_add_byte_offset(T.address_of(ring[0, 0, 0]), side * rows * parts * K * 2)
            slices = T.make_tensor_from_addr(addr, (rows * parts, K), "float16", storage_scope="shared.dyn")
            T.reduce_absmax(slices, stats, dim=1)
    finish(bf, 2, HIDDEN_PEAK)


@T.macro
def store_hidden(bf, values, row, col, count: int):
    start(bf, 2)
    T.dma_copy(values, bf.hid[row : row + count, col : col + B])
    finish(bf, 2, HIDDEN_SUBMIT)


DOWN_ROWS = 4
GATE_ROWS = ATT


def hidden_row(bf, row, rows: int, at=None):
    """Row `row` of bf.hid, or of the rows from `at` on. `at` is data, so
    DMA lowering needs the clamp to bound a copy of `rows` rows."""
    return row if at is None else T.max(0, T.min(at + row, int(bf.hid.shape[0]) - rows))


def gate_unroll(target):
    # The expert gate loads scales in the loop. Four rows spill unrounded
    # products on v79. On v73 the same schedule is lossless and faster.
    return 4 if hexagon_arch(target) == "v73" else 1


@T.macro
def swiglu(gate, up, sa, row, sg, su, result, out_row, fp32_unroll: int = 4):
    dtype = sa.dtype
    # Four live FP16 rows can spill an unrounded QFloat product on v79.
    unroll = 2 if dtype == "float16" else fp32_unroll
    for i in T.serial(R, annotations={"hexagon.unroll_count": unroll, OUTLINE: 1}):
        for j in T.Parallel(B):
            g = T.Cast("float16", T.Cast(dtype, gate[i, j]) * sa[row + i] * sg[j])
            u = T.Cast("float16", T.Cast(dtype, up[i, j]) * sa[row + i] * su[j])
            result[out_row + i, j] = (g * T.sigmoid(g)) * u


def half_scale_ok(x):
    # A normal scale <= 1 cannot enlarge the rounded int16 dot. Keep small
    # scales in FP32 so an early half conversion cannot erase a projection.
    return (x >= T.float32(2**-14)) & (x <= T.float32(1))


@T.macro
def gate_scales(sg, su, hg, hu, panel_ok):
    flags = T.alloc_shared((B,), "int32")
    for j in T.Parallel(B):
        flags[j] = T.Select(half_scale_ok(sg[j]) & half_scale_ok(su[j]), 1, -1)
    T.reduce_min(flags, panel_ok, dim=0)
    if panel_ok[0] > 0:
        T.copy(sg, hg)
        T.copy(su, hu)


@T.macro
def gate_epilogue(gate, up, sa, row, sg, su, hg, hu, panel_ok, result, out_row, valid, cycles=None, fp32_unroll: int = 4):
    flags = T.alloc_shared((R,), "int32")
    row_ok = T.alloc_local((1,), "int32")
    ha = T.alloc_shared((R,), "float16")
    for i in T.Parallel(R):
        flags[i] = T.Select(half_scale_ok(sa[row + i]), 1, -1)
    T.reduce_min(flags, row_ok, dim=0)
    # Full tiles make the host decision independent of padded token values.
    if panel_ok[0] > 0 and row_ok[0] > 0 and row + R <= valid:
        if cycles is not None:
            cycles[FAST_CHUNKS] += T.int64(1)
        T.copy(sa[row : row + R], ha)
        swiglu(gate, up, ha, 0, hg, hu, result, out_row)
    else:
        if cycles is not None:
            cycles[FALLBACK_CHUNKS] += T.int64(1)
        swiglu(gate, up, sa, row, sg, su, result, out_row, fp32_unroll)


@T.macro
def write_gate_chunk(bf, gate, up, sa, row, sg, su, hg, hu, panel_ok, chunk, col, valid, span: int = GATE_ROWS, at=None):
    start(bf, 0)
    # Two slots of `span` rows. Both are free after the panel waits. Drain the
    # old slot only when it will be overwritten, keeping the newer write in flight.
    start(bf, 2)
    if chunk % (span // R) == 0 and chunk >= 2 * (span // R):
        wait(bf, 1)
    else:
        # Four prefetched weight/scale groups and one older output may remain.
        wait(bf, 5)
    finish(bf, 2, GATE_WAIT)
    out_row = row % (2 * span)
    start(bf, 2)
    # Dense panels receive a vector of scales and can still use four rows.
    fp32_unroll = bf.expert_gate_unroll if span == R else 4
    cycles = bf.cycles if bf.profile else None
    gate_epilogue(gate, up, sa, row, sg, su, hg, hu, panel_ok, bf.out_ring, out_row, valid, cycles, fp32_unroll)
    finish(bf, 2, GATE_MAP)
    if (chunk + 1) % (span // R) == 0:
        block = chunk // (span // R)
        first = block * span
        begin = block % 2 * span
        store_hidden(bf, bf.out_ring[begin : begin + span, :], hidden_row(bf, first, span, at), col, span)
    finish(bf, 0, EPILOGUE)


@T.macro
def fetch_first_panel(bf, layer, W, S, col, tile):
    # Workers past the last output column have no panel to fetch.
    if col < int(W.shape[2]):
        fetch_panel(bf, W, S, layer, 0, col, tile, 0)


@T.macro
def gate_up(bf, W, S, layer, col, wave, valid, D: int, F: int, nw: int, then=None, span: int = GATE_ROWS, at=None, out_col=0):
    """`then` is the next phase's first panel (W, S, column, tile), fetched
    into the free raw slot once this worker's last panels are converted.
    The rows run in blocks of `span`, a multiple of 64: the hidden rows of
    each block go out together, and a block's rows past `valid` are computed
    too. They go to bf.hid's rows from `at` (hidden_row) and its columns from
    out_col + col: a gang member's F columns are some of the shared rows'."""
    tile = bf.weights[D]
    su = T.alloc_shared((B,), "float32")
    bias = T.alloc_shared((B,), "int32")
    shift = T.alloc_shared((B,), "int32")
    up = T.alloc_shared((R, B), "int16")
    if wave == 0:
        fetch_panel(bf, W, S, layer, 0, col, tile, 0)
        fetch_panel(bf, W, S, layer, 0, col + F, tile, 1)
    wait(bf, 2, WEIGHT_WAIT)
    prepare(bf, tile, 0, tile.w, bf.sw, bf.bias, bf.shift, D, outline=False)
    wait(bf, 0, WEIGHT_WAIT)
    after = col + nw * B
    if after < F:
        fetch_panel(bf, W, S, layer, 0, after, tile, 0)
    prepare(bf, tile, 1, bf.up_weight, su, bias, shift, D, outline=False)
    if after < F:
        fetch_panel(bf, W, S, layer, 0, after + F, tile, 1)
    elif then is not None:
        fetch_first_panel(bf, layer, *then)
    panel_ok = T.alloc_shared((1,), "int32")
    hg = T.alloc_shared((B,), "float16")
    hu = T.alloc_shared((B,), "float16")
    start(bf, 0)
    gate_scales(bf.sw, su, hg, hu, panel_ok)
    finish(bf, 0, EPILOGUE)
    for chunk in T.serial(T.ceildiv(valid, span) * (span // R)):
        row = chunk * R
        start(bf, 0)
        gemm_chunk(bf.aq, row, tile.w, bf.narrow, bf.bias, bf.shift, D)
        gemm_chunk(bf.aq, row, bf.up_weight, up, bias, shift, D)
        finish(bf, 0, GEMM)
        write_gate_chunk(bf, bf.narrow, up, bf.sa, row, bf.sw, su, hg, hu, panel_ok, chunk, out_col + col, valid, span, at)


@T.macro
def quantize_down(bf, base, valid, slab: int, parts: int, K: int, nw: int, weight=None, span: int = ATT, at=None):
    """The hidden rows [base, base + valid) for down, each K-slice with its
    own scale, in blocks of `span` rows, the rows past valid of the last too.
    weight(r), if given, multiplies the scale of row base + r: a MoE expert's
    routing weight. The rows are bf.hid's from `at` on (hidden_row)."""
    start(bf, 0)
    rows = DOWN_ROWS
    width = parts * K
    ring = bf.down_ring
    codes = bf.down_codes
    stats = T.alloc_shared((rows * parts,), "float32")
    lanes = T.ceildiv(rows * parts, 32) * 32
    den = T.alloc_shared((lanes,), "float32")
    rec = T.alloc_shared((lanes,), "float32")
    groups = T.ceildiv(valid, span) * (span // rows)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        first = hidden_row(bf, base + bf.worker * rows, rows, at)
        T.dma_copy(bf.hid[first : first + rows, :width], ring[0, :, :])
    for wave in T.serial(waves):
        local = (wave * nw + bf.worker) * rows
        row = base + local
        slot = wave % 2
        if wave + 1 < waves:
            after = hidden_row(bf, row + nw * rows, rows, at)
            T.dma_copy(bf.hid[after : after + rows, :width], ring[(wave + 1) % 2, :, :])
            wait(bf, 1)
        else:
            wait(bf)
        hidden_peaks(bf, ring, slot, stats, rows, parts, K)
        for i in T.Parallel(lanes):
            peak = stats[i % (rows * parts)]
            den[i] = T.Select(peak > 0, peak, T.float32(1))
        # The scale stores read the peaks as scalars, from a local copy.
        peaks = T.alloc_local((lanes,), "float32")
        for i in T.vectorized(lanes):
            peaks[i] = stats[i % (rows * parts)]
        quant_multipliers(den, rec, 0)
        for part in T.serial(parts):
            off = part * K
            dst = part * slab + local
            for i in T.serial(rows):
                if weight is None:
                    bf.sa[dst + i] = peaks[i * parts + part] * T.float32(1 / 127)
                else:
                    bf.sa[dst + i] = peaks[i * parts + part] * T.float32(1 / 127) * weight(local + i)
            quantize_hidden(ring, slot, rec, codes, off, parts, part)
            T.copy(codes, bf.aq[dst : dst + rows, :K])
    finish(bf, 0, QUANTIZE)
