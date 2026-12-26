"""Resident INT8 bottlenecks with four-pixel HMX tiles across layers."""

from pathlib import Path

import numpy as np

from .image_hmx import HMX, direct_data
from .image import image_graph, LEVELS
from .image_conv import pack_weights, quant_range

DEPTH = (3, 4, 6, 3)


def geometry(level, direct=False):
    if level not in range(2, 6):
        raise ValueError("Expected C2 to C5")
    h, w = LEVELS[level - 2]
    n = 64 << (level - 2)
    inputs = n if level == 2 else 2 * n
    projection = (inputs + 16) * 5 * n
    block = n * (17 * n + 16 * 6)
    return h, w, n, inputs, projection, block + (16 * n + 2048 if direct else 0)


def native(features):
    """[camera, height, width, channels] to native HMX byte tiles."""
    b, h, w, c = features.shape
    if w % 4:
        features = np.pad(features, ((0, 0), (0, 0), (0, -w % 4), (0, 0)))
        w = features.shape[2]
    return np.ascontiguousarray(features.reshape(b, h * w // 64, 16, 4, c // 32, 32).transpose(0, 1, 4, 2, 5, 3))


def unpack(tiles, height, width, channels):
    pitch = (width + 3) // 4 * 4
    t = tiles.reshape(-1, height * pitch // 64, channels // 32, 16, 32, 4)
    return t.transpose(0, 1, 3, 5, 2, 4).reshape(-1, height, pitch, channels)[:, :, :width]


def fixed_point(codes, scale, bias, skip):
    """Per-channel multiply and shift with a worst-case signed int32 bound."""
    bound = np.abs(codes.astype(np.int32)).sum(1) * 255
    shifts = np.full(len(scale), 29, dtype=np.int64)
    while np.all(shifts >= 1):
        unit = 1 << shifts
        mult = np.rint(scale * unit).astype(np.int64)
        add = np.rint(bias * unit).astype(np.int64) + unit // 2
        other = np.rint(skip * unit).astype(np.int64)
        worst = bound * mult + abs(add) + 255 * other
        bad = (mult > 65535) | (worst > np.iinfo(np.int32).max)
        if not bad.any():
            if ((mult == 0) & (scale * bound > 0.5)).any():
                raise ValueError("Unrepresentable output scale")
            return np.stack([mult, add, other, shifts]).astype("<i4")
        shifts[bad] -= 1
    raise ValueError("No safe requantization shift")


def layer_data(l, weights, quant, direct=False):
    sx, zx = quant[l.source]
    with np.load(Path(weights) / f"{l.name}.npz") as f:
        w, b = f["weight"], f["bias"]
    if direct and (not l.add or 0 < round(8192 * quant[l.add][0] / quant[l.name][0]) < 32768):
        return direct_data(w, b, quant[l.source], quant[l.name], quant.get(l.add))
    panels, affine = pack_weights(w, b, (sx, zx), None if l.name.startswith("p") else quant.get(l.name))
    if l.name.startswith("p"):
        return panels.tobytes() + affine.tobytes()
    sy, zy = quant[l.name]
    if zx or (l.relu and zy):
        raise ValueError("Expected unsigned post-ReLU inputs")
    ss, zs = quant[l.add] if l.add else (0, 0)
    skip = ss / sy
    sw = abs(w).max((1, 2, 3)) / 127
    sw[sw == 0] = 1
    codes = np.rint(w.reshape(l.outputs, -1) / sw[:, None])
    params = fixed_point(codes, affine[0], affine[1] - skip * zs, skip)
    return panels.tobytes() + params.tobytes() + (bytes(l.outputs * 4 + 2048) if direct else b"")


def parameters(weights, ranges, level=4, direct=False):
    """Filter panels followed by their per-channel fixed point coefficients."""
    _, _, n, _, projection, block = geometry(level, direct)
    quant = {key: quant_range(*bounds) for key, bounds in ranges.items()}
    data = [layer_data(l, weights, quant, direct) for l in image_graph() if l.name.startswith(f"c{level}")]
    # Block zero uses a separate projection with fewer input columns.
    blocks = bytes(n * (4 * n + 16)) + b"".join(data[2:])
    return np.frombuffer(b"".join(data[:2]), np.uint8).reshape(projection), np.frombuffer(blocks, np.uint8).reshape(DEPTH[level - 2], block)


def residual(level, direct=False, *, cameras=1):
    if cameras != 1 and (not direct or level != 5 or cameras != 3):
        raise ValueError("Only direct C5 can share filters across three views")

    from tilelang.hexagon import language as T
    from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
    from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

    source = Path(__file__).with_suffix(".h").read_text() + (HMX if direct else "")
    h, w, n, c, projection, block_size = geometry(level, direct)
    depth = DEPTH[level - 2]
    workers = 2 if level == 5 else 4
    down = int(level > 2)
    src_tiles = h * w * (4 if down else 1) // 64
    tiles = h * ((w + 3) // 4 * 4) // 64
    # The input dies with the projection. Overlay that space with the
    # block filters, with a second filter bank for the smaller stages.
    src_per_view, tiles_per_view = src_tiles, tiles
    src_tiles *= cameras
    tiles *= cameras
    prefetch = direct and level < 5
    # Deep activations must start on a 2048-byte tile boundary.
    inputs = (projection + 2047) // 2048 * 2048
    page = max(inputs + src_tiles * 64 * c, block_size)
    storage = (page + (block_size if prefetch else 0) + 2047) // 2048 * 2048
    out = n * 4
    parts = 2 if cameras > 1 else 1
    chunk = out // parts
    k = n * 9
    w0 = out * (c + 16)
    wb = n * (out + 16)
    wc = wb + n * (k + 16)

    @T.macro
    def product(inp, offset, weights, woff, n, k, acc):
        x = T.make_tensor_from_addr(T.address_of(inp[offset]), (64, k), "uint8", storage_scope="shared.dyn")
        w = T.make_tensor_from_addr(T.address_of(weights[woff]), (n, k), "int8", storage_scope="shared.dyn")
        T.annotate_layout({x: make_hmx_activation_layout(x), w: make_hvx_panel_layout(w, paired=True)})
        T.gemm(x, w, acc, transpose_B=True, clear_accum=True)

    @T.macro
    def put(dest, idx, acc, weights, offset, n, add, full):
        T.evaluate(
            T.call_extern(
                "void", "sd_epilogue", T.address_of(dest[idx * 64 * n]), acc.access_ptr("r"), T.address_of(weights[offset]), n, add, full
            )
        )

    @T.macro
    def project(dst, idx, x, xoff, weights, offset, width, inner, add, scratch):
        # Expanded layers have space for a full precision fallback if the
        # host cannot encode a signed shortcut ratio in a halfword.
        if direct:
            if add:
                if weights[offset + width * (inner + 20)] == 0 and weights[offset + width * (inner + 20) + 1] == 0:
                    # For grouped C5, split the INT32 fallback in two.
                    # Filters are contiguous, coefficients retain the full pitch.
                    for part in T.serial(parts):
                        product(x, xoff, weights, offset + part * chunk * inner, chunk, inner, scratch)
                        put(dst, idx * parts + part, scratch, weights, offset + width * inner + part * chunk * 4, chunk, add, width)
                else:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_hmx_output",
                            T.address_of(dst[idx * 64 * width]),
                            T.address_of(x[xoff]),
                            T.address_of(weights[offset]),
                            width,
                            inner,
                            add,
                            scratch.access_ptr("w"),
                        )
                    )
            else:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_hmx_output",
                        T.address_of(dst[idx * 64 * width]),
                        T.address_of(x[xoff]),
                        T.address_of(weights[offset]),
                        width,
                        inner,
                        add,
                        scratch.access_ptr("w"),
                    )
                )
        else:
            product(x, xoff, weights, offset, width, inner, scratch)
            put(dst, idx, scratch, weights, offset + width * inner, width, add, width)

    @T.prim_func
    def stage(
        X: T.Tensor((src_tiles * 64 * c,), "uint8"),
        Proj: T.Tensor((projection,), "uint8"),
        Blocks: T.Tensor((depth, block_size), "uint8"),
        Y: T.Tensor((tiles * 64 * out,), "uint8"),
        steps: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(source)
            T.annotate_dma_only(X, Proj, Blocks, Y)
            a = T.alloc_global((src_tiles * 64 * n,), "uint8", scope="global.vtcm")
            y = T.alloc_global((tiles * 64 * out,), "uint8", scope="global.vtcm")
            weights = T.alloc_global((storage,), "uint8", scope="global.vtcm")
            window = T.alloc_shared((64 * k,), "uint8", align=2048)
            b = T.alloc_shared((64 * n,), "uint8", align=2048)
            acc = T.alloc_shared((64, 32 if direct else n), "int32")
            wide = T.alloc_shared((64, chunk), "int32", align=2048)
            if worker == 0:
                T.dma_copy(X, weights[inputs : inputs + src_tiles * 64 * c])
                T.dma_wait(0)
            if worker == 1:
                T.dma_copy(Proj, weights[:projection])
                T.dma_wait(0)
            T.sync_grid()
            if prefetch:  # noqa: SIM102 - specialize the DMA schedule before testing worker IDs
                if worker == 0:
                    T.dma_copy(Blocks[0, wb:], weights[page + wb : page + block_size])
            for i in T.serial(T.ceildiv(src_tiles, workers)):
                t = i * workers + worker
                if t < src_tiles:
                    project(a, t, weights, inputs + t * 64 * c, weights, w0, n, c, 0, acc)
            for i in T.serial(T.ceildiv(tiles, workers)):
                t = i * workers + worker
                if t < tiles:
                    if down:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_down",
                                window.access_ptr("w"),
                                T.address_of(weights[inputs + (t // tiles_per_view) * src_per_view * 64 * c]),
                                t % tiles_per_view,
                                w,
                                c,
                            )
                        )
                        project(y, t, window, 0, weights, 0, out, c, 0, wide)
                    else:
                        project(y, t, weights, inputs + t * 64 * c, weights, 0, out, c, 0, wide)
            if prefetch:  # noqa: SIM102 - static specialization
                if worker == 0:
                    T.dma_wait(0)
            T.sync_grid()
            for block in T.serial(depth):
                if block == 0 or block < steps:
                    base = ((block + 1) % 2) * page if prefetch else 0
                    if prefetch:
                        if worker == 0 and block + 1 < steps and block + 1 < depth:
                            T.dma_copy(Blocks[block + 1, :], weights[block % 2 * page : block % 2 * page + block_size])
                    else:
                        if worker == 0:
                            # The first reduction is already in Proj.
                            if block == 0:
                                T.dma_copy(Blocks[block, wb:], weights[wb:block_size])
                            else:
                                T.dma_copy(Blocks[block, :], weights[:block_size])
                            T.dma_wait(0)
                        T.sync_grid()
                    if block > 0:
                        for i in T.serial(T.ceildiv(tiles, workers)):
                            t = i * workers + worker
                            if t < tiles:
                                project(a, t, y, t * 64 * out, weights, base, n, out, 0, acc)
                    T.sync_grid()
                    for i in T.serial(T.ceildiv(tiles, workers)):
                        t = i * workers + worker
                        if t < tiles:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_neighbors",
                                    window.access_ptr("w"),
                                    T.address_of(
                                        a[(t // tiles_per_view) * T.if_then_else(block == 0, src_per_view, tiles_per_view) * 64 * n]
                                    ),
                                    t % tiles_per_view,
                                    down * T.Cast("int32", block == 0),
                                    h,
                                    w,
                                    n,
                                    0,
                                )
                            )
                            project(b, 0, window, 0, weights, base + wb, n, k, 0, acc)
                            project(y, t, b, 0, weights, base + wc, out, n, 1, wide)
                    if prefetch:  # noqa: SIM102 - static specialization
                        if worker == 0:
                            T.dma_wait(0)
                    T.sync_grid()
            if worker == 0:
                T.dma_copy(y, Y)
                T.dma_wait(0)

    return stage
