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


def residual(level, direct=False):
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
    out = n * 4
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
    def put(dest, idx, acc, weights, offset, n, add):
        T.evaluate(
            T.call_extern(
                "void", "sd_epilogue", T.address_of(dest[idx * 64 * n]), acc.access_ptr("r"), T.address_of(weights[offset]), n, add
            )
        )

    @T.macro
    def project(dst, idx, x, xoff, weights, offset, width, inner, add, scratch):
        # Expanded layers have space for a full precision fallback if the
        # host cannot encode a signed shortcut ratio in a halfword.
        if direct:
            if add:
                if weights[offset + width * (inner + 20)] == 0 and weights[offset + width * (inner + 20) + 1] == 0:
                    product(x, xoff, weights, offset, width, inner, scratch)
                    put(dst, idx, scratch, weights, offset + width * inner, width, add)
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
            put(dst, idx, scratch, weights, offset + width * inner, width, add)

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
            x = T.alloc_global((src_tiles * 64 * c,), "uint8", scope="global.vtcm")
            a = T.alloc_global((src_tiles * 64 * n,), "uint8", scope="global.vtcm")
            y = T.alloc_global((tiles * 64 * out,), "uint8", scope="global.vtcm")
            weights = T.alloc_global((block_size,), "uint8", scope="global.vtcm")
            window = T.alloc_shared((64 * k,), "uint8", align=2048)
            b = T.alloc_shared((64 * n,), "uint8", align=2048)
            acc = T.alloc_shared((64, n), "int32")
            wide = T.alloc_shared((64, out), "int32", align=2048)
            if worker == 0:
                T.dma_copy(X, x)
                T.dma_wait(0)
            if worker == 1:
                T.dma_copy(Proj, weights[:projection])
                T.dma_wait(0)
            T.sync_grid()
            for i in T.serial(T.ceildiv(src_tiles, workers)):
                t = i * workers + worker
                if t < src_tiles:
                    project(a, t, x, t * 64 * c, weights, w0, n, c, 0, acc)
            for i in T.serial(T.ceildiv(tiles, workers)):
                t = i * workers + worker
                if t < tiles:
                    if down:
                        T.evaluate(T.call_extern("void", "sd_down", window.access_ptr("w"), x.access_ptr("r"), t, w, c))
                        project(y, t, window, 0, weights, 0, out, c, 0, wide)
                    else:
                        project(y, t, x, t * 64 * c, weights, 0, out, c, 0, wide)
            # Reuse the projection scratch. C5 needs 4.5 MB for one block.
            T.sync_grid()
            for block in T.serial(depth):
                if block == 0 or block < steps:
                    if worker == 0:
                        T.dma_copy(Blocks[block, :], weights)
                        T.dma_wait(0)
                    T.sync_grid()
                    if block > 0:
                        for i in T.serial(T.ceildiv(tiles, workers)):
                            t = i * workers + worker
                            if t < tiles:
                                project(a, t, y, t * 64 * out, weights, 0, n, out, 0, acc)
                    T.sync_grid()
                    for i in T.serial(T.ceildiv(tiles, workers)):
                        t = i * workers + worker
                        if t < tiles:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_neighbors",
                                    window.access_ptr("w"),
                                    a.access_ptr("r"),
                                    t,
                                    down * T.Cast("int32", block == 0),
                                    h,
                                    w,
                                    n,
                                    0,
                                )
                            )
                            project(b, 0, window, 0, weights, wb, n, k, 0, acc)
                            project(y, t, b, 0, weights, wc, out, n, 1, wide)
                    T.sync_grid()
            if worker == 0:
                T.dma_copy(y, Y)
                T.dma_wait(0)

    return stage
