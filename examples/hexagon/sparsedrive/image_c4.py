"""Six INT8 C4 bottlenecks with resident, four-pixel interleaved feature tiles."""

from pathlib import Path

import numpy as np

from .image import image_graph
from .image_conv import pack_weights, quant_range

C4 = tuple(layer for layer in image_graph() if layer.name.startswith("c4"))
SITES = 16 * 44
CHANNELS = 1024
PROJECTION = 512 * (1024 + 256) + 16 * (1024 + 256)
BLOCK = 256 * (1024 + 2304 + 1024) + 16 * (256 + 256 + 1024)


def native(features):
    """[camera, height, width, channels] to native HMX byte tiles."""
    b, h, w, c = features.shape
    return np.ascontiguousarray(features.reshape(b, h * w // 64, 16, 4, c // 32, 32).transpose(0, 1, 4, 2, 5, 3))


def unpack(tiles, height, width, channels):
    t = tiles.reshape(-1, height * width // 64, channels // 32, 16, 32, 4)
    return t.transpose(0, 1, 3, 5, 2, 4).reshape(-1, height, width, channels)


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


def parameters(weights, ranges):
    """Return filter panels followed by their per-channel integer epilogues."""
    quant = {name: quant_range(*bounds) for name, bounds in ranges.items()}
    first = []
    body = []
    for i, l in enumerate(C4):
        sx, zx = quant[l.source]
        sy, zy = quant[l.name]
        if zx or (l.relu and zy):
            raise ValueError("C4 consumes unsigned post-ReLU data")
        with np.load(Path(weights) / f"{l.name}.npz") as f:
            w, b = f["weight"], f["bias"]
        panels, affine = pack_weights(w, b, (sx, zx), (sy, zy))
        ss, zs = quant[l.add] if l.add else (0, 0)
        skip = ss / sy
        # Sum bounds are per logical filter, before interleaving the panels.
        sw = abs(w).max((1, 2, 3)) / 127
        sw[sw == 0] = 1
        codes = np.rint(w.reshape(l.outputs, -1) / sw[:, None])
        params = fixed_point(codes, affine[0], affine[1] - skip * zs, skip)
        target = first if i < 2 else body
        target.extend((panels.tobytes(), params.tobytes()))
    # Block zero uses a separate input projection with 512 columns.
    blocks = bytes(256 * 1024 + 16 * 256) + b"".join(body)
    return np.frombuffer(b"".join(first), np.uint8).reshape(PROJECTION), np.frombuffer(blocks, np.uint8).reshape(6, BLOCK)


def c4_kernel():
    workers = 4
    from tilelang.hexagon import language as T
    from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
    from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

    source = Path(__file__).with_suffix(".h").read_text()
    w0 = 1024 * (512 + 16)
    wb = 256 * (1024 + 16)
    wc = wb + 256 * (2304 + 16)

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

    @T.prim_func
    def c4(
        X: T.Tensor((2816 * 512,), "uint8"),
        Proj: T.Tensor((PROJECTION,), "uint8"),
        Blocks: T.Tensor((6, BLOCK), "uint8"),
        Y: T.Tensor((704 * 1024,), "uint8"),
        steps: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(source)
            T.annotate_dma_only(X, Proj, Blocks, Y)
            x = T.alloc_global((2816 * 512,), "uint8", scope="global.vtcm")
            a = T.alloc_global((2816 * 256,), "uint8", scope="global.vtcm")
            y = T.alloc_global((704 * 1024,), "uint8", scope="global.vtcm")
            p = T.alloc_global((PROJECTION,), "uint8", scope="global.vtcm")
            weights = T.alloc_global((BLOCK,), "uint8", scope="global.vtcm")
            window = T.alloc_shared((64 * 2304,), "uint8", align=2048)
            b = T.alloc_shared((64 * 256,), "uint8", align=2048)
            acc = T.alloc_shared((64, 256), "int32")
            wide = T.alloc_shared((64, 1024), "int32")
            if worker == 0:
                T.dma_copy(X, x)
                T.dma_wait(0)
            if worker == 1:
                T.dma_copy(Proj, p)
                T.dma_wait(0)
            for block in T.serial(6):
                if block == 0 or block < steps:
                    if worker == 2:
                        T.dma_copy(Blocks[block, :], weights)
                        T.dma_wait(0)
                    T.sync_grid()
                    if block == 0:
                        for i in T.serial(T.ceildiv(44, workers)):
                            t = i * workers + worker
                            if t < 44:
                                product(x, t * 64 * 512, p, w0, 256, 512, acc)
                                put(a, t, acc, p, w0 + 256 * 512, 256, 0)
                    else:
                        for i in T.serial(T.ceildiv(11, workers)):
                            t = i * workers + worker
                            if t < 11:
                                product(y, t * 64 * 1024, weights, 0, 256, 1024, acc)
                                put(a, t, acc, weights, 256 * 1024, 256, 0)
                    T.sync_grid()
                    for i in T.serial(T.ceildiv(11, workers)):
                        t = i * workers + worker
                        if t < 11:
                            if block == 0:
                                T.evaluate(T.call_extern("void", "sd_down", window.access_ptr("w"), x.access_ptr("r"), t))
                                product(window, 0, p, 0, 1024, 512, wide)
                                put(y, t, wide, p, 1024 * 512, 1024, 0)
                            T.evaluate(
                                T.call_extern(
                                    "void", "sd_neighbors", window.access_ptr("w"), a.access_ptr("r"), t, T.Cast("int32", block == 0)
                                )
                            )
                            product(window, 0, weights, wb, 256, 2304, acc)
                            put(b, 0, acc, weights, wb + 256 * 2304, 256, 0)
                            product(b, 0, weights, wc, 1024, 256, wide)
                            put(y, t, wide, weights, wc + 1024 * 256, 1024, 1)
                    T.sync_grid()
            if worker == 0:
                T.dma_copy(y, Y)
                T.dma_wait(0)

    return c4
