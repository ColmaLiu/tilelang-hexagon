"""Lateral convolution, top-down addition and smoothing in native tiles."""

from pathlib import Path

import numpy as np

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

from .image_hmx import HMX
from .image import LEVELS, image_graph
from .image_residual import layer_data


def lateral_size(level):
    if level == 6:
        return 2048
    h, w = LEVELS[level - 2]
    return h * ((w + 3) // 4 * 4) * 256


def pyramid_parameters(weights, quant, level, direct=False, byte=False):
    pair = [l for l in image_graph() if l.name in (f"l{level}", f"p{level}")]
    lateral = layer_data(pair[0], weights, quant, direct)
    if direct and level == 5:
        lateral += bytes([1]) + bytes(3071)
    smooth = layer_data(pair[1], weights, quant, byte)
    return np.frombuffer(lateral, np.uint8), np.frombuffer(smooth, np.uint8)


def pyramid(level, direct=False, byte=False):
    source = Path(__file__).with_name("image_residual.h").read_text() + (HMX if direct or byte else "")
    dtype = "uint8" if byte else "float16"
    h, w = LEVELS[level - 2]
    c = 256 << (level - 2)
    pitch = (w + 3) // 4 * 4
    sites = h * pitch
    tiles = sites // 64
    workers = 4
    n_x = sites * c
    n_y = sites * 256
    n_hi = lateral_size(level + 1)
    n_lateral = 256 * (c + 16) + (3072 if direct else 0)
    n_smooth = 256 * (9 * 256 + (16 if byte else 8))
    upper = int(level < 5)

    @T.macro
    def product(inp, offset, weights, k, acc):
        a = T.make_tensor_from_addr(T.address_of(inp[offset]), (64, k), "uint8", storage_scope="shared.dyn")
        b = T.make_tensor_from_addr(T.address_of(weights[0]), (256, k), "int8", storage_scope="shared.dyn")
        T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hvx_panel_layout(b, paired=True)})
        T.gemm(a, b, acc, transpose_B=True, clear_accum=True)

    @T.prim_func
    def fpn(
        X: T.Tensor((n_x,), "uint8"),
        Hi: T.Tensor((n_hi,), "uint8"),
        Lateral: T.Tensor((n_lateral,), "uint8"),
        Smooth: T.Tensor((n_smooth,), "uint8"),
        L: T.Tensor((n_y,), "uint8"),
        Y: T.Tensor((h * w, 256), dtype),
        zero: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(source)
            T.annotate_dma_only(X, Hi, Lateral, Smooth, L, Y)
            x = T.alloc_global((n_x,), "uint8", scope="global.vtcm")
            smooth = T.alloc_global((n_smooth,), "uint8", scope="global.vtcm")
            hi = T.alloc_global((n_hi,), "uint8", scope="global.vtcm")
            lateral = T.alloc_global((n_lateral,), "uint8", scope="global.vtcm")
            y = T.alloc_global((n_y,), "uint8", scope="global.vtcm")
            tail = T.alloc_global((sites if not upper else 1, 256), dtype, scope="global.vtcm")
            window = T.alloc_shared((64 * 2304,), "uint8", align=2048)
            acc = T.alloc_shared((64, 256), "int32", align=2048)
            output = T.alloc_shared((64, 256), dtype)
            panels = T.alloc_shared((64 * 256 if byte else 128,), "uint8", align=2048)
            if worker == 0:
                T.dma_copy(X, x)
                T.dma_wait(0)
            if worker == 1:
                T.dma_copy(Hi, hi)
                T.dma_wait(0)
            if worker == 2:
                T.dma_copy(Lateral, lateral)
                T.dma_wait(0)
            T.sync_grid()
            # Load smoothing weights while all workers compute the lateral sum.
            if worker == 0:
                T.dma_copy(Smooth, smooth)
            for i in T.serial(T.ceildiv(tiles, workers)):
                t = i * workers + worker
                if t < tiles:
                    if upper:
                        T.evaluate(T.call_extern("void", "sd_upsample", T.address_of(y[t * 64 * 256]), hi.access_ptr("r"), t, w))
                    if direct:
                        # Ratios outside the signed halfword range use the
                        # original INT32 path, selected by a zero factor.
                        factor = 256 * (c + 20) if upper else 256 * (c + 16)
                        if lateral[factor] != 0 or lateral[factor + 1] != 0:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_hmx_output",
                                    T.address_of(y[t * 64 * 256]),
                                    T.address_of(x[t * 64 * c]),
                                    lateral.access_ptr("r"),
                                    256,
                                    c,
                                    upper,
                                    acc.access_ptr("w"),
                                )
                            )
                        else:
                            product(x, t * 64 * c, lateral, c, acc)
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_epilogue",
                                    T.address_of(y[t * 64 * 256]),
                                    acc.access_ptr("r"),
                                    T.address_of(lateral[c * 256]),
                                    256,
                                    upper,
                                )
                            )
                    else:
                        product(x, t * 64 * c, lateral, c, acc)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_epilogue",
                                T.address_of(y[t * 64 * 256]),
                                acc.access_ptr("r"),
                                T.address_of(lateral[c * 256]),
                                256,
                                upper,
                            )
                        )
            T.sync_grid()
            if worker == 0:
                T.dma_wait(0)
            # No finer level consumes the lateral result at P2.
            if level > 2:  # noqa: SIM102 - specialize before generating the worker branch
                if worker == 1:
                    T.dma_copy(y, L)
                    T.dma_wait(0)
            T.sync_grid()
            affine = T.make_tensor_from_addr(T.address_of(smooth[2304 * 256]), (2, 256), "float32", storage_scope="shared.dyn")
            for i in T.serial(T.ceildiv(tiles, workers)):
                t = i * workers + worker
                if t < tiles:
                    T.evaluate(T.call_extern("void", "sd_neighbors", window.access_ptr("w"), y.access_ptr("r"), t, 0, h, w, 256, zero))
                    if byte:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_hmx_output",
                                panels.access_ptr("w"),
                                window.access_ptr("r"),
                                smooth.access_ptr("r"),
                                256,
                                2304,
                                0,
                                acc.access_ptr("w"),
                                1,
                            )
                        )
                        # Reuse the output tile only after its preceding DMA.
                        T.dma_wait(0)
                        T.evaluate(T.call_extern("void", "sd_join_panels", output.access_ptr("w"), panels.access_ptr("r")))
                    else:
                        product(window, 0, smooth, 2304, acc)
                        T.dma_wait(0)
                        for r, j in T.Parallel(64, 256):
                            output[r, j] = T.Cast("float16", T.Cast("float32", acc[r, j]) * affine[0, j] + affine[1, j])
                    if upper:
                        T.dma_copy(output, Y[t * 64 : t * 64 + 64, :])
                    else:
                        T.copy(output, tail[t * 64 : t * 64 + 64, :])
            T.dma_wait(0)
            if not upper:
                T.sync_grid()
                for i in T.serial(2):
                    row = worker * 2 + i
                    T.dma_copy(tail[row * pitch : row * pitch + w, :], Y[row * w : row * w + w, :])
                    T.dma_wait(0)

    return fpn
