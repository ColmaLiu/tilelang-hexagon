"""Front camera convolutions with on-chip windows and pooling."""

from pathlib import Path
import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout, make_hmx_output_layout
from .dense import SOURCE, tiles


def ego_weights(weight):
    """Reorder the reduction axis from channel, y, x to y, x, channel."""
    return tiles(np.asarray(weight).reshape(256, 256, 9).transpose(0, 2, 1).reshape(256, 2304))


def ego_kernel(workers):
    source = SOURCE + Path(__file__).with_suffix(".h").read_text()

    @T.prim_func
    def ego(
        out: T.Tensor((256,), "float32"),
        x: T.Tensor((1,), "float16"),
        w0: T.Tensor((256 * 2304,), "float16"),
        b0: T.Tensor((256,), "float32"),
        w1: T.Tensor((256 * 2304,), "float16"),
        b1: T.Tensor((256,), "float32"),
        start: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.import_source(source)
            T.annotate_dma_only(w0, w1)
            t0 = T.alloc_global((256 * 2304,), "float16", scope="global.vtcm")
            t1 = T.alloc_global((256 * 2304,), "float16", scope="global.vtcm")
            m0 = T.make_tensor_from_addr(T.address_of(t0[0]), (256, 2304), "float16", storage_scope="shared.dyn")
            m1 = T.make_tensor_from_addr(T.address_of(t1[0]), (256, 2304), "float16", storage_scope="shared.dyn")
            pixels = T.alloc_global((176 * 256,), "float16", scope="global.vtcm")
            a = T.alloc_shared((64, 2304), "float16")
            z = T.alloc_shared((64, 256), "float16")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_output_layout(z),
                    m0: make_hmx_weight_layout(m0, True),
                    m1: make_hmx_weight_layout(m1, True),
                }
            )
            if wk == 0:
                T.dma_copy(w0, t0)
            if wk == 1:
                T.dma_copy(w1, t1)
            if wk < 3:
                T.evaluate(T.call_extern("void", "sd_ego_windows<1>", a.access_ptr("w"), x.access_ptr("r"), wk * 64, start))
            T.dma_wait()
            T.sync_grid()
            if wk < 3:
                T.gemm(a, m0, z, transpose_B=True, clear_accum=True)
                T.evaluate(T.call_extern("void", "sd_ego_pixels", pixels.access_ptr("w"), z.access_ptr("r"), b0.access_ptr("r"), wk * 64))
            T.sync_grid()
            if wk == 0:
                T.evaluate(T.call_extern("void", "sd_ego_windows<2>", a.access_ptr("w"), pixels.access_ptr("r"), 0, 0))
                T.gemm(a, m1, z, transpose_B=True, clear_accum=True)
                T.evaluate(T.call_extern("void", "sd_ego_mean", out.access_ptr("w"), z.access_ptr("r"), b1.access_ptr("r")))

    return ego
