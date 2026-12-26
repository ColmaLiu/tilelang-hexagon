"""Keep the 7x7 convolution, ReLU and stride-two max pooling in VTCM."""

from pathlib import Path
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout

_STEM = Path(__file__).with_name("fused_stem.h").read_text()


def fused_stem(integer=False, *, packed=False):
    if packed and not integer:
        raise ValueError("Packed stem requires an integer output")
    dtype = "uint8" if integer else "float16"

    @T.prim_func
    def stem(
        X: T.Tensor((256, 704, 3), "float16"),
        W: T.Tensor((64, 160), "float16"),
        Params: T.Tensor((2, 64), "float32"),
        Y: T.Tensor((64, 176, 64), dtype),
        multiplier: T.float32,
    ):
        with T.Kernel(4, num_workers=4) as worker:
            T.import_source(_STEM)
            if packed:
                T.annotate_dma_only(Y)
            stripe = T.alloc_shared((16 if packed else 1, 176, 64), "uint8")
            b = T.alloc_shared((64, 160), "float16")
            bias = T.alloc_shared((64,), "float32")
            raw = T.alloc_shared((352 * 160,), "float16", align=2048)
            a = T.make_tensor_from_addr(T.address_of(raw[0]), (352, 160), "float16", storage_scope="shared.dyn")
            acc = T.alloc_shared((352, 64), "float32")
            ring = T.alloc_shared((3, 352, 64), "float16")
            T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hmx_weight_layout(b, True), W: make_hmx_weight_layout(W, True)})
            T.copy(W, b)
            T.copy(Params[1, :], bias)
            for turn in T.serial(33):
                row = worker * 32 + turn - 1
                if row >= 0:
                    T.evaluate(T.call_extern("void", "sd_stem_pack", raw.access_ptr("w"), X.access_ptr("r"), row))
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
                    for i, j in T.Parallel(352, 64):
                        ring[turn % 3, i, j] = T.Cast("float16", T.max(0.0, acc[i, j] + bias[j]))
                else:
                    T.clear(ring[0, :, :])
                if turn > 0 and turn % 2 == 0:
                    out = worker * 16 + turn // 2 - 1
                    if integer:
                        tmp = T.alloc_shared((176, 64), "float16")
                        T.evaluate(T.call_extern("void", "sd_ring_pool", tmp.access_ptr("w"), ring.access_ptr("r")))
                        if packed:
                            codes = T.alloc_shared((176, 64), "uint8")
                            for i, j in T.Parallel(88, 128):
                                codes[i * 2 + j // 64, j % 64] = T.Cast(
                                    "uint8", T.min(255.0, T.Cast("float32", tmp[i * 2 + j // 64, j % 64]) * multiplier + 0.5)
                                )
                            T.evaluate(T.call_extern("void", "sd_pool_tiles", stripe.access_ptr("w"), codes.access_ptr("r"), turn // 2 - 1))
                        else:
                            for i, j in T.Parallel(176, 64):
                                Y[out, i, j] = T.Cast("uint8", T.min(255.0, T.Cast("float32", tmp[i, j]) * multiplier + 0.5))
                    else:
                        T.evaluate(T.call_extern("void", "sd_ring_pool", T.address_of(Y[out, 0, 0]), ring.access_ptr("r")))

            if packed:
                T.dma_copy(stripe, Y[worker * 16 : worker * 16 + 16, :, :])
                T.dma_wait(0)

    return stem
