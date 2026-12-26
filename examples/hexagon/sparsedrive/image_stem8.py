"""INT8 7x7 RGB convolution with a three-row native max-pooling window."""

from pathlib import Path
import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout
from .image import RGB_MEAN, RGB_STD
from .image_hmx import HMX, direct_data
from .image_conv import pack_weights
from .image_residual import fixed_point

PIXEL_PADDING = int.from_bytes(np.rint(RGB_MEAN).astype(np.uint8).tobytes(), "little")


def pack_rgb8(images, quant):
    if images.shape != (1, 6, 3, 256, 704) or images.dtype != np.float32:
        raise ValueError("Expected six normalized views in float32 NCHW order")
    if "pixel_rgb" in quant:
        x = images[0] * RGB_STD[:, None, None] + RGB_MEAN[:, None, None]
        np.rint(x, out=x)
        return np.ascontiguousarray(x.clip(0, 255).astype(np.uint8).transpose(0, 2, 3, 1))
    scale, zero = quant["rgb"]
    x = np.ascontiguousarray(images[0].transpose(0, 2, 3, 1))
    return np.clip(np.rint(x / scale) + zero, 0, 255).astype(np.uint8)


def stem_padding(quant):
    """Pass a scalar zero point or the three rounded means in RGB byte order."""
    if "pixel_rgb" in quant:
        return PIXEL_PADDING
    return quant["rgb"][1]


def stem_parameters(weight, bias, quant, exact=False):
    src = quant["pixel_rgb"] if "pixel_rgb" in quant else quant["rgb"]
    dst = quant["pool"]
    if not exact:
        return np.frombuffer(direct_data(weight, bias, src, dst), np.uint8)
    panel, affine = pack_weights(weight, bias, src, dst)
    scale = abs(weight).max((1, 2, 3)) / 127
    codes = np.rint(weight.reshape(64, -1) / scale[:, None])
    p = fixed_point(codes, affine[0], affine[1], 0)
    return np.frombuffer(panel.tobytes() + p.tobytes(), np.uint8)


def stem8():
    path = Path(__file__)
    source = path.with_name("image_residual.h").read_text() + HMX + path.with_suffix(".h").read_text()
    size = 64 * (160 + 16)

    @T.prim_func
    def rgb8(
        X: T.Tensor((256 * 704 * 3,), "uint8"),
        Weights: T.Tensor((size,), "uint8"),
        Y: T.Tensor((64, 176, 64), "uint8"),
        zero: T.int32,
        exact: T.int32,
    ):
        with T.Kernel(4, num_workers=4) as worker:
            T.import_source(source)
            T.annotate_dma_only(X, Weights, Y)
            rgb = T.alloc_global((256 * 704 * 3,), "uint8", scope="global.vtcm")
            params = T.alloc_global((size,), "uint8", scope="global.vtcm")
            ring = T.alloc_shared((3 * 384 * 64,), "uint8", align=2048)
            stripe = T.alloc_shared((16, 176, 64), "uint8", align=2048)
            rows = T.alloc_shared((71 * 96 * 128,), "uint8")
            raw = T.alloc_shared((64 * 160,), "uint8", align=2048)
            acc = T.alloc_shared((64, 64), "int32", align=2048)
            if worker == 0:
                T.dma_copy(X, rgb)
                T.dma_wait(0)
            if worker == 1:
                T.dma_copy(Weights, params)
                T.dma_wait(0)
            T.sync_grid()
            T.evaluate(T.call_extern("void", "sd_stem8_rows", rows.access_ptr("w"), rgb.access_ptr("r"), worker, zero))
            for turn in T.serial(33):
                row = worker * 32 + turn - 1
                if row >= 0:
                    for tile in T.serial(6):
                        offset = (turn % 3 * 6 + tile) * 64 * 64
                        T.evaluate(T.call_extern("void", "sd_stem8_pack", raw.access_ptr("w"), rows.access_ptr("r"), turn, tile))
                        if exact == 0:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_hmx_output",
                                    T.address_of(ring[offset]),
                                    raw.access_ptr("r"),
                                    params.access_ptr("r"),
                                    64,
                                    160,
                                    0,
                                    acc.access_ptr("w"),
                                )
                            )
                        else:
                            a = T.make_tensor_from_addr(T.address_of(raw[0]), (64, 160), "uint8", storage_scope="shared.dyn")
                            b = T.make_tensor_from_addr(T.address_of(params[0]), (64, 160), "int8", storage_scope="shared.dyn")
                            T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hvx_panel_layout(b, paired=True)})
                            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_epilogue",
                                    T.address_of(ring[offset]),
                                    acc.access_ptr("r"),
                                    T.address_of(params[64 * 160]),
                                    64,
                                    0,
                                )
                            )
                else:
                    T.clear(ring[: 384 * 64])
                if turn > 0 and turn % 2 == 0:
                    T.evaluate(T.call_extern("void", "sd_stem8_pool", stripe.access_ptr("w"), ring.access_ptr("r"), turn // 2 - 1))
            T.dma_copy(stripe, Y[worker * 16 : worker * 16 + 16, :, :])
            T.dma_wait(0)

    return rgb8
