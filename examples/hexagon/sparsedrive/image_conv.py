"""Channels-last convolutions with offline HMX weights and on-chip windows."""

from pathlib import Path

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

PACK = Path(__file__).with_name("image_pack.h").read_text()


NARROW = """
#ifndef TL_SD_COPY64
#define TL_SD_COPY64
static inline void sd_copy64(uint8_t *dst, const uint8_t *src, int rows) {
  for (int i = 0; i < rows / 2; ++i)
    tl_hvx_storeu(dst + i * 128, tl_hvx_load<true>(src + i * 128));
  if (rows & 1)
    tl_hvx_store_bytes(dst + (rows - 1) * 64,
                       tl_hvx_load<true>(src + (rows - 1) * 64), 64);
}
#endif
"""


def quant_range(low, high):
    step = (max(0, high) - min(0, low)) / 255
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Expected a finite nonempty quantization range")
    return step, int(np.clip(np.rint(-low / step), 0, 255))


def pack_weights(weight, bias, input_q=None, output_q=None):
    """Return prepacked [N,K], and the affine map from accumulator to output."""
    n = weight.shape[0]
    w = weight.transpose(0, 2, 3, 1).reshape(n, -1)
    if w.shape[1] % 32:
        w = np.pad(w, ((0, 0), (0, -w.shape[1] % 32)))
    k = w.shape[1]
    scale = np.ones(n, np.float32)
    if input_q is None:
        tiles = w.astype(np.float16).reshape(n // 32, 32, k // 32, 16, 2).transpose(0, 2, 3, 1, 4)
    else:
        sx, zx = input_q
        sy, zy = output_q or (1.0, 0)
        sw = np.max(abs(w), axis=1) / 127
        sw[sw == 0] = 1
        codes = np.rint(w / sw[:, None]).astype(np.int8)
        scale = sw * np.float32(sx / sy)
        bias = bias / np.float32(sy) + np.float32(zy) - codes.sum(axis=1, dtype=np.int32).astype("f") * np.float32(zx) * scale
        tiles = codes.reshape(n // 64, 2, 32, k // 32, 8, 4).transpose(0, 3, 1, 4, 2, 5)
    return np.ascontiguousarray(tiles).reshape(n, k), np.stack([scale, bias]).astype("f")


def convolution(layer, integer=False, rows=64, workers=4, profile=False):
    h, w, c, n, k = layer.height, layer.width, layer.channels, layer.outputs, layer.k
    size, stride = layer.size, layer.stride
    oh, ow, _ = layer.shape
    pixels = oh * ow
    bn = min(n, 256)
    stem = layer.name == "stem"
    residual = bool(layer.add)
    upsample = residual and layer.name.startswith("l")
    extra = pixels // 4 if upsample else pixels if residual else 1
    if (c % 64 and not stem) or n % bn or rows <= 0 or rows % 64 or (integer and (stem or (residual and bn == 64))):
        raise ValueError(layer)
    x_type, w_type, acc_type = ("uint8", "int8", "int32") if integer else ("float16", "float16", "float32")
    requant = integer and not layer.name.startswith("p")
    y_type = "uint8" if requant else "float16"
    relu = layer.relu
    imports = PACK + NARROW if requant and bn == 64 else PACK

    @T.prim_func
    def conv(
        X: T.Tensor((h * w, c), x_type),
        W: T.Tensor((n, k), w_type),
        Params: T.Tensor((2, n), "float32"),
        Y: T.Tensor((pixels, n), y_type),
        Times: T.Tensor((workers, 4), "int64"),
        start: T.int32,
        count: T.int32,
        zero: T.int32,
        Skip: T.Tensor((extra, n), y_type),
        skip_scale: T.float32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(imports)
            b = T.alloc_global((bn, k), w_type, scope="global.vtcm")
            raw = T.alloc_shared((rows * k,), x_type, align=2048)
            a = T.make_tensor_from_addr(T.address_of(raw[0]), (rows, k), x_type, storage_scope="shared.dyn")
            acc = T.alloc_shared((rows, bn), acc_type)
            params = T.alloc_shared((2, bn), "float32")
            T.annotate_layout({a: make_hmx_activation_layout(a)})
            if integer:
                T.annotate_layout({W: make_hvx_panel_layout(W, paired=True), b: make_hvx_panel_layout(b, paired=True)})
            else:
                T.annotate_layout({W: make_hmx_weight_layout(W, True), b: make_hmx_weight_layout(b, True)})
            for panel in T.serial(n // bn):
                if worker == 0:
                    T.copy(W[panel * bn : (panel + 1) * bn, :], b)
                T.copy(Params[:, panel * bn : (panel + 1) * bn], params)
                T.sync_grid()
                for tile in T.serial(T.ceildiv(count, workers * rows)):
                    base = start + (tile * workers + worker) * rows
                    if base < start + count:
                        if profile:
                            Times[worker, 0] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
                        if stem:
                            T.evaluate(T.call_extern("void", "sd_rgb", raw.access_ptr("w"), X.access_ptr("r"), base, rows))
                        else:
                            T.evaluate(
                                T.call_extern(
                                    "void", "sd_windows", raw.access_ptr("w"), X.access_ptr("r"), base, rows, h, w, c, size, stride, zero
                                )
                            )
                        if profile:
                            Times[worker, 1] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
                        T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
                        if profile:
                            Times[worker, 2] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
                        if requant and bn == 64:
                            # Two spatial rows fill one HVX byte vector.
                            codes = T.alloc_shared((rows, 64), "uint8")
                            for i, j in T.Parallel(rows, 64):
                                v = T.Cast("float32", acc[i, j]) * params[0, j] + params[1, j]
                                codes[i, j] = T.Cast("uint8", T.min(255.0, T.max(0.0, v + 0.5)))
                            valid = T.min(rows, start + count - base)
                            T.evaluate(T.call_extern("void", "sd_copy64", T.address_of(Y[base, 0]), codes.access_ptr("r"), valid))
                        else:
                            for i in T.serial(T.min(rows, start + count - base)):
                                for j in T.Parallel(bn):
                                    v = T.Cast("float32", acc[i, j]) * params[0, j] + params[1, j]
                                    idx = ((base + i) // (2 * ow)) * (ow // 2) + ((base + i) % ow) // 2 if upsample else base + i
                                    factor = skip_scale if integer else 1.0
                                    merged = v + T.Cast("float32", Skip[idx, panel * bn + j]) * factor if residual else v
                                    z = T.max(merged, 0.0) if relu else merged
                                    if requant:
                                        Y[base + i, panel * bn + j] = T.Cast("uint8", T.min(255.0, T.max(0.0, z + 0.5)))
                                    else:
                                        Y[base + i, panel * bn + j] = T.Cast("float16", z)
                        if profile:
                            Times[worker, 3] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
                if n > bn:
                    T.sync_grid()

    return conv


def max_pool(workers=4, integer=False):
    dtype = "uint8" if integer else "float16"

    @T.prim_func
    def pool(X: T.Tensor((128, 352, 64), "float16"), Y: T.Tensor((64, 176, 64), dtype), multiplier: T.float32):
        with T.Kernel(64, num_workers=workers) as row:
            T.import_source(PACK)
            if integer:
                tmp = T.alloc_shared((176, 64), "float16")
                T.evaluate(T.call_extern("void", "sd_pool", tmp.access_ptr("w"), X.access_ptr("r"), row))
                for i, j in T.Parallel(176, 64):
                    Y[row, i, j] = T.Cast("uint8", T.min(255.0, T.Cast("float32", tmp[i, j]) * multiplier + 0.5))
            else:
                T.evaluate(T.call_extern("void", "sd_pool", T.address_of(Y[row, 0, 0]), X.access_ptr("r"), row))

    return pool


def quantize_level(height, width, workers=4):
    @T.prim_func
    def quantize(
        X: T.Tensor((height, width * 256), "float16"), Y: T.Tensor((height, width * 256), "uint8"), scale: T.float32, zero: T.float32
    ):
        with T.Kernel(height, num_workers=workers) as row:
            for j in T.Parallel(width * 256):
                y = T.Cast("float32", X[row, j]) * scale + zero + 0.5
                Y[row, j] = T.Cast("uint8", T.max(0.0, T.min(255.0, y)))

    return quantize


def image_kernels(arch, integer=False, *, smoothing_only=False, fused=False):
    from .image import image_graph

    if smoothing_only and not integer:
        raise ValueError("Smoothing in INT8 requires calibration")
    if fused:
        from .fused_stem import fused_stem

        kernels = [(fused_stem(integer and not smoothing_only), [3])]
        lookup = {"stem": 0}
    else:
        kernels = [(max_pool(integer=integer and not smoothing_only), [1])]
        lookup = {"pool": 0}
    shapes = {}
    for layer in image_graph():
        if fused and layer.name == "stem":
            continue
        use_int = integer and layer.name != "stem" and (not smoothing_only or layer.name.startswith("p"))
        if smoothing_only and use_int:
            lookup["quant_" + layer.name] = len(kernels)
            kernels.append((quantize_level(layer.height, layer.width), [1]))
        rows = 128 if arch == "v73" and layer.name == "p2" and not integer else 64
        signature = (
            layer.height,
            layer.width,
            layer.channels,
            layer.outputs,
            layer.size,
            layer.stride,
            layer.relu,
            bool(layer.add),
            layer.name[0] == "l",
            layer.name[0] == "p",
            use_int,
            rows,
        )
        if signature not in shapes:
            shapes[signature] = len(kernels)
            kernels.append((convolution(layer, use_int, rows), [3, 4]))
        lookup[layer.name] = shapes[signature]
    return kernels, lookup
