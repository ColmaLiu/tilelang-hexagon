"""Channels-last convolutions with offline HMX weights and on-chip windows."""

from pathlib import Path

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

PACK = Path(__file__).with_name("image_pack.h").read_text()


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
    if (c % 64 and not stem) or n % bn or rows % 64 or (integer and (stem or residual)):
        raise ValueError(layer)
    x_type, w_type, acc_type = ("uint8", "int8", "int32") if integer else ("float16", "float16", "float32")
    requant = integer and not layer.name.startswith("p")
    y_type = "uint8" if requant else "float16"
    relu = layer.relu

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
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(PACK)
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
                        for i in T.serial(T.min(rows, start + count - base)):
                            for j in T.Parallel(bn):
                                v = T.Cast("float32", acc[i, j]) * params[0, j] + params[1, j]
                                idx = ((base + i) // (2 * ow)) * (ow // 2) + ((base + i) % ow) // 2 if upsample else base + i
                                merged = v + T.Cast("float32", Skip[idx, panel * bn + j]) if residual else v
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


def max_pool(workers=4):
    @T.prim_func
    def pool(X: T.Tensor((128, 352, 64), "float16"), Y: T.Tensor((64, 176, 64), "float16")):
        with T.Kernel(64, num_workers=workers) as row:
            T.import_source(PACK)
            T.evaluate(T.call_extern("void", "sd_pool", Y.access_ptr("w"), X.access_ptr("r"), row))

    return pool


def image_kernels(arch, integer=False):
    from .image import image_graph

    kernels = [(max_pool(), [1])]
    lookup = {"pool": 0}
    shapes = {}
    for layer in image_graph():
        use_int = integer and layer.name != "stem"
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
