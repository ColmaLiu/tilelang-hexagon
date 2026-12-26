"""Tiled prediction branches for boxes, lines, motion and planning."""

from pathlib import Path

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

from .dense import SOURCE


def predict_branch(depth, norm, workers):
    if depth not in (1, 2):
        raise ValueError("Expected one or two layers before each norm")
    h = 2 * depth
    source = (
        Path(__file__).with_name("linear.h").read_text()
        + SOURCE
        + Path(__file__).with_name("ffn.h").read_text()
        + Path(__file__).with_name("refinement.h").read_text()
    )

    @T.prim_func
    def predict(
        out: T.Tensor((1,), "float32"),
        x: T.Tensor((1,), "float32"),
        weights: T.Tensor((h * 256 * 256,), "float16"),
        params: T.Tensor((h, 768), "float32"),
        output: T.Tensor((64 * 256,), "float16"),
        bias: T.Tensor((64,), "float32"),
        rows: T.int32,
        width: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(source)
            T.annotate_dma_only(weights, output)
            shared = T.alloc_global((h * 256 * 256,), "float16", scope="global.vtcm")
            last = T.alloc_global((64 * 256,), "float16", scope="global.vtcm")
            a = T.alloc_shared((64, 256), "float16")
            z = T.alloc_shared((64, 256), "float16")
            c = T.alloc_shared((64, 64), "float16")
            head = T.make_tensor_from_addr(T.address_of(last[0]), (64, 256), "float16", storage_scope="shared.dyn")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_output_layout(z),
                    c: make_hmx_output_layout(c),
                    head: make_hmx_weight_layout(head, True),
                }
            )
            if worker == 0:
                T.dma_copy(weights, shared)
            if worker == 1:
                T.dma_copy(output, last)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, 64 * workers)):
                r = (i * workers + worker) * 64
                if r < rows:
                    T.evaluate(T.call_extern("void", "sd_load<256>", a.access_ptr("w"), x.access_ptr("r"), r, rows, 64))
                    for layer in T.serial(h):
                        w = T.make_tensor_from_addr(
                            T.address_of(shared[layer * 256 * 256]), (256, 256), "float16", storage_scope="shared.dyn"
                        )
                        T.annotate_layout({w: make_hmx_weight_layout(w, True)})
                        T.gemm(a, w, z, transpose_B=True, clear_accum=True)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_next_layer",
                                a.access_ptr("w"),
                                z.access_ptr("r"),
                                params.access_ptr("r"),
                                layer,
                                T.if_then_else((layer + 1) % depth == 0, int(norm), 0),
                            )
                        )
                    T.gemm(a, head, c, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern("void", "sd_prediction", out.access_ptr("w"), c.access_ptr("r"), bias.access_ptr("r"), r, rows, width)
                    )

    return predict
