"""Encode the six agent destinations or eighteen ego paths and predict both outputs."""

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_output_layout, make_hmx_weight_layout

from .dense import tiles
from .motion_history import HISTORY, ROOT

SOURCE = HISTORY + (ROOT / "refinement.h").read_text() + (ROOT / "motion_modes.h").read_text()


def mode_weights(params, module, name):
    enc = "head.motion_plan_head." + name + "_anchor_encoder."
    weights = [tiles(np.asarray(params[enc + i]["weight"])) for i in ("0", "3")]
    affine = np.zeros((6, 3, 256), "f")
    affine[0, 0] = params[enc + "0"]["bias"]
    affine[0, 1] = params[enc + "2"]["gamma"]
    affine[0, 2] = params[enc + "2"]["beta"]
    affine[1, 0] = params[enc + "3"]["bias"]
    data = params[module]
    for branch in ("cls", "reg"):
        prefix = f"{name}_{branch}_"
        for i in range(2):
            index = len(weights)
            linear = prefix + f"linear{i}"
            weights.append(tiles(np.asarray(data[linear + "_weight"])))
            affine[index, 0] = data[linear + "_bias"]
            if branch == "cls":
                affine[index, 1] = data[f"{prefix}norm{i}_gamma"]
                affine[index, 2] = data[f"{prefix}norm{i}_beta"]
    return np.concatenate(weights), affine


def predict_modes(workers):
    @T.prim_func
    def modes(
        logits: T.Tensor((1,), "float32"),
        paths: T.Tensor((1,), "float32"),
        features: T.Tensor((901, 256), "float32"),
        prior: T.Tensor((1,), "float32"),
        inv: T.Tensor((64,), "float32"),
        cls: T.Tensor((900, 10), "float32"),
        box: T.Tensor((900, 11), "float32"),
        weights: T.Tensor((6 * 256 * 256,), "float16"),
        params: T.Tensor((6, 768), "float32"),
        wc: T.Tensor((64 * 256,), "float16"),
        bc: T.Tensor((64,), "float32"),
        wr: T.Tensor((64 * 256,), "float16"),
        br: T.Tensor((64,), "float32"),
        rows: T.int32,
        width: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(SOURCE)
            T.annotate_dma_only(weights, wc, wr)
            shared = T.alloc_global((6 * 256 * 256,), "float16", scope="global.vtcm")
            ct = T.alloc_global((64 * 256,), "float16", scope="global.vtcm")
            rt = T.alloc_global((64 * 256,), "float16", scope="global.vtcm")
            head = T.make_tensor_from_addr(T.address_of(ct[0]), (64, 256), "float16", storage_scope="shared.dyn")
            reg = T.make_tensor_from_addr(T.address_of(rt[0]), (64, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((64, 256), "float16")
            z = T.alloc_shared((64, 256), "float16")
            common = T.alloc_shared((64, 256), "float16")
            out = T.alloc_shared((64, 64), "float16")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_output_layout(z),
                    common: make_hmx_activation_layout(common),
                    out: make_hmx_output_layout(out),
                    head: make_hmx_weight_layout(head, True),
                    reg: make_hmx_weight_layout(reg, True),
                }
            )
            if worker == 0:
                T.dma_copy(weights, shared)
            if worker == 1:
                T.dma_copy(wc, ct)
                T.dma_copy(wr, rt)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, 64 * workers)):
                base = (i * workers + worker) * 64
                if base < rows:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_mode_tiles",
                            a.access_ptr("w"),
                            prior.access_ptr("r"),
                            inv.access_ptr("r"),
                            cls.access_ptr("r"),
                            box.access_ptr("r"),
                            base,
                            rows,
                        )
                    )
                    for layer in T.serial(6):
                        w = T.make_tensor_from_addr(
                            T.address_of(shared[layer * 256 * 256]), (256, 256), "float16", storage_scope="shared.dyn"
                        )
                        T.annotate_layout({w: make_hmx_weight_layout(w, True)})
                        if layer == 2 or layer == 4:
                            T.gemm(common, w, z, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(a, w, z, transpose_B=True, clear_accum=True)
                        if layer == 1:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_mode_skip",
                                    common.access_ptr("w"),
                                    z.access_ptr("r"),
                                    params.access_ptr("r"),
                                    features.access_ptr("r"),
                                    base,
                                    rows,
                                )
                            )
                        else:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_next_layer",
                                    a.access_ptr("w"),
                                    z.access_ptr("r"),
                                    params.access_ptr("r"),
                                    layer,
                                    T.if_then_else(layer < 4, 1, 0),
                                )
                            )
                        if layer == 3:
                            T.gemm(a, head, out, transpose_B=True, clear_accum=True)
                            T.evaluate(
                                T.call_extern(
                                    "void", "sd_prediction", logits.access_ptr("w"), out.access_ptr("r"), bc.access_ptr("r"), base, rows, 1
                                )
                            )
                    T.gemm(a, reg, out, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void", "sd_prediction", paths.access_ptr("w"), out.access_ptr("r"), br.access_ptr("r"), base, rows, width
                        )
                    )

    return modes
