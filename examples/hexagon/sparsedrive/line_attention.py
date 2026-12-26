"""Map attention keeps each head's complete 128-row padded matrix in VTCM."""

from pathlib import Path
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout, make_hmx_output_layout
from .dense import SOURCE


def line_attention(workers):
    source = SOURCE + Path(__file__).with_name("attention_rows.h").read_text() + Path(__file__).with_suffix(".h").read_text()

    @T.prim_func
    def attend_lines(
        out: T.Tensor((100, 256), "float32"),
        x: T.Tensor((100, 256), "float32"),
        pos: T.Tensor((100, 256), "float32"),
        key: T.Tensor((1,), "float32"),
        kp: T.Tensor((1,), "float32"),
        weight: T.Tensor((4 * 256 * 256,), "float16"),
        bias: T.Tensor((4, 256), "float32"),
        mask: T.Tensor((128,), "float32"),
        keys: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(source)
            T.annotate_dma_only(weight)
            panels = T.alloc_global((4 * 256 * 256,), "float16", scope="global.vtcm")
            features = T.alloc_global((3 * 128 * 256,), "float16", scope="global.vtcm")
            merged = T.alloc_global((128 * 256,), "float16", scope="global.vtcm")
            aq = T.make_tensor_from_addr(T.address_of(features[0]), (128, 256), "float16", storage_scope="shared.dyn")
            ak = T.make_tensor_from_addr(T.address_of(features[128 * 256]), (128, 256), "float16", storage_scope="shared.dyn")
            av = T.make_tensor_from_addr(T.address_of(features[2 * 128 * 256]), (128, 256), "float16", storage_scope="shared.dyn")
            mix = T.make_tensor_from_addr(T.address_of(merged[0]), (128, 256), "float16", storage_scope="shared.dyn")
            wo = T.make_tensor_from_addr(T.address_of(panels[3 * 256 * 256]), (256, 256), "float16", storage_scope="shared.dyn")
            t = T.alloc_shared((128, 32), "float32")
            raw = T.alloc_shared((128, 32), "float16")
            q = T.alloc_shared((128, 32), "float16")
            k = T.alloc_shared((128, 32), "float16")
            v = T.alloc_shared((128, 32), "float16")
            scores = T.alloc_shared((128, 128), "float16")
            scratch = T.alloc_shared((2, 128), "float32")
            inv = T.alloc_shared((128,), "float32")
            result = T.alloc_shared((128, 256), "float16")
            T.annotate_layout(
                {
                    aq: make_hmx_activation_layout(aq),
                    ak: make_hmx_activation_layout(ak),
                    av: make_hmx_activation_layout(av),
                    scores: make_hmx_output_layout(scores),
                    mix: make_hmx_activation_layout(mix),
                    wo: make_hmx_weight_layout(wo, True),
                    result: make_hmx_output_layout(result),
                }
            )
            if worker == 3:
                T.dma_copy(weight, panels)
            T.evaluate(
                T.call_extern(
                    "void",
                    "sd_line_input",
                    features.access_ptr("w"),
                    x.access_ptr("r"),
                    pos.access_ptr("r"),
                    key.access_ptr("r"),
                    kp.access_ptr("r"),
                    keys,
                    worker,
                )
            )
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(8, workers)):
                h = i * workers + worker
                if h < 8:
                    wq = T.make_tensor_from_addr(T.address_of(panels[h * 8192]), (32, 256), "float16", storage_scope="shared.dyn")
                    wk = T.make_tensor_from_addr(T.address_of(panels[(h + 8) * 8192]), (32, 256), "float16", storage_scope="shared.dyn")
                    wv = T.make_tensor_from_addr(T.address_of(panels[(h + 16) * 8192]), (32, 256), "float16", storage_scope="shared.dyn")
                    T.annotate_layout(
                        {wq: make_hmx_weight_layout(wq, True), wk: make_hmx_weight_layout(wk, True), wv: make_hmx_weight_layout(wv, True)}
                    )
                    T.gemm(aq, wq, t, transpose_B=True, clear_accum=True)
                    T.evaluate(T.call_extern("void", "sd_line_narrow", raw.access_ptr("w"), t.access_ptr("r"), T.address_of(bias[0, 0]), h))
                    T.copy(raw, q)
                    T.gemm(ak, wk, t, transpose_B=True, clear_accum=True)
                    T.evaluate(T.call_extern("void", "sd_line_narrow", raw.access_ptr("w"), t.access_ptr("r"), T.address_of(bias[1, 0]), h))
                    T.copy(raw, k)
                    T.gemm(av, wv, t, transpose_B=True, clear_accum=True)
                    T.evaluate(T.call_extern("void", "sd_line_narrow", raw.access_ptr("w"), t.access_ptr("r"), T.address_of(bias[2, 0]), h))
                    T.copy(raw, v)
                    T.gemm(q, k, scores, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_attention_rows<128,128,32>",
                            scores.access_ptr("rw"),
                            mask.access_ptr("r"),
                            inv.access_ptr("w"),
                            scratch.access_ptr("w"),
                        )
                    )
                    T.gemm(scores, v, t, clear_accum=True)
                    T.evaluate(T.call_extern("void", "sd_line_merge", merged.access_ptr("w"), t.access_ptr("r"), inv.access_ptr("r"), h))
            T.sync_grid()
            if worker == 0:
                T.gemm(mix, wo, result, transpose_B=True, clear_accum=True)
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_store<256>",
                        out.access_ptr("w"),
                        result.access_ptr("r"),
                        T.address_of(bias[3, 0]),
                        x.access_ptr("r"),
                        0,
                        100,
                        128,
                        2,
                        256,
                        0,
                    )
                )

    return attend_lines
