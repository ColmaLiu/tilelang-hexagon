"""Fused detection attention from feature and position rows to the next 256 channels."""

from pathlib import Path

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

from .dense import SOURCE


def detection_attention(keys, normalize, workers):
    """Project K and V once, then mix and merge one 64-query stripe per worker."""
    if keys not in (900, 600) or workers not in (4, 6):
        raise ValueError("Invalid detection attention geometry")
    if normalize and keys != 900:
        raise ValueError("Only self-attention includes normalization")
    rows = 900
    nk = (keys + 63) // 64 * 64
    root = Path(__file__).parent
    source = SOURCE + "".join((root / name).read_text() for name in ("attention_io.h", "attention_rows.h", "attention_fused.h"))
    params = 768 if normalize else 256
    if normalize:
        source += (root / "center.h").read_text() + (root / "ffn.h").read_text() + (root / "normalize.h").read_text()

    @T.prim_func
    def attend(
        out: T.Tensor((900, 256), "float32"),
        x: T.Tensor((rows, 256), "float32"),
        p: T.Tensor((rows, 256), "float32"),
        key: T.Tensor((keys, 256), "float32"),
        pos: T.Tensor((keys, 256), "float32"),
        wq: T.Tensor((512 * 512,), "float16"),
        bq: T.Tensor((512,), "float32"),
        wk: T.Tensor((512 * 512,), "float16"),
        bk: T.Tensor((512,), "float32"),
        wv: T.Tensor((512 * 512,), "float16"),
        bv: T.Tensor((512,), "float32"),
        wp: T.Tensor((512 * 256,), "float16"),
        bp: T.Tensor((512,), "float32"),
        wo: T.Tensor((512 * 512,), "float16"),
        bo: T.Tensor((512,), "float32"),
        wa: T.Tensor((512 * 256,), "float16"),
        ba: T.Tensor((params,), "float32"),
        mask: T.Tensor((nk,), "float32"),
        cold: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(source)
            T.annotate_dma_only(wq, wk, wv, wp, wo, wa)
            tq = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tk = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tv = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tp = T.alloc_global((512 * 256,), "float16", scope="global.vtcm")

            t0 = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            t1 = T.alloc_global((512 * 256,), "float16", scope="global.vtcm")

            kb = T.alloc_global((8 * nk * 64,), "float16", scope="global.vtcm")
            vb = T.alloc_global((8 * nk * 64,), "float16", scope="global.vtcm")
            a = T.alloc_shared((64, 512), "float16", align=2048)
            z = T.alloc_shared((64, 512), "float16", align=2048)
            f = T.alloc_shared((64, 256), "float16", align=2048)
            q = T.alloc_shared((64, 64), "float16", align=2048)
            scores = T.alloc_shared((64, nk), "float16")
            result = T.alloc_shared((64, 64), "float16", align=2048)
            config = T.alloc_shared((64,), "uint32", align=256)
            inv = T.alloc_shared((64, 32), "float32")
            T.annotate_layout({scores: make_hmx_activation_layout(scores), result: make_hmx_output_layout(result)})
            # Stage all six projections before the first grid barrier.
            if worker == 0:
                T.dma_copy(wk, tk)
            if worker == 1:
                T.dma_copy(wv, tv)
            if worker == 2:
                T.dma_copy(wp, tp)
            if worker == 3:
                T.dma_copy(wq, tq)
            if worker == 0:
                T.dma_copy(wo, t0)
            if worker == 1:
                T.dma_copy(wa, t1)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(keys, 64 * workers)):
                r = (i * workers + worker) * 64
                if r < keys:
                    T.evaluate(
                        T.call_extern("void", "sd_attention_input", a.access_ptr("w"), key.access_ptr("r"), pos.access_ptr("r"), r, keys)
                    )
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_attention_product<512,512>",
                            z.access_ptr("w"),
                            a.access_ptr("r"),
                            tk.access_ptr("r"),
                            config.access_ptr("w"),
                        )
                    )
                    T.evaluate(
                        T.call_extern("void", f"sd_attention_kv<{nk},true>", kb.access_ptr("w"), z.access_ptr("r"), bk.access_ptr("r"), r)
                    )
                    if cold == 0:
                        T.evaluate(T.call_extern("void", "sd_load<256>", f.access_ptr("w"), key.access_ptr("r"), r, keys, 64))
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_attention_product<512,256>",
                                a.access_ptr("w"),
                                f.access_ptr("r"),
                                tp.access_ptr("r"),
                                config.access_ptr("w"),
                            )
                        )
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_attention_bias<false>",
                                a.access_ptr("rw"),
                                bp.access_ptr("r"),
                                key.access_ptr("r"),
                                pos.access_ptr("r"),
                                r,
                                keys,
                            )
                        )
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_attention_product<512,512>",
                            z.access_ptr("w"),
                            a.access_ptr("r"),
                            tv.access_ptr("r"),
                            config.access_ptr("w"),
                        )
                    )
                    T.evaluate(
                        T.call_extern("void", f"sd_attention_kv<{nk},false>", vb.access_ptr("w"), z.access_ptr("r"), bv.access_ptr("r"), r)
                    )
            T.sync_grid()
            # All heads share K and V. A worker owns the complete output stripe.
            for i in T.serial(T.ceildiv(rows, 64 * workers)):
                r = (i * workers + worker) * 64
                if r < rows:
                    T.evaluate(
                        T.call_extern("void", "sd_attention_input", a.access_ptr("w"), x.access_ptr("r"), p.access_ptr("r"), r, rows)
                    )
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_attention_product<512,512>",
                            z.access_ptr("w"),
                            a.access_ptr("r"),
                            tq.access_ptr("r"),
                            config.access_ptr("w"),
                        )
                    )
                    for h in T.serial(8):
                        k = T.make_tensor_from_addr(T.address_of(kb[h * nk * 64]), (nk, 64), "float16", storage_scope="shared.dyn")
                        v = T.make_tensor_from_addr(T.address_of(vb[h * nk * 64]), (nk, 64), "float16", storage_scope="shared.dyn")
                        T.annotate_layout({v: make_hmx_weight_layout(v, False)})
                        T.evaluate(T.call_extern("void", "sd_attention_query", q.access_ptr("w"), z.access_ptr("r"), bq.access_ptr("r"), h))
                        T.evaluate(
                            T.call_extern(
                                "void",
                                f"sd_attention_product<{nk},64>",
                                scores.access_ptr("w"),
                                q.access_ptr("r"),
                                k.access_ptr("r"),
                                config.access_ptr("w"),
                            )
                        )
                        T.evaluate(
                            T.call_extern(
                                "void",
                                f"sd_attention_softmax<{nk}>",
                                scores.access_ptr("rw"),
                                mask.access_ptr("r"),
                                inv.access_ptr("w"),
                                T.min(rows - r, 64),
                            )
                        )
                        T.gemm(scores, v, result, clear_accum=True)
                        T.evaluate(
                            T.call_extern(
                                "void", "sd_attention_tiles", a.access_ptr("w"), result.access_ptr("r"), inv.access_ptr("r"), 0, h
                            )
                        )
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_attention_product<512,512>",
                            z.access_ptr("w"),
                            a.access_ptr("r"),
                            t0.access_ptr("r"),
                            config.access_ptr("w"),
                        )
                    )
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_attention_bias<true>",
                            z.access_ptr("rw"),
                            bo.access_ptr("r"),
                            x.access_ptr("r"),
                            p.access_ptr("r"),
                            r,
                            rows,
                        )
                    )
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_attention_product<256,512>",
                            f.access_ptr("w"),
                            z.access_ptr("r"),
                            t1.access_ptr("r"),
                            config.access_ptr("w"),
                        )
                    )
                    if normalize:
                        T.evaluate(
                            T.call_extern(
                                "void", "sd_normalized_merge", out.access_ptr("w"), f.access_ptr("r"), ba.access_ptr("r"), r, rows
                            )
                        )
                    else:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_store<256>",
                                out.access_ptr("w"),
                                f.access_ptr("r"),
                                ba.access_ptr("r"),
                                x.access_ptr("r"),
                                r,
                                rows,
                                64,
                                0,
                                256,
                                0,
                            )
                        )

    return attend
