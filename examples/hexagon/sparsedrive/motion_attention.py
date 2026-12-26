"""Project the selected objects or lanes once and keep all eight heads in VTCM."""

from pathlib import Path

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_output_layout, make_hmx_weight_layout

from .dense import SOURCE
from .projection import SOURCE as LINEAR

ROOT = Path(__file__).parent
ATTENTION = (
    LINEAR + SOURCE + (ROOT / "ffn.h").read_text() + (ROOT / "attention_rows.h").read_text() + (ROOT / "motion_attention.h").read_text()
)


def small_attention(objects, workers):
    d, rows = (64, 51) if objects else (32, 10)
    n = 8 * d
    skip = "false" if objects else "true"

    @T.prim_func
    def attend(
        y: T.Tensor((901, 256), "float32"),
        x: T.Tensor((901, 256), "float32"),
        pos: T.Tensor((901, 256), "float32"),
        key: T.Tensor((rows, 256), "float32"),
        kp: T.Tensor((rows, 256), "float32"),
        wq: T.Tensor((n * n,), "float16"),
        bq: T.Tensor((n,), "float32"),
        wk: T.Tensor((n * n,), "float16"),
        bk: T.Tensor((n,), "float32"),
        wv: T.Tensor((n * n,), "float16"),
        bv: T.Tensor((n,), "float32"),
        wo: T.Tensor((n * n,), "float16"),
        bo: T.Tensor((n,), "float32"),
        wp: T.Tensor((n * 256,), "float16"),
        bp: T.Tensor((n,), "float32"),
        wa: T.Tensor((256 * n,), "float16"),
        ba: T.Tensor((256,), "float32"),
        g: T.Tensor((256,), "float32"),
        b: T.Tensor((256,), "float32"),
        first: T.int32,
        stop: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(ATTENTION)
            T.annotate_dma_only(wq, wk, wv, wo, wp, wa)
            tq = T.alloc_global((n * n,), "float16", scope="global.vtcm")
            tk = T.alloc_global((n * n,), "float16", scope="global.vtcm")
            tv = T.alloc_global((n * n,), "float16", scope="global.vtcm")
            to = T.alloc_global((n * n,), "float16", scope="global.vtcm")
            tp = T.alloc_global((n * 256,), "float16", scope="global.vtcm")
            ta = T.alloc_global((256 * n,), "float16", scope="global.vtcm")
            mq = T.make_tensor_from_addr(T.address_of(tq[0]), (n, n), "float16", storage_scope="shared.dyn")
            mk = T.make_tensor_from_addr(T.address_of(tk[0]), (n, n), "float16", storage_scope="shared.dyn")
            mv = T.make_tensor_from_addr(T.address_of(tv[0]), (n, n), "float16", storage_scope="shared.dyn")
            mo = T.make_tensor_from_addr(T.address_of(to[0]), (n, n), "float16", storage_scope="shared.dyn")
            keys = T.alloc_global((8 * d * d,), "float16", scope="global.vtcm")
            values = T.alloc_global((8 * d * d,), "float16", scope="global.vtcm")
            k = T.alloc_shared((d, n), "float16")
            v = T.alloc_shared((d, n), "float16")
            raw = T.alloc_shared((d, 256), "float16")
            ar = T.alloc_shared((32 * n,), "float16")
            zr = T.alloc_shared((32 * n,), "float16")
            a = T.make_tensor_from_addr(T.address_of(ar[0]), (32, n), "float16", storage_scope="shared.dyn")
            z = T.make_tensor_from_addr(T.address_of(zr[0]), (32, n), "float16", storage_scope="shared.dyn")
            scores = T.alloc_shared((32, d), "float16")
            T.annotate_layout(
                {
                    mq: make_hmx_weight_layout(mq, True),
                    mk: make_hmx_weight_layout(mk, True),
                    mv: make_hmx_weight_layout(mv, True),
                    mo: make_hmx_weight_layout(mo, True),
                    k: make_hmx_activation_layout(k),
                    v: make_hmx_output_layout(v),
                    raw: make_hmx_activation_layout(raw),
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_output_layout(z),
                    scores: make_hmx_output_layout(scores),
                }
            )
            if worker == 0:
                T.dma_copy(wk, tk)
                if objects:
                    T.dma_copy(wa, ta)
            if worker == 1:
                if objects:
                    T.dma_copy(wp, tp)
                T.dma_copy(wv, tv)
            if worker == 2:
                T.dma_copy(wq, tq)
            if worker == 3:
                T.dma_copy(wo, to)
            T.dma_wait()
            if worker == 0:
                T.evaluate(
                    T.call_extern("void", f"sd_motion_input<{n}>", k.access_ptr("w"), key.access_ptr("r"), kp.access_ptr("r"), 0, rows, d)
                )
                T.gemm(k, mk, v, transpose_B=True, clear_accum=True)
                T.evaluate(
                    T.call_extern(
                        "void",
                        f"sd_motion_bias<{n},false>",
                        v.access_ptr("rw"),
                        bk.access_ptr("r"),
                        x.access_ptr("r"),
                        pos.access_ptr("r"),
                        0,
                        d,
                    )
                )
                T.evaluate(T.call_extern("void", f"sd_motion_heads<{d},true>", keys.access_ptr("w"), v.access_ptr("r")))
            if worker == 1:
                T.evaluate(T.call_extern("void", "sd_load<256>", raw.access_ptr("w"), key.access_ptr("r"), 0, rows, d))
                if objects:
                    mp = T.make_tensor_from_addr(T.address_of(tp[0]), (n, 256), "float16", storage_scope="shared.dyn")
                    T.annotate_layout({mp: make_hmx_weight_layout(mp, True)})
                    T.gemm(raw, mp, k, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_motion_bias<512,false>",
                            k.access_ptr("rw"),
                            bp.access_ptr("r"),
                            x.access_ptr("r"),
                            pos.access_ptr("r"),
                            0,
                            d,
                        )
                    )
                    T.gemm(k, mv, v, transpose_B=True, clear_accum=True)
                else:
                    T.gemm(raw, mv, v, transpose_B=True, clear_accum=True)
                T.evaluate(
                    T.call_extern(
                        "void",
                        f"sd_motion_bias<{n},false>",
                        v.access_ptr("rw"),
                        bv.access_ptr("r"),
                        x.access_ptr("r"),
                        pos.access_ptr("r"),
                        0,
                        d,
                    )
                )
                T.evaluate(T.call_extern("void", f"sd_motion_heads<{d},false>", values.access_ptr("w"), v.access_ptr("r")))
            T.sync_grid()
            for i in T.serial(T.ceildiv(stop - first, 32 * workers)):
                base = first + (i * workers + worker) * 32
                if base < stop:
                    T.evaluate(
                        T.call_extern(
                            "void", f"sd_motion_input<{n}>", a.access_ptr("w"), x.access_ptr("r"), pos.access_ptr("r"), base, stop, 32
                        )
                    )
                    T.gemm(a, mq, z, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            f"sd_motion_bias<{n},false>",
                            z.access_ptr("rw"),
                            bq.access_ptr("r"),
                            x.access_ptr("r"),
                            pos.access_ptr("r"),
                            base,
                            32,
                        )
                    )
                    for h in T.serial(8):
                        qh = T.make_tensor_from_addr(T.address_of(zr[h * 32 * d]), (32, d), "float16", storage_scope="shared.dyn")
                        kh = T.make_tensor_from_addr(T.address_of(keys[h * d * d]), (d, d), "float16", storage_scope="shared.dyn")
                        vh = T.make_tensor_from_addr(T.address_of(values[h * d * d]), (d, d), "float16", storage_scope="shared.dyn")
                        out = T.make_tensor_from_addr(T.address_of(ar[h * 32 * d]), (32, d), "float16", storage_scope="shared.dyn")
                        T.annotate_layout(
                            {
                                qh: make_hmx_activation_layout(qh),
                                kh: make_hmx_weight_layout(kh, False),
                                vh: make_hmx_weight_layout(vh, False),
                                out: make_hmx_output_layout(out),
                            }
                        )
                        T.gemm(qh, kh, scores, clear_accum=True)
                        T.evaluate(T.call_extern("void", f"sd_motion_softmax<{d}>", scores.access_ptr("rw")))
                        T.gemm(scores, vh, out, clear_accum=True)
                    T.gemm(a, mo, z, transpose_B=True, clear_accum=True)
                    if objects:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_motion_bias<512,true>",
                                z.access_ptr("rw"),
                                bo.access_ptr("r"),
                                x.access_ptr("r"),
                                pos.access_ptr("r"),
                                base,
                                32,
                            )
                        )
                        ma = T.make_tensor_from_addr(T.address_of(ta[0]), (256, n), "float16", storage_scope="shared.dyn")
                        T.annotate_layout({ma: make_hmx_weight_layout(ma, True)})
                        end = T.alloc_shared((32, 256), "float16")
                        T.annotate_layout({end: make_hmx_output_layout(end)})
                        T.gemm(z, ma, end, transpose_B=True, clear_accum=True)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                f"sd_motion_output<{skip}>",
                                y.access_ptr("w"),
                                end.access_ptr("r"),
                                ba.access_ptr("r"),
                                x.access_ptr("r"),
                                g.access_ptr("r"),
                                b.access_ptr("r"),
                                base,
                            )
                        )
                    else:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                f"sd_motion_output<{skip}>",
                                y.access_ptr("w"),
                                z.access_ptr("r"),
                                bo.access_ptr("r"),
                                x.access_ptr("r"),
                                g.access_ptr("r"),
                                b.access_ptr("r"),
                                base,
                            )
                        )

    return attend
