"""Feed head-major attention directly from tiled projections."""

from pathlib import Path

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

from .dense import SOURCE

IO = SOURCE + Path(__file__).with_name("attention_io.h").read_text()


def project_heads(workers):
    """Decoupled attention. On the first frame a temporal block uses the raw concatenation for V."""

    @T.prim_func
    def project(
        q: T.Tensor((1,), "float16"),
        k: T.Tensor((1,), "float16"),
        v: T.Tensor((1,), "float16"),
        x: T.Tensor((1,), "float32"),
        p: T.Tensor((1,), "float32"),
        key: T.Tensor((1,), "float32"),
        pos: T.Tensor((1,), "float32"),
        wq: T.Tensor((512 * 512,), "float16"),
        bq: T.Tensor((512,), "float32"),
        wk: T.Tensor((512 * 512,), "float16"),
        bk: T.Tensor((512,), "float32"),
        wv: T.Tensor((512 * 512,), "float16"),
        bv: T.Tensor((512,), "float32"),
        wp: T.Tensor((512 * 256,), "float16"),
        bp: T.Tensor((512,), "float32"),
        rows: T.int32,
        keys: T.int32,
        cold: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(IO)
            T.annotate_dma_only(wq, wk, wv, wp)
            tq = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tk = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tv = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tp = T.alloc_global((512 * 256,), "float16", scope="global.vtcm")
            mq = T.make_tensor_from_addr(T.address_of(tq[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mk = T.make_tensor_from_addr(T.address_of(tk[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mv = T.make_tensor_from_addr(T.address_of(tv[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mp = T.make_tensor_from_addr(T.address_of(tp[0]), (512, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((64, 512), "float16")
            feat = T.alloc_shared((64, 256), "float16")
            c = T.alloc_shared((64, 512), "float16")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    feat: make_hmx_activation_layout(feat),
                    c: make_hmx_output_layout(c),
                    mq: make_hmx_weight_layout(mq, True),
                    mk: make_hmx_weight_layout(mk, True),
                    mv: make_hmx_weight_layout(mv, True),
                    mp: make_hmx_weight_layout(mp, True),
                }
            )
            if worker == 0:
                T.dma_copy(wq, tq)
            if worker == 1:
                T.dma_copy(wk, tk)
            if worker == 2:
                T.dma_copy(wv, tv)
            if worker == 3:
                T.dma_copy(wp, tp)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, 64 * workers)):
                r = (i * workers + worker) * 64
                if r < rows:
                    T.evaluate(
                        T.call_extern("void", "sd_attention_input<false>", a.access_ptr("w"), x.access_ptr("r"), p.access_ptr("r"), r, rows)
                    )
                    T.gemm(a, mq, c, transpose_B=True, clear_accum=True)
                    T.evaluate(T.call_extern("void", "sd_heads", q.access_ptr("w"), c.access_ptr("r"), bq.access_ptr("r"), r, rows))
                if r < keys:
                    T.evaluate(
                        T.call_extern(
                            "void", "sd_attention_input<false>", a.access_ptr("w"), key.access_ptr("r"), pos.access_ptr("r"), r, keys
                        )
                    )
                    T.gemm(a, mk, c, transpose_B=True, clear_accum=True)
                    T.evaluate(T.call_extern("void", "sd_heads", k.access_ptr("w"), c.access_ptr("r"), bk.access_ptr("r"), r, keys))
                    if cold == 0:
                        T.evaluate(T.call_extern("void", "sd_load<256>", feat.access_ptr("w"), key.access_ptr("r"), r, keys, 64))
                        T.gemm(feat, mp, a, transpose_B=True, clear_accum=True)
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
                    T.gemm(a, mv, c, transpose_B=True, clear_accum=True)
                    T.evaluate(T.call_extern("void", "sd_heads", v.access_ptr("w"), c.access_ptr("r"), bv.access_ptr("r"), r, keys))

    return project


def merge_tiles(workers):
    return merge_heads(workers, packed=True)


def normalized_merge(workers):
    return merge_heads(workers, packed=True, normalize=True)


def merge_heads(workers, *, packed=False, normalize=False):
    params = 768 if normalize else 256
    source = IO
    if normalize:
        source += (
            Path(__file__).with_name("linear.h").read_text()
            + Path(__file__).with_name("ffn.h").read_text()
            + Path(__file__).with_name("normalize.h").read_text()
        )
    input_dtype = "float16" if packed else "float32"

    @T.prim_func
    def merge(
        out: T.Tensor((1,), "float32"),
        attended: T.Tensor((1,), input_dtype),
        x: T.Tensor((1,), "float32"),
        pos: T.Tensor((1,), "float32"),
        wo: T.Tensor((512 * 512,), "float16"),
        bo: T.Tensor((512,), "float32"),
        wa: T.Tensor((512 * 256,), "float16"),
        ba: T.Tensor((params,), "float32"),
        rows: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(source)
            T.annotate_dma_only(wo, wa)
            t0 = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            t1 = T.alloc_global((512 * 256,), "float16", scope="global.vtcm")
            mo = T.make_tensor_from_addr(T.address_of(t0[0]), (512, 512), "float16", storage_scope="shared.dyn")
            ma = T.make_tensor_from_addr(T.address_of(t1[0]), (256, 512), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((64, 512), "float16")
            z = T.alloc_shared((64, 512), "float16")
            c = T.alloc_shared((64, 256), "float16")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_activation_layout(z),
                    c: make_hmx_output_layout(c),
                    mo: make_hmx_weight_layout(mo, True),
                    ma: make_hmx_weight_layout(ma, True),
                }
            )
            if worker == 0:
                T.dma_copy(wo, t0)
            if worker == 1:
                T.dma_copy(wa, t1)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, 64 * workers)):
                r = (i * workers + worker) * 64
                if r < rows:
                    if packed:
                        T.evaluate(T.call_extern("void", "sd_copy_tiles", a.access_ptr("w"), attended.access_ptr("r"), r))
                    else:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_attention_input<true>",
                                a.access_ptr("w"),
                                attended.access_ptr("r"),
                                pos.access_ptr("r"),
                                r,
                                rows,
                            )
                        )
                    T.gemm(a, mo, z, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_attention_bias<true>",
                            z.access_ptr("rw"),
                            bo.access_ptr("r"),
                            x.access_ptr("r"),
                            pos.access_ptr("r"),
                            r,
                            rows,
                        )
                    )
                    T.gemm(z, ma, c, transpose_B=True, clear_accum=True)
                    if normalize:
                        T.evaluate(
                            T.call_extern(
                                "void", "sd_normalized_merge", out.access_ptr("w"), c.access_ptr("r"), ba.access_ptr("r"), r, rows
                            )
                        )
                    else:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_store<256>",
                                out.access_ptr("w"),
                                c.access_ptr("r"),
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

    return merge
