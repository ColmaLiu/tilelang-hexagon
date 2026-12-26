"""Compose geometry projections and their row operations in local memory."""

from pathlib import Path

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_output_layout, make_hmx_weight_layout


def read(*names):
    return "".join(Path(__file__).with_name(name + ".h").read_text() for name in names)


SOURCE = read("center", "dense", "ffn", "heads", "perception", "geometry")


def embed_rows(stride, workers):
    if stride not in (16, 40):
        raise ValueError("Expected cameras or line anchors")

    @T.prim_func
    def embed(
        y: T.Tensor((1,), "float32"),
        x: T.Tensor((1,), "float32"),
        w0: T.Tensor((256 * 128,), "float16"),
        w1: T.Tensor((256 * 256,), "float16"),
        params: T.Tensor((6, 256), "float32"),
        rows: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(SOURCE)
            T.annotate_dma_only(w0, w1)
            t0 = T.alloc_global((256 * 128,), "float16", scope="global.vtcm")
            t1 = T.alloc_global((256 * 256,), "float16", scope="global.vtcm")
            b0 = T.make_tensor_from_addr(T.address_of(t0[0]), (256, 128), "float16", storage_scope="shared.dyn")
            b1 = T.make_tensor_from_addr(T.address_of(t1[0]), (256, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((64, 128), "float16")
            scales = T.alloc_shared((64 if stride == 40 else 1, 32), "float32")
            z = T.alloc_shared((64, 256), "float16")
            c = T.alloc_shared((64, 256), "float16")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_activation_layout(z),
                    c: make_hmx_output_layout(c),
                    b0: make_hmx_weight_layout(b0, True),
                    b1: make_hmx_weight_layout(b1, True),
                }
            )
            if worker == 0:
                T.dma_copy(w0, t0)
            if worker == 1:
                T.dma_copy(w1, t1)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, workers * 64)):
                base = (i * workers + worker) * 64
                if base < rows:
                    T.evaluate(
                        T.call_extern(
                            "void", f"sd_embed_rows<{stride}>", a.access_ptr("w"), scales.access_ptr("w"), x.access_ptr("r"), base, rows
                        )
                    )
                    T.gemm(a, b0, c, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            f"sd_embed_layer<{stride}>",
                            z.access_ptr("w"),
                            y.access_ptr("w"),
                            c.access_ptr("r"),
                            scales.access_ptr("r"),
                            params.access_ptr("r"),
                            base,
                            rows,
                            0,
                        )
                    )
                    T.gemm(z, b1, c, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            f"sd_embed_layer<{stride}>",
                            z.access_ptr("w"),
                            y.access_ptr("w"),
                            c.access_ptr("r"),
                            scales.access_ptr("r"),
                            params.access_ptr("r"),
                            base,
                            rows,
                            1,
                        )
                    )

    return embed


def point_projection(rows, workers):
    if rows not in (900, 100):
        raise ValueError("Expected boxes or map lines")
    p, n = (13, 64) if rows == 900 else (300, 640)

    @T.prim_func
    def points(
        out: T.Tensor((rows, p * 3), "float32"),
        x: T.Tensor((rows, 256), "float32"),
        w: T.Tensor((n * 256,), "float16"),
        bias: T.Tensor((n,), "float32"),
        anchor: T.Tensor((1,), "float32"),
        prior: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(SOURCE)
            T.annotate_dma_only(w)
            panel = T.alloc_global((n * 256,), "float16", scope="global.vtcm")
            b = T.make_tensor_from_addr(T.address_of(panel[0]), (n, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((64, 256), "float16")
            c = T.alloc_shared((64, n), "float32")
            T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hmx_weight_layout(b, True)})
            if worker == 0:
                T.dma_copy(w, panel)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, workers * 64)):
                r = (i * workers + worker) * 64
                if r < rows:
                    T.evaluate(T.call_extern("void", "sd_load<256>", a.access_ptr("w"), x.access_ptr("r"), r, rows, 64))
                    T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            f"sd_project_points<{p}>",
                            out.access_ptr("w"),
                            c.access_ptr("rw"),
                            anchor.access_ptr("r"),
                            prior.access_ptr("r"),
                            bias.access_ptr("r"),
                            r,
                            rows,
                        )
                    )

    return points
