"""Projections with prepacked, read-only weight tiles shared by all workers."""

from pathlib import Path

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

SOURCE = Path(__file__).with_name("dense.h").read_text()


def tiles(weight):
    n, k = weight.shape
    if n % 32 or k % 32 or weight.dtype != np.float16:
        raise ValueError("Expected half precision tiles")
    return np.ascontiguousarray(weight.reshape(n // 32, 32, k // 32, 16, 2).transpose(0, 2, 3, 1, 4)).reshape(n, k)


def camera_projection(queries, workers):
    if queries not in (900, 100):
        raise ValueError("Expected box or line queries")
    return dense(256, 416 if queries == 900 else 9600, workers, queries=queries)


def dense(k, n, workers, *, queries=0):
    m = 64
    width = 960 if n == 9600 else n
    if k % 32 or n % 32 or k * width > 1024 * 512:
        raise ValueError("Unsupported weight panel")

    if queries and (k != 256 or (queries, n) not in ((900, 416), (100, 9600))):
        raise ValueError("Invalid camera projection shape")
    reuse = queries and width < n and queries + 6 <= m * workers

    @T.macro
    def camera_tile(a, x, pos, cam, base):
        T.evaluate(
            T.call_extern(
                "void",
                f"sd_camera_input<{queries}>",
                a.access_ptr("w"),
                x.access_ptr("r"),
                pos.access_ptr("r"),
                cam.access_ptr("r"),
                base,
                m,
            )
        )

    @T.macro
    def run(x, w, bias, y, rows, pos, cam):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.import_source(SOURCE)
            T.annotate_dma_only(w)
            panel = T.alloc_global((width * k,), "float16", scope="global.vtcm")
            b = T.make_tensor_from_addr(T.address_of(panel[0]), (width, k), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((m, k), "float16")
            c = T.alloc_shared((m, width), "float16")
            T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hmx_weight_layout(b, True), c: make_hmx_output_layout(c)})
            # All map inputs fit in one tile per worker. Keep them across weight panels.
            if reuse:  # noqa: SIM102 - compile-time specialization before the worker guard
                if wk * m < rows:
                    camera_tile(a, x, pos, cam, wk * m)
            for j in T.serial(n // width):
                if wk == 0:
                    T.dma_copy(w[j * width * k : (j + 1) * width * k], panel)
                T.dma_wait()
                T.sync_grid()
                for i in T.serial(T.ceildiv(rows, m * workers)):
                    base = (i * workers + wk) * m
                    if base < rows:
                        if not reuse:
                            if queries:
                                camera_tile(a, x, pos, cam, base)
                            else:
                                T.evaluate(T.call_extern("void", f"sd_load<{k}>", a.access_ptr("w"), x.access_ptr("r"), base, rows, m))
                        T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                f"sd_store<{width}>",
                                y.access_ptr("w"),
                                c.access_ptr("r"),
                                bias.access_ptr("r"),
                                x.access_ptr("r"),
                                base,
                                rows,
                                m,
                                0,
                                n,
                                j * width,
                            )
                        )
                if width < n:
                    T.sync_grid()

    if queries:

        @T.prim_func
        def combined(
            x: T.Tensor((queries, 256), "float32"),
            w: T.Tensor((n * k,), "float16"),
            bias: T.Tensor((n,), "float32"),
            y: T.Tensor((queries + 6, n), "float32"),
            pos: T.Tensor((queries, 256), "float32"),
            cam: T.Tensor((6, 256), "float32"),
        ):
            run(x, w, bias, y, queries + 6, pos, cam)

        return combined

    @T.prim_func
    def packed(
        x: T.Tensor((1,), "float32"),
        w: T.Tensor((n * k,), "float16"),
        bias: T.Tensor((n,), "float32"),
        y: T.Tensor((1,), "float32"),
        rows: T.int32,
    ):
        run(x, w, bias, y, rows, x, x)

    return packed


def feed_forward_stage(k, workers, *, prefetch=False):
    """Process the FFN stripes, optionally starting the next box transfers."""
    m, h = 64, 2 * k

    @T.macro
    def stage(
        bx,
        first,
        y,
        x,
        res,
        gamma,
        beta,
        hidden,
        bias,
        output,
        out_bias,
        identity,
        id_bias,
        post_g,
        post_b,
        rows,
        proj,
        proj_b,
        weights=None,
        shared=None,
        last=None,
        heads=None,
    ):
        if k == 512:
            wp = T.alloc_global((256 * 256,), "float16", scope="global.vtcm")
            bp = T.make_tensor_from_addr(T.address_of(wp[0]), (256, 256), "float16", storage_scope="shared.dyn")
            sampled = T.alloc_shared((m, 256), "float16")
            T.annotate_layout({bp: make_hmx_weight_layout(bp, True), sampled: make_hmx_activation_layout(sampled)})
            if bx == 3:
                T.dma_copy(proj, wp)
        w0 = T.alloc_global((k * h,), "float16", scope="global.vtcm")
        w1 = T.alloc_global((h * 256,), "float16", scope="global.vtcm")
        w2 = T.alloc_global((k * 256,), "float16", scope="global.vtcm")
        b0 = T.make_tensor_from_addr(T.address_of(w0[0]), (h, k), "float16", storage_scope="shared.dyn")
        b1 = T.make_tensor_from_addr(T.address_of(w1[0]), (256, h), "float16", storage_scope="shared.dyn")
        b2 = T.make_tensor_from_addr(T.address_of(w2[0]), (256, k), "float16", storage_scope="shared.dyn")
        a = T.alloc_shared((m, k), "float16")
        z = T.alloc_shared((m, h), "float16")
        c = T.alloc_shared((m, 256), "float16")
        skip = T.alloc_shared((m, 256), "float16")
        T.annotate_layout(
            {
                b0: make_hmx_weight_layout(b0, True),
                b1: make_hmx_weight_layout(b1, True),
                b2: make_hmx_weight_layout(b2, True),
                a: make_hmx_activation_layout(a),
                z: make_hmx_activation_layout(z),
                c: make_hmx_output_layout(c),
                skip: make_hmx_output_layout(skip),
            }
        )
        if bx == 0:
            T.dma_copy(hidden, w0)
        if bx == 1:
            T.dma_copy(output, w1)
        if bx == 2:
            T.dma_copy(identity, w2)
        T.dma_wait()
        T.sync_grid()
        if prefetch:
            # The next box weights occupy separate global tiles. Leave
            # both copies outstanding through the feed-forward work.
            if bx == 0:
                T.dma_copy(weights, shared)
            if bx == 1:
                T.dma_copy(last, heads)
        for i in T.serial(T.ceildiv(rows - first, m * workers)):
            base = first + (i * workers + bx) * m
            if base < rows:
                if k == 512:
                    T.evaluate(T.call_extern("void", "sd_load<256>", sampled.access_ptr("w"), x.access_ptr("r"), base, rows, m))
                    T.gemm(sampled, bp, c, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_projected_ffn",
                            a.access_ptr("w"),
                            c.access_ptr("r"),
                            proj_b.access_ptr("r"),
                            res.access_ptr("r"),
                            gamma.access_ptr("r"),
                            beta.access_ptr("r"),
                            base,
                            rows,
                            m,
                        )
                    )
                else:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_ffn_inputs",
                            a.access_ptr("w"),
                            x.access_ptr("r"),
                            gamma.access_ptr("r"),
                            beta.access_ptr("r"),
                            base,
                            rows,
                            m,
                        )
                    )
                T.gemm(a, b0, z, transpose_B=True, clear_accum=True)
                T.evaluate(T.call_extern("void", f"sd_hidden<{h}>", z.access_ptr("rw"), bias.access_ptr("r"), m))
                T.gemm(a, b2, skip, transpose_B=True, clear_accum=True)
                T.gemm(z, b1, c, transpose_B=True, clear_accum=True)
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_residual",
                        y.access_ptr("w"),
                        c.access_ptr("r"),
                        skip.access_ptr("r"),
                        out_bias.access_ptr("r"),
                        id_bias.access_ptr("r"),
                        post_g.access_ptr("r"),
                        post_b.access_ptr("r"),
                        base,
                        rows,
                        m,
                    )
                )

    return stage


def feed_forward(k, workers):
    """Project the aggregate if present, normalize, then apply the MLP and skip branch."""
    if k not in (256, 512):
        raise ValueError("Expected a sparse head FFN")
    h = 2 * k
    source = Path(__file__).with_name("center.h").read_text() + SOURCE + Path(__file__).with_name("ffn.h").read_text()

    stage = feed_forward_stage(k, workers)
    if k == 512:

        @T.prim_func
        def projected(
            y: T.Tensor((1,), "float32"),
            x: T.Tensor((1,), "float32"),
            res: T.Tensor((1,), "float32"),
            gamma: T.Tensor((k,), "float32"),
            beta: T.Tensor((k,), "float32"),
            hidden: T.Tensor((k * h,), "float16"),
            bias: T.Tensor((h,), "float32"),
            output: T.Tensor((h * 256,), "float16"),
            out_bias: T.Tensor((256,), "float32"),
            identity: T.Tensor((k * 256,), "float16"),
            id_bias: T.Tensor((256,), "float32"),
            post_g: T.Tensor((256,), "float32"),
            post_b: T.Tensor((256,), "float32"),
            rows: T.int32,
            proj: T.Tensor((256 * 256,), "float16"),
            proj_b: T.Tensor((256,), "float32"),
        ):
            with T.Kernel(workers, num_workers=workers) as bx:
                T.import_source(source)
                T.annotate_dma_only(hidden, output, identity, proj)
                stage(bx, 0, y, x, res, gamma, beta, hidden, bias, output, out_bias, identity, id_bias, post_g, post_b, rows, proj, proj_b)

        return projected

    @T.prim_func
    def block(
        y: T.Tensor((1,), "float32"),
        x: T.Tensor((1,), "float32"),
        gamma: T.Tensor((k,), "float32"),
        beta: T.Tensor((k,), "float32"),
        hidden: T.Tensor((k * h,), "float16"),
        bias: T.Tensor((h,), "float32"),
        output: T.Tensor((h * 256,), "float16"),
        out_bias: T.Tensor((256,), "float32"),
        identity: T.Tensor((k * 256,), "float16"),
        id_bias: T.Tensor((256,), "float32"),
        post_g: T.Tensor((256,), "float32"),
        post_b: T.Tensor((256,), "float32"),
        first: T.int32,
        rows: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as bx:
            T.import_source(source)
            T.annotate_dma_only(hidden, output, identity)
            stage(
                bx, first, y, x, x, gamma, beta, hidden, bias, output, out_bias, identity, id_bias, post_g, post_b, rows, identity, id_bias
            )

    return block


def anchor_embedding(workers):
    """Encode center, size, orientation and velocity for the same rows in one launch."""
    if workers not in (4, 6):
        raise ValueError("Expected four or six workers")
    source = Path(__file__).with_name("center.h").read_text() + SOURCE + Path(__file__).with_name("ffn.h").read_text()
    m = 32

    @T.macro
    def field(x, out, w, params, scale, base, rows, start, size, width, offset):
        a = T.alloc_shared((m, width), "float16")
        z = T.alloc_shared((m, width), "float16")
        T.annotate_layout({a: make_hmx_activation_layout(a), z: make_hmx_output_layout(z)})
        T.evaluate(
            T.call_extern(
                "void", f"sd_anchor_input<{width}>", a.access_ptr("w"), scale.access_ptr("w"), x.access_ptr("r"), base, rows, m, start, size
            )
        )
        for layer in T.serial(4):
            b = T.make_tensor_from_addr(T.address_of(w[layer * width * width]), (width, width), "float16", storage_scope="shared.dyn")
            T.annotate_layout({b: make_hmx_weight_layout(b, True)})
            T.gemm(a, b, z, transpose_B=True, clear_accum=True)
            T.evaluate(
                T.call_extern(
                    "void",
                    f"sd_anchor_layer<{width},{offset},256>",
                    a.access_ptr("w"),
                    out.access_ptr("w"),
                    z.access_ptr("r"),
                    scale.access_ptr("r"),
                    params.access_ptr("r"),
                    base,
                    rows,
                    m,
                    layer,
                    layer == 3,
                )
            )

    @T.prim_func
    def embed(
        out: T.Tensor((1,), "float32"),
        x: T.Tensor((1,), "float32"),
        wp: T.Tensor((4 * 128 * 128,), "float16"),
        pp: T.Tensor((12, 128), "float32"),
        ws: T.Tensor((4 * 32 * 32,), "float16"),
        ps: T.Tensor((12, 32), "float32"),
        wy: T.Tensor((4 * 32 * 32,), "float16"),
        py: T.Tensor((12, 32), "float32"),
        wv: T.Tensor((4 * 64 * 64,), "float16"),
        pv: T.Tensor((12, 64), "float32"),
        rows: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.import_source(source)
            T.annotate_dma_only(wp, ws, wy, wv)
            pos = T.alloc_global((4 * 128 * 128,), "float16", scope="global.vtcm")
            size = T.alloc_global((4 * 32 * 32,), "float16", scope="global.vtcm")
            yaw = T.alloc_global((4 * 32 * 32,), "float16", scope="global.vtcm")
            vel = T.alloc_global((4 * 64 * 64,), "float16", scope="global.vtcm")
            scale = T.alloc_shared((m, 32), "float32")
            # Share the four independent transfers and one barrier across all fields.
            if wk == 0:
                T.dma_copy(wp, pos)
            if wk == 1:
                T.dma_copy(ws, size)
            if wk == 2:
                T.dma_copy(wy, yaw)
            if wk == 3:
                T.dma_copy(wv, vel)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, m * workers)):
                base = (i * workers + wk) * m
                if base < rows:
                    # Input fields occupy 3, 3, 2 and 3 floats in each box.
                    # Store directly into the disjoint channel ranges of the embedding.
                    field(x, out, pos, pp, scale, base, rows, 0, 3, 128, 0)
                    field(x, out, size, ps, scale, base, rows, 3, 3, 32, 128)
                    field(x, out, yaw, py, scale, base, rows, 6, 2, 32, 160)
                    field(x, out, vel, pv, scale, base, rows, 8, 3, 64, 192)

    return embed
