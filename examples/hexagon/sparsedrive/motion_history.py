"""Compact four-slot history and project only the keys used in attention."""

from pathlib import Path

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_output_layout, make_hmx_weight_layout

from .dense import SOURCE
from .projection import SOURCE as LINEAR

ROOT = Path(__file__).parent
HISTORY = LINEAR + SOURCE + "".join((ROOT / f"{name}.h").read_text() for name in ("ffn", "heads", "perception", "motion", "motion_history"))
# SdOrder starts with the past slot count, multi-slot row count and local row count.
PADDED = 928
# SdOrder stores the slot offsets after the 32-word header and row IDs.
BEGIN = 32 + PADDED
INDEX = 5504


def update_queue(workers):
    @T.prim_func
    def queue(
        tracks: T.Tensor((901, 4), "float32"),
        index: T.Tensor((INDEX,), "int32"),
        features: T.Tensor((3604, 256), "float32"),
        boxes: T.Tensor((3604, 11), "float32"),
        past: T.Tensor((2703, 11), "float32"),
        scores: T.Tensor((900, 10), "float32"),
        ids: T.Tensor((901,), "int32"),
        previous: T.Tensor((901, 4), "float32"),
        x: T.Tensor((901, 256), "float32"),
        now: T.Tensor((901, 11), "float32"),
        old_x: T.Tensor((3604, 256), "float32"),
        old_boxes: T.Tensor((3604, 11), "float32"),
        first: T.int32,
        stop: T.int32,
        pose: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.import_source(HISTORY)
            table = T.alloc_shared((2048,), "int32")
            if wk == 0:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_order",
                        index.access_ptr("w"),
                        tracks.access_ptr("w"),
                        scores.access_ptr("r"),
                        ids.access_ptr("r"),
                        previous.access_ptr("r"),
                        pose.access_ptr("r"),
                        table.access_ptr("w"),
                        first,
                        stop,
                    )
                )
            T.sync_grid()
            T.evaluate(
                T.call_extern(
                    "void",
                    "sd_queue",
                    features.access_ptr("w"),
                    boxes.access_ptr("w"),
                    past.access_ptr("w"),
                    tracks.access_ptr("r"),
                    index.access_ptr("r"),
                    x.access_ptr("r"),
                    now.access_ptr("r"),
                    old_x.access_ptr("r"),
                    old_boxes.access_ptr("r"),
                    pose.access_ptr("r"),
                    wk,
                    workers,
                )
            )

    return queue


def encode_past(width, workers):
    @T.prim_func
    def encode(
        out: T.Tensor((2703, 256), "float32"),
        x: T.Tensor((2703, 11), "float32"),
        weight: T.Tensor((4 * width * width,), "float16"),
        params: T.Tensor((12, width), "float32"),
        index: T.Tensor((INDEX,), "int32"),
        start: T.int32,
        size: T.int32,
        column: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.import_source(HISTORY)
            T.annotate_dma_only(weight)
            w = T.alloc_global((4 * width * width,), "float16", scope="global.vtcm")
            a = T.alloc_shared((64, width), "float16")
            z = T.alloc_shared((64, width), "float16")
            scale = T.alloc_shared((64, 32), "float32")
            tile = T.alloc_shared((64, width), "float32")
            T.annotate_layout({a: make_hmx_activation_layout(a), z: make_hmx_output_layout(z)})
            if wk == 0:
                T.dma_copy(weight, w)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(2703, 64 * workers)):
                base = (i * workers + wk) * 64
                if base < index[0]:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            f"sd_anchor_input<{width}>",
                            a.access_ptr("w"),
                            scale.access_ptr("w"),
                            x.access_ptr("r"),
                            base,
                            index[0],
                            64,
                            start,
                            size,
                        )
                    )
                    for layer in T.serial(4):
                        b = T.make_tensor_from_addr(
                            T.address_of(w[layer * width * width]), (width, width), "float16", storage_scope="shared.dyn"
                        )
                        T.annotate_layout({b: make_hmx_weight_layout(b, True)})
                        T.gemm(a, b, z, transpose_B=True, clear_accum=True)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                f"sd_anchor_layer<{width}>",
                                a.access_ptr("w"),
                                tile.access_ptr("w"),
                                z.access_ptr("r"),
                                scale.access_ptr("r"),
                                params.access_ptr("r"),
                                0,
                                64,
                                64,
                                layer,
                                layer == 3,
                            )
                        )
                    T.evaluate(
                        T.call_extern(
                            "void", f"sd_scatter_anchor<{width}>", out.access_ptr("w"), tile.access_ptr("r"), base, index[0], column
                        )
                    )

    return encode


def prepare_slots(workers):
    """One shared value projection, plus the inputs to the three distinct key projections."""

    @T.prim_func
    def prepare(
        values: T.Tensor((PADDED * 4, 512), "float16"),
        keys: T.Tensor((PADDED * 4, 512), "float16"),
        history: T.Tensor((3604, 256), "float32"),
        pos: T.Tensor((901, 256), "float32"),
        past: T.Tensor((2703, 256), "float32"),
        index: T.Tensor((INDEX,), "int32"),
        weight: T.Tensor((512 * 256,), "float16"),
        bias: T.Tensor((512,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.import_source(HISTORY)
            T.annotate_dma_only(weight)
            w = T.alloc_global((512 * 256,), "float16", scope="global.vtcm")
            b = T.make_tensor_from_addr(T.address_of(w[0]), (512, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((32, 256), "float16")
            z = T.alloc_shared((32, 512), "float16")
            T.annotate_layout({a: make_hmx_activation_layout(a), z: make_hmx_output_layout(z), b: make_hmx_weight_layout(b, True)})
            if wk == 0:
                T.dma_copy(weight, w)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(901, 32 * workers)):
                base = (i * workers + wk) * 32
                if base < index[2]:
                    count = index[BEGIN + T.min(base + 32, index[2])] - index[BEGIN + base]
                    for j in T.serial(4):
                        if j * 32 < count:
                            offset = base * 4 + j * 32
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_live",
                                    a.access_ptr("w"),
                                    T.address_of(keys[offset, 0]),
                                    history.access_ptr("r"),
                                    pos.access_ptr("r"),
                                    past.access_ptr("r"),
                                    index.access_ptr("r"),
                                    base,
                                    j,
                                    count,
                                    base < index[1],
                                )
                            )
                            T.gemm(a, b, z, transpose_B=True, clear_accum=True)
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_projected<false>",
                                    z.access_ptr("rw"),
                                    bias.access_ptr("r"),
                                    pos.access_ptr("r"),
                                    pos.access_ptr("r"),
                                    index.access_ptr("r"),
                                    base,
                                )
                            )
                            T.evaluate(T.call_extern("void", "sd_live_copy", T.address_of(values[offset, 0]), z.access_ptr("r")))

    return prepare


def attend_history(workers):
    @T.prim_func
    def temporal(
        y: T.Tensor((901, 256), "float32"),
        x: T.Tensor((901, 256), "float32"),
        pos: T.Tensor((901, 256), "float32"),
        values: T.Tensor((PADDED * 4, 512), "float16"),
        keys: T.Tensor((PADDED * 4, 512), "float16"),
        index: T.Tensor((INDEX,), "int32"),
        wq: T.Tensor((512 * 512,), "float16"),
        bq: T.Tensor((512,), "float32"),
        wk: T.Tensor((512 * 512,), "float16"),
        bk: T.Tensor((512,), "float32"),
        wv: T.Tensor((512 * 512,), "float16"),
        bv: T.Tensor((512,), "float32"),
        wo: T.Tensor((512 * 512,), "float16"),
        bo: T.Tensor((512,), "float32"),
        wa: T.Tensor((256 * 512,), "float16"),
        ba: T.Tensor((256,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(HISTORY)
            T.annotate_dma_only(wq, wk, wv, wo, wa)
            tq = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tk = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tv = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            to = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            ta = T.alloc_global((256 * 512,), "float16", scope="global.vtcm")
            mq = T.make_tensor_from_addr(T.address_of(tq[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mk = T.make_tensor_from_addr(T.address_of(tk[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mv = T.make_tensor_from_addr(T.address_of(tv[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mo = T.make_tensor_from_addr(T.address_of(to[0]), (512, 512), "float16", storage_scope="shared.dyn")
            ma = T.make_tensor_from_addr(T.address_of(ta[0]), (256, 512), "float16", storage_scope="shared.dyn")
            q = T.alloc_shared((32, 512), "float32")
            k = T.alloc_shared((128, 512), "float32")
            v = T.alloc_shared((128, 512), "float32")
            a = T.alloc_shared((32, 512), "float16")
            z = T.alloc_shared((32, 512), "float16")
            c = T.alloc_shared((32, 256), "float16")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_output_layout(z),
                    c: make_hmx_output_layout(c),
                    mq: make_hmx_weight_layout(mq, True),
                    mk: make_hmx_weight_layout(mk, True),
                    mv: make_hmx_weight_layout(mv, True),
                    mo: make_hmx_weight_layout(mo, True),
                    ma: make_hmx_weight_layout(ma, True),
                }
            )
            if worker == 0:
                T.dma_copy(wq, tq)
                T.dma_copy(wa, ta)
            if worker == 1:
                T.dma_copy(wk, tk)
            if worker == 2:
                T.dma_copy(wv, tv)
            if worker == 3:
                T.dma_copy(wo, to)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(901, 32 * workers)):
                base = (i * workers + worker) * 32
                if base < index[2]:
                    if base < index[1]:
                        T.evaluate(
                            T.call_extern(
                                "void", "sd_query", a.access_ptr("w"), x.access_ptr("r"), pos.access_ptr("r"), index.access_ptr("r"), base
                            )
                        )
                        T.gemm(a, mq, z, transpose_B=True, clear_accum=True)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_store<512>",
                                q.access_ptr("w"),
                                z.access_ptr("r"),
                                bq.access_ptr("r"),
                                x.access_ptr("r"),
                                0,
                                32,
                                32,
                                0,
                                512,
                                0,
                            )
                        )
                        count = index[BEGIN + T.min(base + 32, index[2])] - index[BEGIN + base]
                        for j in T.serial(4):
                            if j * 32 < count:
                                offset = base * 4 + j * 32
                                T.evaluate(T.call_extern("void", "sd_live_copy", a.access_ptr("w"), T.address_of(keys[offset, 0])))
                                T.gemm(a, mk, z, transpose_B=True, clear_accum=True)
                                T.evaluate(
                                    T.call_extern(
                                        "void",
                                        "sd_store<512>",
                                        k.access_ptr("w"),
                                        z.access_ptr("r"),
                                        bk.access_ptr("r"),
                                        x.access_ptr("r"),
                                        j * 32,
                                        128,
                                        32,
                                        0,
                                        512,
                                        0,
                                    )
                                )
                                T.evaluate(T.call_extern("void", "sd_live_copy", a.access_ptr("w"), T.address_of(values[offset, 0])))
                                T.gemm(a, mv, z, transpose_B=True, clear_accum=True)
                                T.evaluate(
                                    T.call_extern(
                                        "void",
                                        "sd_store<512>",
                                        v.access_ptr("w"),
                                        z.access_ptr("r"),
                                        bv.access_ptr("r"),
                                        x.access_ptr("r"),
                                        j * 32,
                                        128,
                                        32,
                                        0,
                                        512,
                                        0,
                                    )
                                )
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_reduce_slots",
                                q.access_ptr("rw"),
                                k.access_ptr("r"),
                                v.access_ptr("r"),
                                index.access_ptr("r"),
                                base,
                            )
                        )
                        T.evaluate(T.call_extern("void", "sd_load<512>", a.access_ptr("w"), q.access_ptr("r"), 0, 32, 32))
                    else:
                        T.evaluate(T.call_extern("void", "sd_live_copy", z.access_ptr("w"), T.address_of(values[base * 4, 0])))
                        T.gemm(z, mv, a, transpose_B=True, clear_accum=True)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_projected<false>",
                                a.access_ptr("rw"),
                                bv.access_ptr("r"),
                                x.access_ptr("r"),
                                pos.access_ptr("r"),
                                index.access_ptr("r"),
                                base,
                            )
                        )
                    T.gemm(a, mo, z, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_projected<true>",
                            z.access_ptr("rw"),
                            bo.access_ptr("r"),
                            x.access_ptr("r"),
                            pos.access_ptr("r"),
                            index.access_ptr("r"),
                            base,
                        )
                    )
                    T.gemm(z, ma, c, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void", "sd_restore", y.access_ptr("w"), c.access_ptr("r"), ba.access_ptr("r"), index.access_ptr("r"), base
                        )
                    )

    return temporal
