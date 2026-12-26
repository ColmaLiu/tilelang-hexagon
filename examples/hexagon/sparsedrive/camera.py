"""Separate the query and camera terms of the sampling logits."""

from pathlib import Path
from tilelang.hexagon import language as T

SOURCE = Path(__file__).with_name("camera.h").read_text()


def factors(rows, workers):
    @T.prim_func
    def combine(
        out: T.Tensor((rows + 6, 256), "float32"),
        x: T.Tensor((rows, 256), "float32"),
        pos: T.Tensor((rows, 256), "float32"),
        cam: T.Tensor((6, 256), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.import_source(SOURCE)
            T.evaluate(
                T.call_extern(
                    "void",
                    "sd_factors",
                    out.access_ptr("w"),
                    x.access_ptr("r"),
                    pos.access_ptr("r"),
                    cam.access_ptr("r"),
                    rows,
                    wk,
                    workers,
                )
            )

    return combine


def distribution(rows, workers):
    p = 13 if rows == 900 else 300

    @T.prim_func
    def softmax(
        out: T.Tensor((rows, p * 192), "float32"),
        logits: T.Tensor((rows + 6, p * 32), "float32"),
        bias: T.Tensor((p * 32,), "float32"),
        first: T.int32,
        count: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.import_source(SOURCE)
            tmp = T.alloc_shared((p * 192,), "float32")
            for i in T.serial(T.ceildiv(count, workers)):
                r = first + i * workers + wk
                if r < first + count:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_distribution",
                            T.address_of(out[r, 0]),
                            T.address_of(logits[r, 0]),
                            T.address_of(logits[rows, 0]),
                            bias.access_ptr("r"),
                            tmp.access_ptr("w"),
                            p,
                        )
                    )

    return softmax


def shared_distribution(rows, workers):
    """Evaluate the camera exponentials once per call for all query rows."""
    p = 13 if rows == 900 else 300
    src = Path(__file__).with_name("shared_camera.h").read_text()

    @T.prim_func
    def shared(
        out: T.Tensor((rows, p * 192), "float32"),
        logits: T.Tensor((rows + 6, p * 32), "float32"),
        bias: T.Tensor((p * 32,), "float32"),
        first: T.int32,
        count: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(src)
            table = T.alloc_global((p * 256,), "float32", scope="global.vtcm")
            scratch = T.alloc_shared((p * 32,), "float32")
            T.evaluate(
                T.call_extern(
                    "void",
                    "sd_camera_terms",
                    table.access_ptr("w"),
                    T.address_of(logits[rows, 0]),
                    bias.access_ptr("r"),
                    p,
                    worker,
                    workers,
                )
            )
            T.sync_grid()
            for i in T.serial(T.ceildiv(count, workers)):
                r = first + i * workers + worker
                if r < first + count:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_weight_row",
                            T.address_of(out[r, 0]),
                            T.address_of(logits[r, 0]),
                            table.access_ptr("r"),
                            scratch.access_ptr("w"),
                            p,
                        )
                    )

    return shared
