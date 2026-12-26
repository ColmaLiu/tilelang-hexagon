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
