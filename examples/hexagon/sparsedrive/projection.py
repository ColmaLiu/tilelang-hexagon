"""Row kernels shared by perception, motion and decoding."""

from pathlib import Path

from tilelang.hexagon import language as T

SOURCE = Path(__file__).with_name("center.h").read_text()


def rows_kernel(workers, custom=None):
    """Row operations on resident buffers. The scheduler supplies compact lengths."""
    src = SOURCE + Path(__file__).with_name("heads.h").read_text() + Path(__file__).with_name("perception.h").read_text()
    label = "sd_rows"
    if custom:
        label, extra = custom
        src += extra

    @T.prim_func
    def transform(
        y: T.Tensor((1,), "float32"),
        a: T.Tensor((1,), "float32"),
        b: T.Tensor((1,), "float32"),
        c: T.Tensor((1,), "float32"),
        d: T.Tensor((1,), "float32"),
        e: T.Tensor((1,), "float32"),
        op: T.int32,
        rows: T.int32,
        n: T.int32,
        k: T.int32,
        start: T.int32,
        count: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(src)
            T.evaluate(
                T.call_extern(
                    "void",
                    label,
                    y.access_ptr("w"),
                    a.access_ptr("r"),
                    b.access_ptr("r"),
                    c.access_ptr("r"),
                    d.access_ptr("r"),
                    e.access_ptr("r"),
                    op,
                    rows,
                    n,
                    k,
                    start,
                    count,
                    worker,
                    workers,
                )
            )

    return transform
