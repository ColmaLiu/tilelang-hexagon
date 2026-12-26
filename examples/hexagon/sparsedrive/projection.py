"""HMX projections with FP32 bias and optional skip connection."""

from pathlib import Path

from tilelang.hexagon import language as T

SOURCE = Path(__file__).with_name("linear.h").read_text()


def linear(k, workers):
    """Use prepared [padded outputs, k] half weights. Tile over rows and outputs."""
    if k not in (128, 256, 512, 1024, 2304) or workers not in (4, 6):
        raise ValueError("Unsupported projection")

    @T.prim_func
    def project(
        x: T.Tensor((1,), "float32"),
        w: T.Tensor((64, k), "float16"),
        bias: T.Tensor((64,), "float32"),
        skip: T.Tensor((1,), "float32"),
        y: T.Tensor((1,), "float32"),
        rows: T.int32,
        stride: T.int32,
        offset: T.int32,
        width: T.int32,
        n: T.int32,
        flags: T.int32,
        first: T.int32,
        count: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(SOURCE)
            act = T.alloc_shared((64, k), "float16")
            a = T.alloc_shared((64, k), "float16")
            wt = T.alloc_shared((64, k), "float16")
            b = T.alloc_shared((64, k), "float16")
            acc = T.alloc_shared((64, 64), "float32")
            for i in T.serial(T.ceildiv(count, workers)):
                t = first + i * workers + worker
                base = t // T.ceildiv(n, 64) * 64
                col = t % T.ceildiv(n, 64) * 64
                if t < first + count:
                    T.evaluate(
                        T.call_extern(
                            "void", "sd_input", act.access_ptr("w"), x.access_ptr("r"), base, rows, stride, offset, width, k, flags
                        )
                    )
                    T.copy(act, a)
                    T.evaluate(T.call_extern("void", "sd_weight", wt.access_ptr("w"), w.access_ptr("r"), col, k))
                    T.copy(wt, b)
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_output",
                            y.access_ptr("w"),
                            acc.access_ptr("r"),
                            bias.access_ptr("r"),
                            skip.access_ptr("r"),
                            base,
                            col,
                            rows,
                            n,
                            flags,
                        )
                    )

    return project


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
            tmp = T.alloc_shared((57600,), "float32")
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
                    tmp.access_ptr("w"),
                )
            )

    return transform
