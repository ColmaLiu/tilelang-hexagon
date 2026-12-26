"""Spatially binned SparseDrive sampling on Hexagon."""

from pathlib import Path

from tilelang.hexagon import language as T

SOURCE = Path(__file__).with_suffix(".h").read_text()


def patch_sampler(rows=900, workers=4):
    """Sample a DMA-only feature arena. Process [first, first + count)."""
    if rows not in (900, 100) or workers not in (4, 6):
        raise ValueError("Expected box or line queries on four or six workers")
    p = 13 if rows == 900 else 300
    n = rows * p
    height = 5
    width = 12

    @T.prim_func
    def sample(
        image: T.Tensor((89760, 256), "float16"),
        xyz: T.Tensor((rows, p, 3), "float32"),
        weight: T.Tensor((rows, p, 6, 4, 8), "float32"),
        proj: T.Tensor((6, 4, 4), "float32"),
        out: T.Tensor((rows, 256), "float32"),
        first: T.int32,
        count: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(SOURCE)
            T.annotate_dma_only(image)
            partial = T.alloc_global((workers, rows, 256), "float32", scope="global.vtcm")
            points = T.alloc_global((6, n * 3 + 1), "int32", scope="global.vtcm")
            taps = T.alloc_shared((n * 4,), "int32")
            jobs = T.alloc_shared((1024,), "int32")
            tile = T.alloc_shared((2, height, width, 256), "float16")
            T.evaluate(
                T.call_extern(
                    "void",
                    "sd_visible",
                    points.access_ptr("w"),
                    xyz.access_ptr("r"),
                    proj.access_ptr("r"),
                    first,
                    count,
                    p,
                    n,
                    worker,
                    workers,
                )
            )
            T.evaluate(T.call_extern("void", "sd_init", T.address_of(partial[worker, 0, 0]), count))
            T.sync_grid()
            for t in T.serial(24 // workers):
                cam = T.if_then_else(workers == 4, t, (t + worker) % 6)
                level = T.if_then_else(workers == 4, (t + worker) % 4, t)
                T.evaluate(
                    T.call_extern(
                        "void", "sd_partition", jobs.access_ptr("w"), taps.access_ptr("w"), T.address_of(points[cam, 0]), cam, level, p
                    )
                )
                for i in T.serial(jobs[0] + 1):
                    if i < jobs[0]:
                        for j in T.serial(height):
                            at = T.max(0, T.min(89760 - width, jobs[i * 2 + 2] + j * (176 >> level)))
                            T.dma_copy(image[at : at + width, :], tile[i % 2, j, :, :])
                    if i < jobs[0]:
                        T.dma_wait(height)
                    else:
                        T.dma_wait()
                    if i > 0:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "sd_apply",
                                T.address_of(partial[worker, 0, 0]),
                                T.address_of(tile[(i - 1) % 2, 0, 0, 0]),
                                taps.access_ptr("r"),
                                weight.access_ptr("r"),
                                jobs[(i - 1) * 2 + 3],
                                cam,
                                level,
                                first,
                                p,
                            )
                        )
            T.sync_grid()
            T.evaluate(
                T.call_extern("void", "sd_combine", out.access_ptr("w"), partial.access_ptr("r"), first, count, rows, worker, workers)
            )

    return sample
