"""Spatially binned SparseDrive sampling on Hexagon."""

from pathlib import Path

from tilelang.hexagon import language as T

SOURCE = Path(__file__).with_suffix(".h").read_text()


def patch_sampler(rows=900, workers=4, *, byte=False, fused=False):
    """Sample rows [first, first + count) from an aligned DMA-only pyramid.

    The packed image uses six consecutive P2..P5 pyramids, 256 channels per
    pixel. Points, probabilities, projection and output are float32. Pass
    probabilities before masking invalid views. With byte=True, append a
    float32 (2, 4) tensor of scales and integer zero points in level order.
    With fused=True, replace probabilities by FP32 logits for the
    queries followed by the six cameras, and append their FP32 bias
    after count, before the optional quantization buffer.
    The image must be visible in DDR before invoking this kernel.
    """
    if rows not in (900, 100) or workers not in (4, 6):
        raise ValueError("Expected box or line queries on four or six workers")
    p = 13 if rows == 900 else 300
    # Reserve every point for every camera, even if all views overlap.
    n = (rows * p + 31) // 32 * 32
    height = 5
    width = 12

    # Bound the private record array on six workers. A very dense
    # camera drains in batches of whole vectors, with no visibility cap.
    block = n if workers == 4 else ((n + 63) // 64) * 32
    # Each vector holds the 32 weights of two points. Reserve 25%
    # over the point count for overlapping cameras on the ordinary path.
    pairs = (rows + 6) * ((p + 1) // 2) if fused else n * 20 // 32
    dtype = "uint8" if byte else "float16"

    @T.macro
    def run(image, xyz, weight, proj, out, first, count, quant, bias):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(SOURCE)
            T.annotate_dma_only(image)
            partial = T.alloc_global((workers, rows, 256), "float32", scope="global.vtcm")
            points = T.alloc_global((6, n * 3 + 32), "int32", scope="global.vtcm")
            packed = T.alloc_global((pairs, 32), "int32", scope="global.vtcm")
            taps = T.alloc_shared((block * 4,), "int32")
            jobs = T.alloc_shared((1024,), "int32")
            tile = T.alloc_shared((2, height, width, 256), dtype)
            if fused:
                # Before projection these buffers hold the camera table
                # (p*8 vectors) and a single query's p vectors per worker.
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_camera_table",
                        points.access_ptr("w"),
                        weight.access_ptr("r"),
                        bias.access_ptr("r"),
                        rows,
                        p,
                        worker,
                        workers,
                    )
                )
                T.sync_grid()
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_factors_for_samples",
                        packed.access_ptr("w"),
                        points.access_ptr("r"),
                        taps.access_ptr("w"),
                        weight.access_ptr("r"),
                        first,
                        count,
                        p,
                        worker,
                        workers,
                    )
                )
                T.sync_grid()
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
            if not fused:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_stage",
                        packed.access_ptr("w"),
                        points.access_ptr("rw"),
                        weight.access_ptr("r"),
                        n,
                        pairs,
                        first,
                        p,
                        worker,
                        workers,
                    )
                )
                T.sync_grid()
            T.evaluate(T.call_extern("void", "sd_assign", jobs.access_ptr("w"), points.access_ptr("r"), n, worker, workers))
            for t in T.serial(jobs[1023]):
                cam = jobs[960 + t * 2]
                level = jobs[961 + t * 2]
                for part in T.serial(T.ceildiv(points[cam, 0], block)):
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "sd_partition",
                            jobs.access_ptr("w"),
                            taps.access_ptr("w"),
                            T.address_of(points[cam, 0]),
                            cam,
                            level,
                            part * block,
                            block,
                        )
                    )
                    # Each 11 x 4 bin owns a 12 x 5 patch including its halo.
                    # Start the next five row transfers before using this patch.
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
                            if byte:
                                expanded = T.alloc_shared((height, width, 256), "float16")
                                T.evaluate(
                                    T.call_extern(
                                        "void",
                                        "sd_expand",
                                        expanded.access_ptr("w"),
                                        T.address_of(tile[(i - 1) % 2, 0, 0, 0]),
                                        quant.access_ptr("r"),
                                        level,
                                    )
                                )
                                T.evaluate(
                                    T.call_extern(
                                        "void",
                                        "sd_apply",
                                        T.address_of(partial[worker, 0, 0]),
                                        expanded.access_ptr("r"),
                                        taps.access_ptr("r"),
                                        weight.access_ptr("r"),
                                        jobs[(i - 1) * 2 + 3],
                                        cam,
                                        level,
                                        first,
                                        p,
                                        packed.access_ptr("r"),
                                        T.if_then_else(fused, -1, points[cam, 1]),
                                        part * block,
                                        1 if fused else 0,
                                    )
                                )
                            else:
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
                                        packed.access_ptr("r"),
                                        T.if_then_else(fused, -1, points[cam, 1]),
                                        part * block,
                                        1 if fused else 0,
                                    )
                                )
            T.sync_grid()
            T.evaluate(
                T.call_extern(
                    "void",
                    "sd_combine",
                    out.access_ptr("w"),
                    partial.access_ptr("r"),
                    first,
                    count,
                    rows,
                    worker,
                    workers,
                    1 if fused else 0,
                )
            )

    if fused and byte:

        @T.prim_func
        def bytes_with_logits(
            image: T.Tensor((89760, 256), "uint8"),
            xyz: T.Tensor((rows, p, 3), "float32"),
            logits: T.Tensor((rows + 6, p * 32), "float32"),
            proj: T.Tensor((6, 4, 4), "float32"),
            out: T.Tensor((rows, 256), "float32"),
            first: T.int32,
            count: T.int32,
            bias: T.Tensor((p * 32,), "float32"),
            quant: T.Tensor((2, 4), "float32"),
        ):
            run(image, xyz, logits, proj, out, first, count, quant, bias)

        return bytes_with_logits

    if fused:

        @T.prim_func
        def with_logits(
            image: T.Tensor((89760, 256), "float16"),
            xyz: T.Tensor((rows, p, 3), "float32"),
            logits: T.Tensor((rows + 6, p * 32), "float32"),
            proj: T.Tensor((6, 4, 4), "float32"),
            out: T.Tensor((rows, 256), "float32"),
            first: T.int32,
            count: T.int32,
            bias: T.Tensor((p * 32,), "float32"),
        ):
            run(image, xyz, logits, proj, out, first, count, proj, bias)

        return with_logits

    if byte:

        @T.prim_func
        def sample_bytes(
            image: T.Tensor((89760, 256), "uint8"),
            xyz: T.Tensor((rows, p, 3), "float32"),
            weight: T.Tensor((rows, p, 6, 4, 8), "float32"),
            proj: T.Tensor((6, 4, 4), "float32"),
            out: T.Tensor((rows, 256), "float32"),
            first: T.int32,
            count: T.int32,
            quant: T.Tensor((2, 4), "float32"),
        ):
            run(image, xyz, weight, proj, out, first, count, quant, proj)

        return sample_bytes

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
        run(image, xyz, weight, proj, out, first, count, proj, proj)

    return sample


def byte_sampler(rows=900, workers=4):
    """Factory for the heads program when its image buffer holds unsigned bytes."""
    return patch_sampler(rows, workers, byte=True)


def fused_sampler(rows=900, workers=4):
    """Use the affine query and camera logits and append their bias."""
    return patch_sampler(rows, workers, fused=True)


def fused_byte_sampler(rows=900, workers=4):
    """Use affine logits and append the bias, then byte quantization."""
    return patch_sampler(rows, workers, byte=True, fused=True)
