"""SparseDrive projection, attention and row operations for Hexagon."""

from pathlib import Path

from tilelang.hexagon import language as T

SOURCE = Path(__file__).with_name("heads.h").read_text()


def top_indices(rows=900, keep=600):
    """Sort score/index pairs in VTCM. Prefer smaller indices for tied scores."""
    if not 1 <= keep <= rows:
        raise ValueError("Invalid selection size")

    @T.prim_func
    def select(scores: T.Tensor((rows,), "float32"), indices: T.Tensor((keep,), "int32")):
        with T.Kernel(1):
            T.import_source(SOURCE)
            order = T.alloc_shared((rows,), "int32")
            T.evaluate(T.call_extern("void", "sd_top", scores.access_ptr("r"), order.access_ptr("w"), indices.access_ptr("w"), rows, keep))

    return select


def layer_norm(rows=900, width=256, workers=4, epsilon=1e-5):
    """Allocate to a multiple of 32 rows. Only the first rows are live."""
    if width % 32 or min(rows, width, workers) <= 0:
        raise ValueError("Expected positive dimensions and 32-channel groups")
    size = (rows + 31) // 32 * 32

    @T.prim_func
    def norm(x: T.Tensor((size, width), "float32"), w: T.Tensor((2, width), "float32"), y: T.Tensor((size, width), "float32")):
        with T.Kernel(size // 32, num_workers=workers) as i:
            a = T.alloc_shared((32, width), "float32")
            b = T.alloc_shared((32, width), "float32")
            m = T.alloc_shared((32,), "float32")
            inv = T.alloc_shared((32,), "float32")
            T.copy(x[i * 32, 0], a)
            T.reduce_sum(a, m, dim=1)
            for r, c in T.Parallel(32, width):
                a[r, c] = a[r, c] - m[r] / T.float32(width)
                b[r, c] = a[r, c] * a[r, c]
            T.reduce_sum(b, inv, dim=1)
            for r in T.Parallel(32):
                inv[r] = T.rsqrt(inv[r] / T.float32(width) + T.float32(epsilon))
            for r, c in T.Parallel(32, width):
                y[i * 32 + r, c] = a[r, c] * inv[r] * w[0, c] + w[1, c]

    return norm


def attention(queries=900, keys=900, depth=64, heads=8, workers=4):
    """Head-major FP16 operands padded to 64 rows. Use a zero or negative key bias."""
    if depth not in (32, 64) or min(queries, keys, heads, workers) <= 0:
        raise ValueError("Invalid attention shape")
    nq, nk = (queries + 63) // 64 * 64, (keys + 63) // 64 * 64
    scale = depth**-0.5

    @T.prim_func
    def attend(
        q: T.Tensor((heads * nq, depth), "float16"),
        k: T.Tensor((heads * nk, depth), "float16"),
        v: T.Tensor((heads * nk, depth), "float16"),
        bias: T.Tensor((nk,), "float32"),
        out: T.Tensor((heads * nq, depth), "float32"),
        first: T.int32,
        count: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            a = T.alloc_shared((64, depth), "float16")
            kr = T.alloc_shared((64, depth), "float16")
            vr = T.alloc_shared((64, depth), "float16")
            b = T.alloc_shared((64, depth), "float16")
            c = T.alloc_shared((64, depth), "float16")
            logits = T.alloc_shared((64, 64), "float32")
            row_prob = T.alloc_shared((64, 64), "float16")
            prob = T.alloc_shared((64, 64), "float16")
            term = T.alloc_shared((64, depth), "float32")
            total = T.alloc_shared((64, depth), "float32")
            peak = T.alloc_shared((64,), "float32")
            cur = T.alloc_shared((64,), "float32")
            mass = T.alloc_shared((64,), "float32")
            sums = T.alloc_shared((64,), "float32")
            rescale = T.alloc_shared((64,), "float32")
            for block in T.serial(T.ceildiv(count, workers)):
                row = first + block * workers + worker
                if row < first + count:
                    base = row // (nq // 64) * nk
                    T.copy(q[row * 64, 0], a)
                    T.clear(total)
                    T.clear(mass)
                    for i in T.Parallel(64):
                        peak[i] = T.float32(-3e38)
                    for tile in T.serial(nk // 64):
                        T.copy(k[base + tile * 64, 0], kr)
                        T.copy(v[base + tile * 64, 0], vr)
                        T.copy(kr, b)
                        T.copy(vr, c)
                        T.gemm(a, b, logits, transpose_B=True, clear_accum=True)
                        for i, j in T.Parallel(64, 64):
                            logits[i, j] = logits[i, j] * T.float32(scale) + bias[tile * 64 + j]
                        T.reduce_max(logits, cur, dim=1)
                        for i in T.Parallel(64):
                            cur[i] = T.max(peak[i], cur[i])
                            rescale[i] = T.exp(peak[i] - cur[i])
                        for i, j in T.Parallel(64, 64):
                            logits[i, j] = T.exp(logits[i, j] - cur[i])
                            row_prob[i, j] = T.Cast("float16", logits[i, j])
                        T.copy(row_prob, prob)
                        T.reduce_sum(logits, sums, dim=1)
                        for i in T.Parallel(64):
                            mass[i] = mass[i] * rescale[i] + sums[i]
                            peak[i] = cur[i]
                        T.gemm(prob, c, term, clear_accum=True)
                        for i, j in T.Parallel(64, depth):
                            total[i, j] = total[i, j] * rescale[i] + term[i, j]
                    for i, j in T.Parallel(64, depth):
                        out[row * 64 + i, j] = total[i, j] / mass[i]

    return attend


def sampling(rows=900, patches=False):
    """Project the real 3D points and sum weighted features for a query stripe.

    Direct reads divide queries among workers. The patch schedule divides
    levels, so every occupied patch has one owner and a fixed reduction order.
    """
    if rows not in (900, 100):
        raise ValueError("Expected box or line queries")
    p = 13 if rows == 900 else 300

    @T.prim_func
    def sample(
        image: T.Tensor((89760, 256), "float16"),
        xyz: T.Tensor((rows, p, 3), "float32"),
        weight: T.Tensor((rows, p, 6, 4, 8), "float32"),
        projection: T.Tensor((6, 4, 4), "float32"),
        out: T.Tensor((rows, 256), "float32"),
        first: T.int32,
        count: T.int32,
    ):
        with T.Kernel(4, num_workers=4) as worker:
            T.import_source(SOURCE)
            uv = T.alloc_global((rows, p, 6, 2), "float32", scope="global.vtcm")
            T.evaluate(
                T.call_extern(
                    "void", "sd_project", uv.access_ptr("w"), xyz.access_ptr("r"), projection.access_ptr("r"), first, count, p, worker
                )
            )
            T.sync_grid()
            if patches:
                partial = T.alloc_global((4, rows, 256), "float32", scope="global.vtcm")
                tile = T.alloc_shared((8, 8, 256), "float16")
                bins = T.alloc_shared((176,), "int32")
                records = T.alloc_shared((rows * p * 12,), "int32")
                for i in T.serial(count):
                    for j in T.Parallel(256):
                        partial[worker, i, j] = T.float32(0)
                width = 176 >> worker
                stride = (width + 7) // 8
                offset = T.if_then_else(worker == 0, 0, T.if_then_else(worker == 1, 11264, T.if_then_else(worker == 2, 14080, 14784)))
                for cam in T.serial(6):
                    T.evaluate(
                        T.call_extern(
                            "void", "sd_bins", bins.access_ptr("w"), records.access_ptr("w"), uv.access_ptr("r"), count, p, cam, worker
                        )
                    )
                    for b in T.serial((8 >> worker) * stride):
                        if bins[b] >= 0:
                            origin = cam * 14960 + offset + (b // stride) * 8 * width + T.min(b % stride * 8, width - 8)
                            for r in T.serial(8):
                                pos = T.max(0, T.min(89760 - 8, origin + r * width))
                                T.dma_copy(image[pos : pos + 8, :], tile[r, :, :])
                        T.dma_wait()
                        if bins[b] >= 0:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_patch",
                                    T.address_of(partial[worker, 0, 0]),
                                    tile.access_ptr("r"),
                                    records.access_ptr("r"),
                                    bins[b],
                                    weight.access_ptr("r"),
                                    first,
                                    p,
                                    cam,
                                    worker,
                                )
                            )
                T.sync_grid()
                for j in T.serial(T.ceildiv(count, 4)):
                    r = j * 4 + worker
                    if r < count:
                        for c in T.Parallel(256):
                            out[first + r, c] = partial[0, r, c] + partial[1, r, c] + partial[2, r, c] + partial[3, r, c]
            else:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_direct",
                        out.access_ptr("w"),
                        image.access_ptr("r"),
                        uv.access_ptr("r"),
                        weight.access_ptr("r"),
                        first,
                        count,
                        p,
                        worker,
                    )
                )

    return sample


def query_sampler(rows=900, workers=4):
    """Build a per-query tap list in VTCM. Set ahead=0 to disable prefetch."""
    if rows not in (900, 100) or workers not in (4, 6):
        raise ValueError("Expected box or line queries on four or six workers")
    p = 13 if rows == 900 else 300
    src = SOURCE + Path(__file__).with_name("points.h").read_text()

    @T.prim_func
    def read_points(
        image: T.Tensor((89760, 256), "float16"),
        xyz: T.Tensor((rows, p, 3), "float32"),
        weight: T.Tensor((rows, p, 6, 4, 8), "float32"),
        proj: T.Tensor((6, 4, 4), "float32"),
        out: T.Tensor((rows, 256), "float32"),
        first: T.int32,
        count: T.int32,
        ahead: T.int32,
        merge: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(src)
            temp = T.alloc_shared((14960 + 16 * p * 12,), "int32")
            T.evaluate(
                T.call_extern(
                    "void",
                    "sd_gather",
                    out.access_ptr("w"),
                    image.access_ptr("r"),
                    xyz.access_ptr("r"),
                    weight.access_ptr("r"),
                    proj.access_ptr("r"),
                    temp.access_ptr("w"),
                    first,
                    count,
                    p,
                    worker,
                    workers,
                    ahead,
                    merge,
                )
            )

    return read_points
