"""Reuse one key and value matrix across several 64-row query tiles."""

from pathlib import Path
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_output_layout


def attention_tiles(queries, keys, workers):
    return attention_rows(queries, keys, workers, packed=True)


def attention_rows(queries, keys, workers, *, packed=False):
    if workers not in (4, 6) or not 0 < keys <= 900 or not 0 < queries <= 901:
        raise ValueError("Unsupported attention shape")
    source = Path(__file__).with_suffix(".h").read_text()
    output_dtype = "float16" if packed else "float32"
    inverse_width = 32 if packed else 1
    groups = 3 if workers == 6 else 1
    nq, nk = (queries + 63) // 64 * 64, (keys + 63) // 64 * 64
    blocks = (nq // 64 + groups - 1) // groups

    @T.prim_func
    def attend_all(
        q: T.Tensor((8 * nq, 64), "float16"),
        k: T.Tensor((8 * nk, 64), "float16"),
        v: T.Tensor((8 * nk, 64), "float16"),
        bias: T.Tensor((nk,), "float32"),
        out: T.Tensor((8 * nq, 64), output_dtype),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.import_source(source)
            a = T.alloc_shared((64, 64), "float16")
            kr = T.alloc_shared((nk, 64), "float16")
            vr = T.alloc_shared((nk, 64), "float16")
            b = T.alloc_shared((nk, 64), "float16")
            c = T.alloc_shared((nk, 64), "float16")
            scores = T.alloc_shared((64, nk), "float16")
            result = T.alloc_shared((64, 64), output_dtype)
            scratch = T.alloc_shared((2, nk), "float32")
            inv = T.alloc_shared((64, inverse_width), "float32")
            T.annotate_layout({scores: make_hmx_output_layout(scores)})
            if packed:
                T.annotate_layout({result: make_hmx_output_layout(result)})
            for batch in T.serial(8 * groups // workers):
                index = worker + batch * workers
                head = index // groups
                T.copy(k[head * nk, 0], kr)
                T.copy(kr, b)
                T.copy(v[head * nk, 0], vr)
                T.copy(vr, c)
                for tile in T.serial(blocks):
                    start = (index % groups * blocks + tile) * 64
                    if start < nq:
                        row = head * nq + start
                        T.copy(q[row, 0], a)
                        T.gemm(a, b, scores, transpose_B=True, clear_accum=True)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                f"sd_attention_rows<{nk},64,64,{int(packed)}>",
                                scores.access_ptr("rw"),
                                bias.access_ptr("r"),
                                inv.access_ptr("w"),
                                scratch.access_ptr("w"),
                            )
                        )
                        T.gemm(scores, c, result, clear_accum=True)
                        if packed:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "sd_attention_tiles",
                                    out.access_ptr("w"),
                                    result.access_ptr("r"),
                                    inv.access_ptr("r"),
                                    start,
                                    head,
                                )
                            )
                        else:
                            T.evaluate(
                                T.call_extern(
                                    "void", "sd_attention_result", T.address_of(out[row, 0]), result.access_ptr("r"), inv.access_ptr("r")
                                )
                            )

    return attend_all
