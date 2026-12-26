"""Read only the front camera's P5 level for the ego vehicle."""

from tilelang.hexagon import language as T


def front_p5(byte, workers):
    dtype = "uint8" if byte else "float16"

    @T.prim_func
    def front(out: T.Tensor((176, 256), "float16"), image: T.Tensor((89760, 256), dtype), quant: T.Tensor((2, 4), "float32")):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(image)
            pixels = T.alloc_global((176, 256), dtype, scope="global.vtcm")
            if worker == 0:
                T.dma_copy(image[14784:14960, :], pixels)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(176, workers)):
                r = i * workers + worker
                if r < 176:
                    if byte:
                        for j in T.Parallel(256):
                            out[r, j] = T.Cast("float16", (T.Cast("float32", pixels[r, j]) - quant[1, 3]) * quant[0, 3])
                    else:
                        for j in T.Parallel(256):
                            out[r, j] = pixels[r, j]

    return front
