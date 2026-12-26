"""A complete image view in nine kernels, from pixel bytes to UINT8 features."""

from math import prod

import numpy as np

from .image_stem8 import pack_rgb8, stem8, stem_parameters
from .image import LEVELS, PIXELS, STARTS, ARENA_SHAPE, image_graph, quant_range, read_layer
from .image_pyramid import lateral_size, pyramid, pyramid_parameters
from .image_residual import DEPTH, geometry, parameters, residual


def packed_kernels():
    kernels = [(stem8(), [2])]
    kernels.extend((residual(level), [3]) for level in range(2, 6))
    kernels.extend((pyramid(level), [4, 5] if level > 2 else [5]) for level in range(5, 1, -1))
    return kernels


class PackedEncoder:
    """One group of three views per cDSP on the board, both groups on the phone."""

    rgb_bytes = 256 * 704 * 3
    pixel_bytes = 256

    def __init__(self, session, weights, ranges, *, start=0, dual=False):
        if "rgb" in ranges or tuple(ranges.get("pixel_rgb", ())) != (0, 255):
            raise ValueError("Pixel RGB requires the full pixel range")
        if dual and tuple(session.domains) != (3, 4):
            raise ValueError("Expected domains 3 and 4 for two cDSPs")
        self.session = session
        self.dual = dual
        self.fn = session.kernels[start : start + 9]
        if len(self.fn) != 9:
            raise ValueError("Expected the nine packed kernels")
        if self.fn[0].plans[0].nbytes != self.rgb_bytes:
            raise ValueError("Wrong stem input type")
        if self.fn[1].plans[2].nbytes != geometry(2)[-1] * DEPTH[0]:
            raise ValueError("Wrong bottleneck parameters")
        if self.fn[4].plans[0].nbytes != 3 * lateral_size(4) * 4:
            raise ValueError("Expected three C5 views")
        self.q = {key: quant_range(*value) for key, value in ranges.items()}
        if self.q["pool"][1]:
            raise ValueError("Pool input must have zero point zero")

        self.quantization = np.array([self.q[f"p{i}"] for i in range(2, 6)], dtype="<f4").T.copy()
        if self.fn[-1].plans[5].nbytes != self.pixel_bytes * prod(LEVELS[0]):
            raise ValueError("Wrong pyramid output type")

        def bind(data):
            size = sum(item.nbytes for item in data)
            buf = session.buffer(size)
            pieces = []
            offset = 0
            for item in data:
                part = buf.at(offset, item.nbytes)
                part.write(item)
                pieces.append(part)
                offset += item.nbytes
            return tuple(pieces)

        self.stem = bind([stem_parameters(*read_layer(weights, next(image_graph())), self.q)])
        self.res = {}
        self.pyr = {}
        self.backbone = {}
        for level in range(2, 6):
            self.res[level] = bind(parameters(weights, self.q, level))
            self.pyr[level] = bind(pyramid_parameters(weights, self.q, level))
            self.backbone[level] = session.buffer(6 * lateral_size(level) * (1 << (level - 2)))
        self.rgb = session.buffer(6 * self.rgb_bytes)
        self.arena = session.buffer(prod(ARENA_SHAPE))
        self.scratch = []
        for rank in range(2 if dual else 1):
            # The pooled view expires before the coarsest lateral sum.
            self.scratch.append((session.buffer(lateral_size(2), processes=[rank]), session.buffer(lateral_size(3), processes=[rank])))

    def write_images(self, images):
        """Upload six normalized FP32 views in the input format of the bound stem."""
        self.rgb.write(pack_rgb8(images))

    def camera(self, camera):
        """Every third view finishes the three pyramids."""
        if not 0 <= camera < 6:
            raise ValueError("Expected camera 0 to 5")
        rank = camera // 3 if self.dual else 0
        scratch = self.scratch[rank]
        rgb = self.rgb.at(camera * self.rgb_bytes, self.rgb_bytes)
        x = scratch[0].at(0, 64 * 176 * 64)
        yield "stem", (self.fn[0], rank, (rgb, *self.stem, x))
        for level in range(2, 5):
            buf = self.backbone[level]
            size = buf.nbytes // 6
            y = buf.at(camera * size, size)
            yield f"c{level}", (self.fn[level - 1], rank, (x, *self.res[level], y, DEPTH[level - 2]))
            x = y

        # Keep each domain's three views together. C4 is resident for all
        # cameras, so one C5 call can reuse the filters for three inputs.
        count = 3
        if (camera + 1) % count:
            return
        first = camera + 1 - count
        src, dst = self.backbone[4], self.backbone[5]
        x = src.at(first * (src.nbytes // 6), count * (src.nbytes // 6))
        y = dst.at(first * (dst.nbytes // 6), count * (dst.nbytes // 6))
        yield "c5", (self.fn[4], rank, (x, *self.res[5], y, DEPTH[3]))
        for view in range(first, camera + 1):
            yield from self._pyramid(view, rank, scratch)

    def _pyramid(self, camera, rank, scratch):
        hi = scratch[0].at(0, lateral_size(6))
        for level in range(5, 1, -1):
            lo = scratch[level % 2].at(0, lateral_size(level))
            dst = self.arena.at((camera * PIXELS + STARTS[level - 2]) * self.pixel_bytes, prod(LEVELS[level - 2]) * self.pixel_bytes)
            size = self.backbone[level].nbytes // 6
            features = self.backbone[level].at(camera * size, size)
            yield f"p{level}", (self.fn[10 - level], rank, (features, hi, *self.pyr[level], lo, dst, self.q[f"l{level}"][1]))
            hi = lo

    def stages(self, camera):
        if self.dual:
            if not 0 <= camera < 3:
                raise ValueError("Expected the first camera of a pair")
            return [(name, [a, b]) for (name, a), (_, b) in zip(self.camera(camera), self.camera(camera + 3), strict=True)]
        return list(self.camera(camera))
