"""A complete image view in nine kernels, from normalized RGB to FP16 or UINT8 features."""

from math import prod
from pathlib import Path

import numpy as np

from tilelang.hexagon.runtime.sequence import Copy
from .fused_stem import fused_stem
from .image_encoder import pack_rgb
from .image_stem8 import pack_rgb8, stem8, stem_padding, stem_parameters
from .image import LEVELS, PIXELS, STARTS, ARENA_SHAPE, level_view
from .image_conv import pack_weights, quant_range
from .image_pyramid import lateral_size, pyramid, pyramid_parameters
from .image_residual import DEPTH, geometry, parameters, residual, unpack


def packed_kernels(*, direct=False, byte=False, rgb8=False, batch_c5=False):
    direct = direct or byte
    kernels = [(stem8(), [2])] if rgb8 else [(fused_stem(True, packed=True), [3])]
    kernels.extend((residual(level, direct, cameras=3 if batch_c5 and level == 5 else 1), [3]) for level in range(2, 6))
    kernels.extend((pyramid(level, direct, byte), [4, 5] if level > 2 else [5]) for level in range(5, 1, -1))
    return kernels


class PackedEncoder:
    """INT8 bottlenecks and pyramid with independent input and output precision."""

    def __init__(self, session, weights, ranges, *, start=0, dual=False, direct=False, byte=False, rgb8=False, exact_stem=False):
        if exact_stem and not rgb8:
            raise ValueError("The integer stem reference requires rgb8")
        if "pixel_rgb" in ranges and (not rgb8 or exact_stem or "rgb" in ranges or tuple(ranges["pixel_rgb"]) != (0, 255)):
            raise ValueError("Pixel RGB requires a direct byte stem with the full pixel range")
        self.rgb8 = rgb8
        self.exact_stem = exact_stem
        self.rgb_bytes = 256 * 704 * 3 * (1 if rgb8 else 2)
        direct = direct or byte
        self.byte = byte
        self.pixel_bytes = 256 if byte else 512
        if dual and tuple(session.domains) != (3, 4):
            raise ValueError("Expected domains 3 and 4 for two cDSPs")
        self.session = session
        self.dual = dual
        self.fn = session.kernels[start : start + 9]
        if len(self.fn) != 9:
            raise ValueError("Expected the nine packed kernels")
        if self.fn[0].plans[0].nbytes != self.rgb_bytes:
            raise ValueError("Wrong stem input type")
        if self.fn[1].plans[2].nbytes != geometry(2, direct)[-1] * DEPTH[0]:
            raise ValueError("Wrong bottleneck parameters")
        self.batch_c5 = self.fn[4].plans[0].nbytes == 3 * lateral_size(4) * 4
        self.q = {key: quant_range(*value) for key, value in ranges.items()}
        if self.q["pool"][1]:
            raise ValueError("Pool input must have zero point zero")

        self.quantization = np.array([self.q[f"p{i}"] for i in range(2, 6)], dtype="<f4").T.copy() if byte else None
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

        with np.load(Path(weights) / "stem.npz") as f:
            if rgb8:
                self.stem = bind([stem_parameters(f["weight"], f["bias"], self.q, exact_stem)])
            else:
                self.stem = bind(pack_weights(f["weight"], f["bias"]))
        self.res = {}
        self.pyr = {}
        self.backbone = {}
        for level in range(2, 6):
            self.res[level] = bind(parameters(weights, ranges, level, direct))
            self.pyr[level] = bind(pyramid_parameters(weights, self.q, level, direct, byte))
            self.backbone[level] = session.buffer(6 * lateral_size(level) * (1 << (level - 2)))
        self.rgb = session.buffer(6 * self.rgb_bytes)
        self.arena = session.buffer(prod(ARENA_SHAPE) * (1 if byte else 2))
        self.scratch = []
        for rank in range(2 if dual else 1):
            # The pooled view expires before the coarsest lateral sum.
            self.scratch.append((session.buffer(lateral_size(2), processes=[rank]), session.buffer(lateral_size(3), processes=[rank])))

    def write_images(self, images):
        """Upload six normalized FP32 views in the input format of the bound stem."""
        self.rgb.write(pack_rgb8(images, self.q) if self.rgb8 else pack_rgb(images))

    def camera(self, camera):
        """In batched C5 mode, every third view finishes the three pyramids."""
        if not 0 <= camera < 6:
            raise ValueError("Expected camera 0 to 5")
        rank = camera // 3 if self.dual else 0
        scratch = self.scratch[rank]
        rgb = self.rgb.at(camera * self.rgb_bytes, self.rgb_bytes)
        x = scratch[0].at(0, 64 * 176 * 64)
        if self.rgb8:
            yield "stem", (self.fn[0], rank, (rgb, *self.stem, x, stem_padding(self.q), int(self.exact_stem)))
        else:
            yield "stem", (self.fn[0], rank, (rgb, *self.stem, x, 1.0 / self.q["pool"][0]))
        for level in range(2, 5):
            buf = self.backbone[level]
            size = buf.nbytes // 6
            y = buf.at(camera * size, size)
            yield f"c{level}", (self.fn[level - 1], rank, (x, *self.res[level], y, DEPTH[level - 2]))
            x = y

        # Keep each domain's three views together. C4 is resident for all
        # cameras, so one C5 call can reuse the filters for three inputs.
        count = 3 if self.batch_c5 else 1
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

    def run(self, *, profile=False, dma_consumers=False):
        """Device agent timings in ms. Batched C5 submits the entire frame at once."""
        times = []
        cameras = 3 if self.dual else 6
        group = cameras if self.batch_c5 and not profile else 1
        for first in range(0, cameras, group):
            stages = [stage for camera in range(first, first + group) for stage in self.stages(camera)]
            bundles = [(name, [op]) for name, op in stages] if profile else [("image", [op for _, op in stages])]
            for name, ops in bundles:
                result = self.session.pipeline(ops, 1)
                elapsed = self.session.last_run_seconds() * 1000
                if result.steps != 1 or result.stopped or result.cancelled or not 0 < elapsed < 40:
                    raise RuntimeError(f"Image pipeline {name} failed or exceeded 40 ms ({elapsed:.3f} ms)")
                times.append((name, elapsed))
        # A later cached reader may still hold lines from the preceding frame.
        # Session Copy synchronizes every mapping, even for a single DSP.
        if not dma_consumers:
            result = self.session.run_sequence([Copy(self.arena, self.arena, self.arena.nbytes)])
            times.append(("join", result.board_wall_ns * 1e-6))
        return times

    def features(self):
        arena = np.frombuffer(self.arena.read(), dtype=np.uint8 if self.byte else "<f2").reshape(ARENA_SHAPE)
        for level in range(2, 6):
            if self.byte:
                start = STARTS[level - 2]
                h, w = LEVELS[level - 2]
                scale, zero = self.quantization[:, level - 2]
                pixels = arena.reshape(6, PIXELS, 256)[:, start : start + h * w].reshape(6, h, w, 256)
                yield f"p{level}", (pixels.astype("f") - zero) * scale
            else:
                yield f"p{level}", level_view(arena, level)
            scale, zero = self.q[f"c{level}"]
            raw = np.frombuffer(self.backbone[level].read(), dtype=np.uint8)
            yield f"c{level}", (unpack(raw, *LEVELS[level - 2], 256 << (level - 2)).astype("f") - zero) * scale
