"""A complete image view in nine kernels, from normalized RGB to the FP16 arena."""

from math import prod
from pathlib import Path

import numpy as np

from tilelang.hexagon.runtime.sequence import Copy
from .fused_stem import fused_stem
from .image import LEVELS, PIXELS, STARTS, ARENA_SHAPE, level_view
from .image_conv import pack_weights, quant_range
from .image_pyramid import lateral_size, pyramid, pyramid_parameters
from .image_residual import DEPTH, parameters, residual, unpack


def packed_kernels():
    kernels = [(fused_stem(True, packed=True), [3])]
    kernels.extend((residual(level), [3]) for level in range(2, 6))
    kernels.extend((pyramid(level), [4, 5]) for level in range(5, 1, -1))
    return kernels


class PackedEncoder:
    """FP16 RGB and stem, INT8 bottlenecks and pyramid, FP16 head inputs."""

    def __init__(self, session, weights, ranges, *, start=0, dual=False):
        if dual and tuple(session.domains) != (3, 4):
            raise ValueError("Expected domains 3 and 4 for two cDSPs")
        self.session = session
        self.dual = dual
        self.fn = session.kernels[start : start + 9]
        if len(self.fn) != 9:
            raise ValueError("Expected the nine packed kernels")
        self.q = {key: quant_range(*value) for key, value in ranges.items()}
        if self.q["pool"][1]:
            raise ValueError("Pool input must have zero point zero")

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
            self.stem = bind(pack_weights(f["weight"], f["bias"]))
        self.res = {}
        self.pyr = {}
        self.backbone = {}
        for level in range(2, 6):
            self.res[level] = bind(parameters(weights, ranges, level))
            self.pyr[level] = bind(pyramid_parameters(weights, self.q, level))
            self.backbone[level] = session.buffer(6 * lateral_size(level) * (1 << (level - 2)))
        self.rgb = session.buffer(6 * 256 * 704 * 3 * 2)
        self.arena = session.buffer(prod(ARENA_SHAPE) * 2)
        self.scratch = []
        for rank in range(2 if dual else 1):
            # The pooled view expires before the coarsest lateral sum.
            self.scratch.append((session.buffer(lateral_size(2), processes=[rank]), session.buffer(lateral_size(3), processes=[rank])))

    def camera(self, camera):
        if not 0 <= camera < 6:
            raise ValueError("Expected camera 0 to 5")
        rank = camera // 3 if self.dual else 0
        scratch = self.scratch[rank]
        rgb = self.rgb.at(camera * 256 * 704 * 3 * 2, 256 * 704 * 3 * 2)
        x = scratch[0].at(0, 64 * 176 * 64)
        yield "stem", (self.fn[0], rank, (rgb, *self.stem, x, 1.0 / self.q["pool"][0]))
        features = {}
        for level in range(2, 6):
            buf = self.backbone[level]
            size = buf.nbytes // 6
            y = buf.at(camera * size, size)
            yield f"c{level}", (self.fn[level - 1], rank, (x, *self.res[level], y, DEPTH[level - 2]))
            x = features[level] = y
        hi = scratch[0].at(0, lateral_size(6))
        for level in range(5, 1, -1):
            lo = scratch[level % 2].at(0, lateral_size(level))
            dst = self.arena.at((camera * PIXELS + STARTS[level - 2]) * 512, prod(LEVELS[level - 2]) * 512)
            yield f"p{level}", (self.fn[10 - level], rank, (features[level], hi, *self.pyr[level], lo, dst, self.q[f"l{level}"][1]))
            hi = lo

    def stages(self, camera):
        if self.dual:
            if not 0 <= camera < 3:
                raise ValueError("Expected the first camera of a pair")
            return [(name, [a, b]) for (name, a), (_, b) in zip(self.camera(camera), self.camera(camera + 3), strict=True)]
        return list(self.camera(camera))

    def run(self, *, profile=False, dma_consumers=False):
        """Device agent timings in ms. Bundle one view or pair per call."""
        times = []
        for camera in range(3 if self.dual else 6):
            stages = self.stages(camera)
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
        arena = np.frombuffer(self.arena.read(), dtype="<f2").reshape(ARENA_SHAPE)
        for level in range(2, 6):
            yield f"p{level}", level_view(arena, level)
            scale, zero = self.q[f"c{level}"]
            raw = np.frombuffer(self.backbone[level].read(), dtype=np.uint8)
            yield f"c{level}", (unpack(raw, *LEVELS[level - 2], 256 << (level - 2)).astype("f") - zero) * scale
