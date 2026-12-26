"""Resident image encoder. A single scratch arena is reused between cameras."""

from math import prod
from pathlib import Path

import numpy as np

from tilelang.hexagon.runtime.sequence import Run
from .image import ARENA_SHAPE, PIXELS, STARTS, image_graph, level_view
from .image_conv import pack_weights

BACKBONE = ("c2", "c3", "c4", "c5")
PYRAMID = ("p2", "p3", "p4", "p5")


def workspace(layers, sizes):
    """First fit in byte order. Keep the addend through the convolution."""
    sequence = [(l.name, [l.source, l.add]) for l in layers]
    sequence.insert(1, ("pool", ["stem"]))
    last = {src: i for i, (_, srcs) in enumerate(sequence) for src in srcs}
    offsets = {}
    for i, (name, _) in enumerate(sequence):
        if name not in sizes:
            continue
        offset = 0
        for used, other in sorted((pos, key) for key, pos in offsets.items() if last[key] >= i):
            if offset + sizes[name] <= used:
                break
            offset = max(offset, used + sizes[other])
        offsets[name] = offset
    return offsets, max(pos + sizes[key] for key, pos in offsets.items())


def pack_rgb(images):
    if images.shape != (1, 6, 3, 256, 704) or images.dtype != np.float32:
        raise ValueError("Expected six normalized reference views in float32 NCHW order")
    return np.ascontiguousarray(images[0].transpose(0, 2, 3, 1), dtype=np.float16)


class ImageEncoder:
    """Bind a set of image kernels in a caller-owned Session."""

    def __init__(self, session, index, weights):
        self.session = session
        self.layers = list(image_graph())
        self.fn = {name: session.kernels[i] for name, i in index.items()}
        self.params = {}
        self.weights = session.buffer(sum(l.outputs * (l.k * 2 + 8) for l in self.layers))
        pos = 0
        for layer in self.layers:
            with np.load(Path(weights) / f"{layer.name}.npz") as f:
                data = pack_weights(f["weight"], f["bias"])
            args = []
            for item in data:
                part = self.weights.at(pos, item.nbytes)
                part.write(item)
                pos += item.nbytes
                args.append(part)
            self.params[layer.name] = tuple(args)
        self.sizes = {l.name: prod(l.shape) * 2 for l in self.layers}
        self.sizes.update(pool=64 * 176 * 64 * 2, rgb=256 * 704 * 3 * 2)
        self.backbone = {name: session.buffer(6 * self.sizes[name]) for name in BACKBONE}
        self.rgb = session.buffer(self.sizes["rgb"] * 6)
        self.arena = session.buffer(prod(ARENA_SHAPE) * 2)
        self.offsets, self.scratch_bytes = workspace(
            self.layers, {k: v for k, v in self.sizes.items() if k not in (*BACKBONE, *PYRAMID, "rgb")}
        )
        self.scratch = session.buffer(self.scratch_bytes)
        self.times = session.buffer(128)
        self.unused = session.buffer(4096)

    def camera(self, camera):
        """One camera's operations, with names for agent-side timings."""
        ptr = {key: self.scratch.at(offset, self.sizes[key]) for key, offset in self.offsets.items()}
        for name, buf in {**self.backbone, "rgb": self.rgb}.items():
            ptr[name] = buf.at(camera * self.sizes[name], self.sizes[name])
        for i, name in enumerate(PYRAMID):
            ptr[name] = self.arena.at((camera * PIXELS + STARTS[i]) * 512, self.sizes[name])
        for l in self.layers:
            h, w, _ = l.shape
            pixels = h * w
            step = 4096 if l.name == "stem" else pixels
            for start in range(0, pixels, step):
                args = (
                    ptr[l.source],
                    *self.params[l.name],
                    ptr[l.name],
                    self.times,
                    start,
                    min(step, pixels - start),
                    0,
                    ptr.get(l.add, self.unused),
                )
                yield l.name, Run(self.fn[l.name], args)
            if l.name == "stem":
                yield "pool", Run(self.fn["pool"], (ptr["stem"], ptr["pool"]))

    def run(self, cameras=range(6)):
        ops = [entry for c in cameras for entry in self.camera(c)]
        result = self.session.run_sequence([op for _, op in ops])
        return [(ops[t.operation_index][0], t.arm_call_ns * 1e-6) for t in result.runs]

    def features(self):
        """Copy to the host only for validation. Consumers can bind arena directly."""
        arena = np.frombuffer(self.arena.read(), dtype="<f2").reshape(ARENA_SHAPE)
        for i, name in enumerate(PYRAMID):
            yield name, level_view(arena, i + 2)
        for name in BACKBONE:
            shape = next(l.shape for l in self.layers if l.name == name)
            yield name, np.frombuffer(self.backbone[name].read(), dtype="<f2").reshape(6, *shape)


def compare_features(encoder, golden):
    """Relative L2 and cosine by level, accumulating one camera at a time."""
    for name, got in encoder.features():
        key = ("fpn." if name in PYRAMID else "backbone.") + str(int(name[1]) - 2)
        ref = golden[key].transpose(0, 2, 3, 1)
        if got.shape != ref.shape:
            raise ValueError(f"{name}: unexpected shape {got.shape}")
        rr = gg = rg = ee = 0.0
        for image, target in zip(got, ref, strict=True):
            image = image.astype("f")
            delta = image - target
            rr += float(np.sum(target * target, dtype="d"))
            gg += float(np.sum(image * image, dtype="d"))
            rg += float(np.sum(image * target, dtype="d"))
            ee += float(np.sum(delta * delta, dtype="d"))
        if not np.isfinite(gg) or gg <= 0 or rr <= 0:
            raise ValueError(f"{name}: invalid feature norm")
        yield name, (ee / rr) ** 0.5, rg / (rr * gg) ** 0.5
