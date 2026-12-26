"""Resident image encoder. A single scratch arena is reused between cameras."""

from math import prod
from pathlib import Path

import numpy as np

from tilelang.hexagon.runtime.sequence import Run
from .image import ARENA_SHAPE, PIXELS, STARTS, image_graph, level_view
from .image_conv import pack_weights, quant_range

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


def activation_quant(layers, ranges):
    """Scales of the intermediate activations. RGB and the pyramid stay FP16 here."""
    names = ["pool"] + [l.name for l in layers if l.name != "stem" and l.name not in PYRAMID]
    missing = [name for name in names if name not in ranges]
    if missing:
        raise ValueError(f"Missing activation ranges: {missing}")
    quant = {name: quant_range(*ranges[name]) for name in names}
    if quant["pool"][1]:
        raise ValueError("Pool input must have zero point zero")
    return quant


class ImageEncoder:
    """Bind a set of image kernels in a caller-owned Session."""

    def __init__(self, session, index, weights, ranges=None, *, dual=False):
        if dual and tuple(session.domains) != (3, 4):
            raise ValueError("Dual operation requires cDSP domains 3 and 4")
        self.dual = dual
        self.fused = "pool" not in index
        self.session = session
        self.layers = list(image_graph())
        self.fn = {name: session.kernels[i] for name, i in index.items()}
        self.params = {}
        self.q = activation_quant(self.layers, ranges) if ranges is not None else {}
        self.skip_scale = {}
        self.smoothing = "quant_p2" in index
        self.q_input = self.q
        if self.smoothing:
            self.q_input = {key: value for key, value in self.q.items() if key.startswith("l")}
            self.q = {}

        for layer in self.layers:
            expected = layer.height * layer.width * layer.channels * (1 if layer.source in self.q_input else 2)
            if self.fn[layer.name].plans[0].nbytes != expected:
                raise ValueError(f"Kernel precision and activation ranges disagree at {layer.name}")
        self.weights = session.buffer(sum(l.outputs * (l.k * (1 if l.source in self.q_input else 2) + 8) for l in self.layers))
        pos = 0
        for layer in self.layers:
            with np.load(Path(weights) / f"{layer.name}.npz") as f:
                data = pack_weights(f["weight"], f["bias"], self.q_input.get(layer.source), self.q.get(layer.name))
            self.skip_scale[layer.name] = 1.0
            if layer.add in self.q:
                scale, zero = self.q[layer.add]
                ratio = scale / self.q[layer.name][0]
                self.skip_scale[layer.name] = ratio
                data[1][1] -= np.float32(zero * ratio)
            args = []
            for item in data:
                part = self.weights.at(pos, item.nbytes)
                part.write(item)
                pos += item.nbytes
                args.append(part)
            self.params[layer.name] = tuple(args)
        self.sizes = {l.name: prod(l.shape) * (1 if l.name in self.q else 2) for l in self.layers}
        self.sizes.update(pool=64 * 176 * 64 * (1 if self.q else 2), rgb=256 * 704 * 3 * 2)
        self.backbone = {name: session.buffer(6 * self.sizes[name]) for name in BACKBONE}
        self.rgb = session.buffer(self.sizes["rgb"] * 6)
        self.arena = session.buffer(prod(ARENA_SHAPE) * 2)
        self.offsets, self.scratch_bytes = workspace(
            self.layers, {k: v for k, v in self.sizes.items() if k not in (*BACKBONE, *PYRAMID, "rgb") and (not self.fused or k != "stem")}
        )
        owners = range(2 if dual else 1)
        self.scratch = [session.buffer(self.scratch_bytes, processes=[rank]) for rank in owners]
        if self.smoothing:
            self.codes = [session.buffer(64 * 176 * 256, processes=[rank]) for rank in owners]
        self.times = [session.buffer(128, processes=[rank]) for rank in owners]
        self.unused = session.buffer(4096)

    def camera(self, camera, rank=0):
        """One camera's operations, with names for agent-side timings."""
        if not 0 <= camera < 6 or rank != (camera // 3 if self.dual else 0):
            raise ValueError("Invalid camera assignment")
        ptr = {key: self.scratch[rank].at(offset, self.sizes[key]) for key, offset in self.offsets.items()}
        for name, buf in {**self.backbone, "rgb": self.rgb}.items():
            ptr[name] = buf.at(camera * self.sizes[name], self.sizes[name])
        for i, name in enumerate(PYRAMID):
            ptr[name] = self.arena.at((camera * PIXELS + STARTS[i]) * 512, self.sizes[name])
        for l in self.layers:
            x = ptr[l.source]
            if self.fused and l.name == "stem":
                yield "stem", Run(self.fn["stem"], (x, *self.params["stem"], ptr["pool"], 1.0 / self.q.get("pool", (1, 0))[0]))
                continue
            if self.smoothing and l.name in PYRAMID:
                scale, zero = self.q_input[l.source]
                yield l.name, Run(self.fn["quant_" + l.name], (x, self.codes[rank], 1.0 / scale, float(zero)))
                x = self.codes[rank]
            h, w, _ = l.shape
            pixels = h * w
            step = 4096 if l.name == "stem" else pixels
            for start in range(0, pixels, step):
                args = (
                    x,
                    *self.params[l.name],
                    ptr[l.name],
                    self.times[rank],
                    start,
                    min(step, pixels - start),
                    self.q_input.get(l.source, (1, 0))[1],
                    ptr.get(l.add, self.unused),
                    self.skip_scale[l.name],
                )
                yield l.name, Run(self.fn[l.name], args)
            if l.name == "stem":
                yield "pool", Run(self.fn["pool"], (ptr["stem"], ptr["pool"], 1.0 / self.q.get("pool", (1, 0))[0]))

    def run(self, cameras=range(6)):
        if self.dual:
            raise ValueError("Use pipeline_frame for two cDSPs")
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
            if name in self.q:
                scale, zero = self.q[name]
                codes = np.frombuffer(self.backbone[name].read(), dtype=np.uint8).reshape(6, *shape)
                yield name, (codes.astype("f") - zero) * scale
            else:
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
