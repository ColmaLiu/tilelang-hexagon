"""SparseDrive small stage 2 image graph and camera-major feature arena."""

from dataclasses import dataclass
from pathlib import Path
from runpy import run_path

import numpy as np

CAMERAS = ("front", "front_right", "front_left", "back", "back_left", "back_right")
RGB_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
RGB_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
LEVELS = ((64, 176), (32, 88), (16, 44), (8, 22))
STARTS = (0, 11264, 14080, 14784)
PIXELS = 14960
CHANNELS = 256
ARENA_SHAPE = (len(CAMERAS) * PIXELS, CHANNELS)


def configuration(upstream):
    return run_path(str(Path(upstream) / "projects/configs/sparsedrive_small_stage2.py"))


def quant_range(low, high):
    step = (max(0, high) - min(0, low)) / 255
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Expected a finite nonempty quantization range")
    return step, int(np.clip(np.rint(-low / step), 0, 255))


def level_view(arena, level):
    """Zero-copy [camera, y, x, channel] view, level in 2..5."""
    if arena.shape != ARENA_SHAPE or arena.dtype != np.dtype("<f2") or not arena.flags.c_contiguous:
        raise ValueError("Expected the contiguous FP16 feature arena")
    if not 2 <= level <= 5:
        raise ValueError("Expected a pyramid level in 2..5")
    h, w = LEVELS[level - 2]
    start = STARTS[level - 2]
    cameras = arena.reshape(len(CAMERAS), PIXELS, CHANNELS)
    return cameras[:, start : start + h * w].reshape(len(CAMERAS), h, w, CHANNELS)


def golden_arena(path):
    """Load one reference NPZ into the same layout used by the sparse heads."""
    arena = np.empty(ARENA_SHAPE, dtype="<f2")
    with np.load(path, allow_pickle=False) as golden:
        for index in range(4):
            level_view(arena, index + 2)[:] = golden[f"fpn.{index}"].transpose(0, 2, 3, 1)
    return arena


@dataclass(frozen=True)
class Conv:
    name: str
    source: str
    key: str
    height: int
    width: int
    channels: int
    outputs: int
    size: int = 1
    stride: int = 1
    norm: str = ""
    add: str = ""
    relu: bool = False

    @property
    def shape(self):
        return self.height // self.stride, self.width // self.stride, self.outputs

    @property
    def k(self):
        return (self.channels * self.size**2 + 31) // 32 * 32


def image_graph():
    """In execution order. The 3x3 stride-two max pool follows stem."""
    root = "img_backbone"
    yield Conv("stem", "rgb", f"{root}.conv1", 256, 704, 3, 64, 7, 2, f"{root}.bn1", relu=True)
    prev = "pool"
    h, w, c = 64, 176, 64
    for stage, blocks in enumerate((3, 4, 6, 3), 2):
        n = 64 << (stage - 2)
        for index in range(blocks):
            stride = 2 if stage > 2 and index == 0 else 1
            key = f"{root}.layer{stage - 1}.{index}"
            name = f"c{stage}_{index}"
            skip = prev
            if index == 0:
                skip = name + "_skip"
                yield Conv(skip, prev, key + ".downsample.0", h, w, c, 4 * n, 1, stride, key + ".downsample.1")
            yield Conv(name + "_a", prev, key + ".conv1", h, w, c, n, norm=key + ".bn1", relu=True)
            yield Conv(name + "_b", name + "_a", key + ".conv2", h, w, n, n, 3, stride, key + ".bn2", relu=True)
            h, w, c = h // stride, w // stride, 4 * n
            prev = name if index + 1 < blocks else f"c{stage}"
            yield Conv(prev, name + "_b", key + ".conv3", h, w, n, c, norm=key + ".bn3", add=skip, relu=True)
    for i in reversed(range(4)):
        h, w = LEVELS[i]
        lateral = f"l{i + 2}"
        # The top-down input is the merged lateral before smoothing.
        yield Conv(lateral, f"c{i + 2}", f"img_neck.lateral_convs.{i}.conv", h, w, 256 << i, 256, add=f"l{i + 3}" if i < 3 else "")
        yield Conv(f"p{i + 2}", lateral, f"img_neck.fpn_convs.{i}.conv", h, w, 256, 256, 3)


def read_layer(directory, layer):
    with np.load(Path(directory) / f"{layer.name}.npz") as f:
        if set(f.files) != {"weight", "bias"}:
            raise ValueError(f"Expected weights and bias for {layer.name}")
        w, b = f["weight"], f["bias"]
    shape = (layer.outputs, layer.channels, layer.size, layer.size)
    if w.shape != shape or b.shape != (layer.outputs,) or w.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError(f"Expected FP32 {shape} filter and {layer.outputs} biases for {layer.name}")
    return w, b


def fold(weight, gamma, beta, mean, var):
    """Absorb inference BatchNorm (epsilon 1e-5) into a bias-free convolution."""
    scale = gamma / np.sqrt(var + np.float32(1e-5))
    return weight * scale[:, None, None, None], beta - mean * scale


def convert(checkpoint, destination):
    """Map the original CPU checkpoint and export one OIHW layer at a time."""
    import torch

    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")["state_dict"]
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    def read(key, shape):
        tensor = state.pop(key)
        if tuple(tensor.shape) != shape or tensor.dtype != torch.float32:
            raise ValueError(f"Unexpected parameter {key}: {tensor.dtype} {tensor.shape}")
        return tensor.numpy()

    for layer in image_graph():
        n = layer.outputs
        weight = read(layer.key + ".weight", (n, layer.channels, layer.size, layer.size))
        if layer.norm:
            weight, bias = fold(
                weight, *(read(f"{layer.norm}.{suffix}", (n,)) for suffix in ("weight", "bias", "running_mean", "running_var"))
            )
        else:
            bias = read(layer.key + ".bias", (n,))
        if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
            raise ValueError(f"Non-finite weights for {layer.name}")
        np.savez(destination / f"{layer.name}.npz", weight=weight, bias=bias)
    extra = [k for k in state if k.startswith(("img_neck.", "img_backbone.")) and not k.endswith(".num_batches_tracked")]
    if extra:
        raise ValueError(f"Unexpected encoder parameters: {extra}")
