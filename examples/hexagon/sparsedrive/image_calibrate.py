"""Calibrate static activation ranges using preprocessed nuScenes mini-train views."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from .image import image_graph

TRAIN = {"0061", "0553", "0655", "0757", "0796", "1077", "1094", "1100"}


def training_views(directory):
    """One preprocessed six-view frame per mini-train scene."""
    files = {}
    for path in Path(directory).glob("cal_*.raw"):
        match = re.fullmatch(r"cal_(\d{4})_([0-5])\.raw", path.name)
        if not match or match[1] not in TRAIN:
            raise ValueError(f"Unexpected calibration file {path}")
        files[match[1], int(match[2])] = path
    if len(files) != 6 * len(TRAIN):
        raise ValueError("Expected all 48 mini-train views")
    for key in sorted(files):
        data = np.fromfile(files[key], dtype="<f4").reshape(256, 704, 3)
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite input {files[key]}")
        yield torch.from_numpy(data).permute(2, 0, 1).unsqueeze(0)


@torch.inference_mode()
def activations(weights, rgb, *, endpoints=False):
    if endpoints:
        yield "rgb", rgb
    features = {"rgb": rgb}
    layers = list(image_graph())
    for index, l in enumerate(layers):
        with np.load(Path(weights) / f"{l.name}.npz") as f:
            w, b = torch.from_numpy(f["weight"]), torch.from_numpy(f["bias"])
        y = F.conv2d(features[l.source], w, b, l.stride, l.size // 2)
        if l.add:
            other = features[l.add]
            y += F.interpolate(other, scale_factor=2, mode="nearest") if l.name.startswith("l") else other
        if l.relu:
            y.relu_()
        features[l.name] = y
        if l.name == "stem":
            features["pool"] = F.max_pool2d(y, 3, 2, 1)
            yield "pool", features["pool"]
        elif endpoints or not l.name.startswith("p"):
            yield l.name, y
        future = {name for later in layers[index + 1 :] for name in (later.source, later.add)}
        features = {key: v for key, v in features.items() if key in future}


def calibrate(weights, views, *, endpoints=False):
    ranges = {}
    for rgb in views:
        for key, tensor in activations(weights, rgb, endpoints=endpoints):
            lo, hi = ranges.get(key, (0.0, 0.0))
            lower, upper = torch.aminmax(tensor)
            if not np.isfinite([float(lower), float(upper)]).all():
                raise ValueError(f"Non-finite activation {key}")
            ranges[key] = min(lo, float(lower)), max(hi, float(upper))
    return ranges


def clip_histogram(histogram, low, high):
    """Minimize squared activation error over candidate fractions of the observed range."""
    from .image_conv import quant_range

    centers = low + (np.arange(len(histogram)) + 0.5) * (high - low) / len(histogram)
    best_cost = np.inf
    best = (low, high)
    for ratio in np.linspace(0.25, 1.0, 121):
        bounds = low * ratio, high * ratio
        scale, zero = quant_range(*bounds)
        codes = np.clip(np.rint(centers / scale) + zero, 0, 255)
        residual = (codes - zero) * scale - centers
        cost = np.sum(histogram * residual**2)
        if cost < best_cost:
            best_cost = cost
            best = bounds
    return best


def clipped_ranges(weights, views, ranges, *, endpoints=False):
    """Second pass on the same training split. Stream one activation at a time."""
    counts = {name: np.zeros(4096, np.float64) for name in ranges}
    for rgb in views:
        for name, values in activations(weights, rgb, endpoints=endpoints):
            counts[name] += torch.histc(values, len(counts[name]), *ranges[name]).numpy()
    return {name: clip_histogram(hist, *ranges[name]) for name, hist in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip", action="store_true", help="Use a second training pass to fit histogram clipping ranges")
    parser.add_argument("--endpoints", action="store_true", help="Include RGB and the four pyramid outputs for byte I/O")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = calibrate(args.weights, training_views(args.directory), endpoints=args.endpoints)
    if args.clip:
        result = clipped_ranges(args.weights, training_views(args.directory), result, endpoints=args.endpoints)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
