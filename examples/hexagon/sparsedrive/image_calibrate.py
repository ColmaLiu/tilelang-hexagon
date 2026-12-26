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
def activations(weights, rgb):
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
        elif not l.name.startswith("p"):
            yield l.name, y
        future = {name for later in layers[index + 1 :] for name in (later.source, later.add)}
        features = {key: v for key, v in features.items() if key in future}


def calibrate(weights, views):
    ranges = {}
    for rgb in views:
        for key, tensor in activations(weights, rgb):
            lo, hi = ranges.get(key, (0.0, 0.0))
            lower, upper = torch.aminmax(tensor)
            if not np.isfinite([float(lower), float(upper)]).all():
                raise ValueError(f"Non-finite activation {key}")
            ranges[key] = min(lo, float(lower)), max(hi, float(upper))
    return ranges


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = calibrate(args.weights, training_views(args.directory))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
