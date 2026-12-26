"""Calibrate static activation ranges using preprocessed nuScenes mini-train views."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from .frames import TRAIN
from .image import RGB_MEAN, RGB_STD, convert, image_graph, quant_range
from .image_fit import PatchStats, fit_layer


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
def activations(weights, rgb, *, observe=None):
    yield "rgb", rgb
    features = {"rgb": rgb}
    layers = list(image_graph())
    for index, l in enumerate(layers):
        if observe is not None:
            observe(l, features[l.source])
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
        else:
            yield l.name, y
        future = {name for later in layers[index + 1 :] for name in (later.source, later.add)}
        features = {key: v for key, v in features.items() if key in future}


def calibrate(weights, views):
    """Collect activation bounds and per-channel peaks for equalization."""
    ranges = {}
    peaks = {}
    count = 0
    for rgb in views:
        for key, tensor in activations(weights, rgb):
            lo, hi = ranges.get(key, (0.0, 0.0))
            lower, upper = torch.aminmax(tensor)
            if not np.isfinite([float(lower), float(upper)]).all():
                raise ValueError(f"Non-finite activation {key}")
            ranges[key] = min(lo, float(lower)), max(hi, float(upper))
            peaks[key] = np.maximum(peaks.get(key, 0), tensor.abs().amax((0, 2, 3)).numpy())
        count += 1
    if not count:
        raise ValueError("Expected training views")
    return ranges, peaks


def clip_histogram(histogram, low, high):
    """Minimize squared activation error over candidate fractions of the observed range."""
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


def clipped_ranges(weights, views, ranges):
    """Second pass on the same training split. Stream one activation at a time."""
    counts = {name: np.zeros(4096, np.float64) for name in ranges}
    for rgb in views:
        for name, values in activations(weights, rgb):
            counts[name] += torch.histc(values, len(counts[name]), *ranges[name]).numpy()
    return {name: clip_histogram(hist, *ranges[name]) for name, hist in counts.items()}


def equalize(ranges, peaks):
    """Use one positive factor per channel on every branch of a lateral sum."""
    bounds = ranges.copy()
    factors = {}
    groups = [[name] for name in ranges if name.endswith(("_a", "_b"))]
    groups.append(["pool"])
    groups.append([f"l{i}" for i in range(2, 6)])
    for names in groups:
        # Keep the stem in its native units. Normalize the residual and lateral
        # peaks by their fitted ranges before applying the floor.
        if names == ["pool"]:
            relative = peaks["pool"]
        else:
            relative = np.maximum.reduce([peaks[n] / np.float32(max(map(abs, ranges[n]))) for n in names])
        target = np.median(relative)
        if target == 0:
            continue
        scale = np.sqrt(target / np.maximum(relative, 1e-5)).clip(0.25, 4.0)
        for name in names:
            factors[name] = scale
            peak = peaks[name]
            if peak.max():
                ratio = float((peak * scale).max() / peak.max())
                bounds[name] = [a * ratio for a in ranges[name]]
    return bounds, factors


def converter_bias(corrected, step, sx, sy, add):
    """Compensate the final rounding of the direct byte path."""
    if add:
        # The final shift rounds sums with five fractional bits half up.
        corrected -= sy / 64
    else:
        # HMX truncates to four fractional bits before the mantissa multiply.
        scale = step * (sx / sy)
        mantissa = np.ldexp(scale, -np.floor(np.log2(scale)).astype(np.int64))
        corrected += mantissa * (sy / 32)
    return corrected.astype(np.float32)


def fit_pixel_stem(weight, bias, stats, sy):
    """Fit centered pixel patches, then absorb RGB centering into the HMX bias."""
    weight = weight / RGB_STD[None, :, None, None]
    fitted, bias, step = fit_layer(weight, bias, stats, RGB_STD, 1.0, sy, False)
    codes = np.rint(fitted / step[:, None, None, None])
    # Subtract the mean in dot-product units. Use the rounded HMX scale
    # here because the converter divides this bias by that same scale.
    fraction, exponent = np.frexp(step / sy)
    actual = np.ldexp(np.rint(fraction * 2048) / 2048, exponent)
    bias = converter_bias(bias, step, 1.0, sy, False)
    return fitted, (bias - (codes.sum((2, 3)) @ RGB_MEAN) * actual * sy).astype(np.float32)


def balance(weights, output, ranges, peaks, patches):
    """Keep transformed filters and their corresponding byte scales together."""
    if set(ranges) != set(peaks):
        raise ValueError("Calibrate all activations")
    bounds, factors = equalize(ranges, peaks)
    quant = {name: quant_range(*v) for name, v in bounds.items()}
    dest = Path(output)
    if dest.resolve() == Path(weights).resolve():
        raise ValueError("Use a separate directory for the transformed weights")
    dest.mkdir(parents=True, exist_ok=True)
    for layer in image_graph():
        name = "pool" if layer.name == "stem" else layer.name
        path = f"{layer.name}.npz"
        with np.load(Path(weights) / path) as data:
            weight, bias = data["weight"], data["bias"]
        if layer.source in factors:
            scale = factors[layer.source]
            weight /= scale[None, :, None, None]
        if name in factors:
            scale = factors[name]
            weight *= scale[:, None, None, None]
            bias *= scale
        if layer.name == "stem":
            weight, bias = fit_pixel_stem(weight, bias, patches.pop(layer.name), quant["pool"][0])
            del bounds["rgb"]
            bounds["pixel_rgb"] = [0, 255]
        else:
            sx, sy = quant[layer.source][0], quant[name][0]
            weight, bias, step = fit_layer(weight, bias, patches.pop(layer.name), factors.get(layer.source), sx, sy, bool(layer.add))
            bias = converter_bias(bias, step, sx, sy, bool(layer.add))
        np.savez(dest / path, weight=weight, bias=bias)
    return bounds


def fit_statistics(weights, directory):
    """Keep the original range calibration and fit weights on four frames per scene."""
    generator = torch.Generator().manual_seed(2001)
    stats = {layer.name: PatchStats(layer) for layer in image_graph()}

    def observe(layer, x):
        stats[layer.name].add(layer, x, generator)

    for folder in ("", "1", "3", "7"):
        for rgb in training_views(directory / folder):
            for _ in activations(weights, rgb, observe=observe):
                pass
    for layer_stats in stats.values():
        del layer_stats.windows
    return stats


def export(checkpoint, directory, output):
    with TemporaryDirectory() as tmp:
        torch.set_num_threads(1)
        convert(checkpoint, tmp)
        ranges, peaks = calibrate(tmp, training_views(directory))
        ranges = clipped_ranges(tmp, training_views(directory), ranges)
        torch.set_num_threads(2)
        patches = fit_statistics(tmp, directory)
        result = balance(tmp, output, ranges, peaks, patches)
        (output / "byte_ranges.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.directory, args.output)
