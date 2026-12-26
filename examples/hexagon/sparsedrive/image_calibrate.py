"""Calibrate static activation ranges using preprocessed nuScenes mini-train views."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from .image import RGB_MEAN, RGB_STD, image_graph, quant_range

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
def activations(weights, rgb, *, endpoints=False, observe=None):
    if endpoints:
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
        elif endpoints or not l.name.startswith("p"):
            yield l.name, y
        future = {name for later in layers[index + 1 :] for name in (later.source, later.add)}
        features = {key: v for key, v in features.items() if key in future}


def calibrate(weights, views, *, endpoints=False, channels=None):
    """Optionally collect per-channel means and absolute peaks in this pass."""
    ranges = {}
    means, peaks = {}, {}
    count = 0
    for rgb in views:
        for key, tensor in activations(weights, rgb, endpoints=endpoints):
            lo, hi = ranges.get(key, (0.0, 0.0))
            lower, upper = torch.aminmax(tensor)
            if not np.isfinite([float(lower), float(upper)]).all():
                raise ValueError(f"Non-finite activation {key}")
            ranges[key] = min(lo, float(lower)), max(hi, float(upper))
            if channels is not None:
                means[key] = means.get(key, 0) + tensor.mean((0, 2, 3)).numpy().astype(np.float64)
                peaks[key] = np.maximum(peaks.get(key, 0), tensor.abs().amax((0, 2, 3)).numpy())
        count += 1
    if channels is not None:
        if not count:
            raise ValueError("Expected training views")
        channels.update(means={key: total / count for key, total in means.items()}, peaks=peaks)
    return ranges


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


def clipped_ranges(weights, views, ranges, *, endpoints=False):
    """Second pass on the same training split. Stream one activation at a time."""
    counts = {name: np.zeros(4096, np.float64) for name in ranges}
    for rgb in views:
        for name, values in activations(weights, rgb, endpoints=endpoints):
            counts[name] += torch.histc(values, len(counts[name]), *ranges[name]).numpy()
    return {name: clip_histogram(hist, *ranges[name]) for name, hist in counts.items()}


def equalize(ranges, peaks, *, fp16_stem=False):
    """Use one positive factor per channel on every branch of a lateral sum."""
    bounds = ranges.copy()
    factors = {}
    groups = [[name] for name in ranges if name.endswith(("_a", "_b"))]
    if not fp16_stem:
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


def correct_bias(weight, bias, mean, sx, sy, add):
    """Cancel the expected dot-product error for a spatially constant mean."""
    step = np.maximum(abs(weight).max((1, 2, 3)).astype(np.float64) / 127, sy / sx * 2.0**-18)
    sw = step[:, None, None, None]
    delta = weight - np.rint(weight / sw) * sw
    corrected = bias + delta.sum((2, 3)) @ mean
    return converter_bias(corrected, step, sx, sy, add)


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
    from .image_fit import fit_layer

    weight = weight / RGB_STD[None, :, None, None]
    fitted, bias, step = fit_layer(weight, bias, stats, RGB_STD, 1.0, sy, False)
    codes = np.rint(fitted / step[:, None, None, None])
    # Subtract the mean in dot-product units. Use the rounded HMX scale
    # here because the converter divides this bias by that same scale.
    fraction, exponent = np.frexp(step / sy)
    actual = np.ldexp(np.rint(fraction * 2048) / 2048, exponent)
    bias = converter_bias(bias, step, 1.0, sy, False)
    return fitted, (bias - (codes.sum((2, 3)) @ RGB_MEAN) * actual * sy).astype(np.float32)


def balance(weights, output, ranges, means, peaks, *, fp16_stem=False, patches=None, pixel_stem=False):
    """Keep the transformed filters and their corresponding byte scales together."""
    if pixel_stem and (patches is None or fp16_stem):
        raise ValueError("A pixel stem requires fitted byte weights")
    if set(ranges) != set(peaks) or set(means) != set(peaks):
        raise ValueError("Calibrate all activations with --endpoints")
    bounds, factors = equalize(ranges, peaks, fp16_stem=fp16_stem)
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
        mean = means[layer.source]
        if layer.source in factors:
            scale = factors[layer.source]
            weight /= scale[None, :, None, None]
            mean = mean * scale
        if name in factors:
            scale = factors[name]
            weight *= scale[:, None, None, None]
            bias *= scale
        if layer.name == "stem" and pixel_stem:
            weight, bias = fit_pixel_stem(weight, bias, patches.pop(layer.name), quant["pool"][0])
            del bounds["rgb"]
            bounds["pixel_rgb"] = [0, 255]
        elif layer.name != "stem" or not fp16_stem:
            sx, sy = quant[layer.source][0], quant[name][0]
            if patches is None:
                bias = correct_bias(weight, bias, mean, sx, sy, bool(layer.add))
            else:
                from .image_fit import fit_layer

                weight, bias, step = fit_layer(weight, bias, patches.pop(layer.name), factors.get(layer.source), sx, sy, bool(layer.add))
                bias = converter_bias(bias, step, sx, sy, bool(layer.add))
        np.savez(dest / path, weight=weight, bias=bias)
    return bounds


def fit_statistics(weights, directory):
    """Keep the original range calibration and fit weights on four frames per scene."""
    from .image_fit import PatchStats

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip", action="store_true", help="Use a second training pass to fit histogram clipping ranges")
    parser.add_argument("--endpoints", action="store_true", help="Include RGB and the four pyramid outputs for byte I/O")
    export = parser.add_mutually_exclusive_group()
    export.add_argument(
        "--balance", type=Path, metavar="DIR", help="Export balanced direct byte weights to DIR. Includes --clip and --endpoints."
    )
    export.add_argument(
        "--fit", type=Path, metavar="DIR", help="Balance and fit all-byte weights on 192 views. Includes --clip and --endpoints."
    )
    parser.add_argument("--fp16-stem", action="store_true", help="With --balance, preserve the original stem and pool scale")
    parser.add_argument("--pixel-stem", action="store_true", help="With --fit, fold RGB normalization into the byte stem")
    args = parser.parse_args()
    if args.pixel_stem and not args.fit:
        parser.error("--pixel-stem requires --fit")
    if args.fp16_stem and not args.balance:
        parser.error("--fp16-stem requires --balance")
    torch.set_num_threads(1)
    destination = args.balance or args.fit
    channels = {} if destination else None
    endpoints = args.endpoints or destination is not None
    result = calibrate(args.weights, training_views(args.directory), endpoints=endpoints, channels=channels)
    if args.clip or destination:
        result = clipped_ranges(args.weights, training_views(args.directory), result, endpoints=endpoints)
    if destination:
        patches = None
        if args.fit:
            torch.set_num_threads(2)
            patches = fit_statistics(args.weights, args.directory)
        result = balance(
            args.weights, destination, result, fp16_stem=args.fp16_stem, patches=patches, pixel_stem=args.pixel_stem, **channels
        )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
