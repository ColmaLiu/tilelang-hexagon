"""Offline equalization and channel bias correction for the direct byte encoder."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image_calibrate import balance, correct_bias, equalize  # noqa: E402


def test_shared_lateral_scale():
    ranges = {name: [-4, 6] for name in ("l2", "l3", "l4", "l5", "p3", "c4_1_a", "c4", "pool")}
    peaks = {name: np.array([0, 1, 4, 16], dtype="f") for name in ranges}
    peaks["l4"] = np.array([0, 3, 1, 1], dtype="f")
    bounds, scales = equalize(ranges, peaks)
    assert ranges["l2"] == [-4, 6]
    for name in ("l3", "l4", "l5"):
        np.testing.assert_array_equal(scales[name], scales["l2"])
    assert min(scales["l2"]) > 0
    assert bounds["l2"][1] < ranges["l2"][1]
    assert scales["l2"][1] > scales["l2"][-1]
    assert "p3" not in scales and "c4" not in scales
    # The consumer of a sum divides each input column by the shared factor.
    x = np.array([1, 2, 3, 4])
    other = np.array([4, 3, 2, 1])
    weight = np.arange(8).reshape(2, 4)
    y = (weight / scales["l3"]) @ (x * scales["l3"] + other * scales["l4"])
    np.testing.assert_allclose(y, weight @ (x + other))


def test_bias_after_quantization():
    weight = np.array([[127, 0.4], [-0.7, 127]], dtype="f").reshape(2, 2, 1, 1) / 256
    mean = np.array([3.0, 5.0])
    bias = np.array([1.0, 2.0])
    expected = weight.reshape(2, 2) @ mean + bias
    rounded = np.rint(weight.reshape(2, 2) * 256) / 256
    for add, error in [(True, 1 / 64), (False, -1 / 32)]:
        result = correct_bias(weight, bias, mean, 1, 1, add)
        np.testing.assert_allclose(rounded @ mean + result + error, expected)


def test_reject_incomplete_calibration(tmp_path):
    peaks = {"pool": np.ones(64), "rgb": np.ones(3)}
    with pytest.raises(ValueError, match="endpoints"):
        balance(tmp_path, tmp_path, {"pool": (0.0, 1.0)}, peaks, peaks)


def test_calibration_statistics(monkeypatch):
    import torch
    from sparsedrive import image_calibrate

    def features(_, rgb, *, endpoints):
        assert endpoints
        yield "rgb", rgb

    monkeypatch.setattr(image_calibrate, "activations", features)
    values = torch.tensor([[[[1.0, -3.0]], [[2.0, 6.0]]]])
    channels = {}
    ranges = image_calibrate.calibrate(None, [values, values * 2], endpoints=True, channels=channels)
    assert ranges == {"rgb": (-6, 12)}
    np.testing.assert_array_equal(channels["means"]["rgb"], [-1.5, 6.0])
    np.testing.assert_array_equal(channels["peaks"]["rgb"], [6, 12])
    assert image_calibrate.calibrate(None, [values, values * 2], endpoints=True) == ranges


def test_fp16_stem_calibration(tmp_path, monkeypatch):
    from sparsedrive import image_calibrate

    stem = next(iter(image_calibrate.image_graph()))
    monkeypatch.setattr(image_calibrate, "image_graph", lambda: [stem])
    weight = np.arange(12, dtype="f").reshape(4, 3, 1, 1)
    bias = np.ones(4, dtype="f")
    np.savez(tmp_path / "stem.npz", weight=weight, bias=bias)
    ranges = {name: [0, 16] for name in ("rgb", "pool", "c2_1_a", "l2", "l3", "l4", "l5")}
    peaks = {name: np.array([1, 2, 4, 16], dtype="f") for name in ranges}
    peaks["rgb"] = np.ones(3, dtype="f")
    out = tmp_path / "balanced"
    bounds = balance(tmp_path, out, ranges, peaks, peaks, fp16_stem=True)
    assert bounds["pool"] == ranges["pool"]
    assert bounds["l2"] != ranges["l2"] and bounds["c2_1_a"] != ranges["c2_1_a"]
    with np.load(out / "stem.npz") as actual:
        np.testing.assert_array_equal(actual["weight"], weight)
        np.testing.assert_array_equal(actual["bias"], bias)
    assert equalize(ranges, peaks)[0]["pool"] != ranges["pool"]


def test_output_aware_rounding():
    import torch
    from sparsedrive.image_fit import fit_codes

    rng = torch.Generator().manual_seed(41)
    # Correlated patches, spanning two update blocks. Include a zero-gain output.
    inputs = torch.randn(512, 12, generator=rng) @ torch.randn(12, 128, generator=rng)
    weights = torch.randn(16, 128, generator=rng) / 128
    weights[0].zero_()
    weights[1] *= 1e-4
    inputs -= inputs.mean(0)
    cov = inputs.T @ inputs / len(inputs)
    floor = 2.0**-18
    codes, step = fit_codes(weights, cov, floor)
    again, scales = fit_codes(weights, cov, floor)
    assert torch.equal(codes, again) and torch.equal(step, scales)
    assert codes.dtype == torch.int8 and codes.min() >= -127 and codes.max() <= 127
    assert (step >= floor).all() and not codes[0].any()
    original = (weights.abs().amax(1) / 127).clamp_min(floor)
    baseline = (weights / original[:, None]).round() * original[:, None]
    fitted = codes * step[:, None]

    def loss(w):
        return ((w - weights) @ inputs.T).square().sum(1)

    assert torch.all(loss(fitted) <= loss(baseline) + 1e-12)
    assert loss(fitted).sum() < loss(baseline).sum()
    torch.testing.assert_close((fitted.abs().amax(1) / 127).clamp_min(floor), step, rtol=1e-6, atol=0)


def test_fit_layer_padding_and_bias():
    import torch
    from torch.nn import functional as F
    from sparsedrive.image import Conv
    from sparsedrive.image_fit import PatchStats, fit_layer

    layer = Conv("sample", "rgb", "sample", 6, 8, 3, 8, size=3, stride=2)
    rng = torch.Generator().manual_seed(3)
    x = torch.randn(8, 3, 6, 8, generator=rng) + 1
    scales = np.array([2.0, 1.0, 0.5], dtype=np.float32)
    stats = PatchStats(layer)
    with pytest.raises(ValueError, match="complete batches"):
        stats.moments(None)
    for sample in x.split(1):
        stats.add(layer, sample, rng)
    # All sites fit in the sample. Verify window order, padded borders and channel balancing.
    inputs = x * torch.from_numpy(scales)[None, :, None, None]
    windows = F.unfold(inputs, 3, padding=1, stride=2).transpose(1, 2).reshape(-1, 3, 9).transpose(1, 2).flatten(1)
    mean, cov = stats.moments(scales)
    torch.testing.assert_close(mean, windows.double().mean(0))
    centered = windows - windows.mean(0)
    torch.testing.assert_close(cov, centered.T @ centered / len(centered))
    weight = torch.randn(8, 3, 3, 3, generator=rng) / 16
    bias = torch.randn(8, generator=rng)
    fitted, offset, step = fit_layer(weight.numpy(), bias.numpy(), stats, scales, 1.0, 1.0, False)
    assert fitted.shape == weight.shape and fitted.dtype == offset.dtype == np.float32
    np.testing.assert_allclose(np.max(abs(fitted), axis=(1, 2, 3)) / 127, step, rtol=1e-6)
    truth = F.conv2d(inputs, weight, bias, stride=2, padding=1)
    result = F.conv2d(inputs, torch.from_numpy(fitted), torch.from_numpy(offset), stride=2, padding=1)
    torch.testing.assert_close(result.mean((0, 2, 3)), truth.mean((0, 2, 3)), atol=1e-6, rtol=1e-6)
