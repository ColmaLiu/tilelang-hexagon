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
