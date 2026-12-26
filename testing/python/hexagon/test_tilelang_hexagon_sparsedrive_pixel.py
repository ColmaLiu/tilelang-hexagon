"""Pixel-exact stem inputs, calibration and per-channel border values."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))


def test_pixel_stem_roundtrip():
    from sparsedrive.image_stem8 import pack_rgb8, PIXEL_PADDING

    # Generate all byte values in each channel and keep the channels distinct.
    ramp = np.arange(256, dtype=np.uint8)
    pixels = np.stack((ramp, ramp[::-1], np.roll(ramp, 23)), -1)
    rgb = np.broadcast_to(pixels[None, :, None, :], (6, 256, 704, 3))
    x = (rgb - np.array([123.675, 116.28, 103.53], "f")) / np.array([58.395, 57.12, 57.375], "f")
    expected = x.copy()
    for image in (x.transpose(0, 3, 1, 2)[None], np.ascontiguousarray(x.transpose(0, 3, 1, 2)[None])):
        packed = pack_rgb8(image)
        assert packed.dtype == np.uint8 and packed.flags.c_contiguous
        np.testing.assert_array_equal(packed, rgb)
        np.testing.assert_array_equal(image[0].transpose(0, 2, 3, 1), expected)
    assert PIXEL_PADDING.to_bytes(3, "little") == bytes([124, 116, 104])


def test_pixel_stem_export(tmp_path, monkeypatch):
    import torch
    from sparsedrive import image_calibrate as cal
    from sparsedrive.image_fit import PatchStats
    from sparsedrive.image_hmx import direct_data

    stem = next(iter(cal.image_graph()))
    monkeypatch.setattr(cal, "image_graph", lambda: [stem])
    weights = np.zeros((64, 3, 7, 7), "f")
    # A single input per output is exactly representable by a signed peak code.
    idx = np.arange(64)
    weights[idx, idx % 3, 3, 3] = np.linspace(-0.5, 0.5, 64)
    bias = np.full(64, 0.9, "f")
    np.savez(tmp_path / "stem.npz", weight=weights, bias=bias)
    stats = PatchStats(stem)
    rng = torch.Generator().manual_seed(21)
    for _ in range(stats.batch_size):
        stats.add(stem, torch.randn(1, 3, 256, 704, generator=rng), rng)
    ranges = {name: [0, 2.55] for name in ("rgb", "pool", "l2", "l3", "l4", "l5")}
    peaks = {name: np.ones(64, "f") for name in ranges}
    peaks["rgb"] = np.ones(3, "f")
    dest = tmp_path / "pixel"
    out = cal.balance(tmp_path, dest, ranges, peaks, {"stem": stats})
    assert "rgb" not in out and out["pixel_rgb"] == [0, 255]
    assert "pixel_rgb" not in ranges and "rgb" in ranges
    with np.load(dest / "stem.npz") as p:
        buf = direct_data(p["weight"], p["bias"], (1, 0), (0.01, 0))
    bank = np.frombuffer(buf, "<i4", offset=64 * 160).reshape(2, 4, 32)
    word = bank[:, 0].flatten()
    offset = bank[:, 1].flatten()
    for value in (0, 73, 255):
        dot = value * np.sign(weights[idx, idx % 3, 3, 3]).astype(int) * 127
        out = ((((dot + offset) << 4) >> (24 - (word >> 10))) * (1024 + (word & 1023))) >> 14
        x = (value - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
        ref = (weights.sum((2, 3)) @ x + bias) * 100
        np.testing.assert_allclose(out.clip(0, 255), ref.clip(0, 255), atol=0.65, rtol=0)


@pytest.mark.parametrize("ranges", [{}, {"pixel_rgb": [0, 1]}, {"pixel_rgb": [0, 255], "rgb": [0, 1]}])
def test_pixel_stem_requires_pixel_range(ranges):
    from sparsedrive.image_packed import PackedEncoder

    with pytest.raises(ValueError, match="Pixel RGB"):
        PackedEncoder(None, None, ranges)


def test_stem_worker_access():
    from tilelang.hexagon.runtime.session import lower_kernels
    from sparsedrive.image_stem8 import stem8

    source = lower_kernels([(stem8(), [2])])[0][1]
    assert "tl_parallel_for<tl_hmx_worker_scope" in source
    assert "#define TL_HEXAGON_USES_HMX 1" in source
    assert "sd_hmx_output(" in source


def test_pixel_weight_contract(tmp_path):
    from sparsedrive.image import image_graph, read_layer

    layer = next(image_graph())
    w, b = np.zeros((64, 3, 7, 7), "f"), np.zeros(64, "f")
    for invalid in (dict(weight=w, offset=b), dict(weight=w.astype("e"), bias=b), dict(weight=w, bias=b[:1])):
        np.savez(tmp_path / "stem.npz", **invalid)
        with pytest.raises(ValueError, match="stem"):
            read_layer(tmp_path, layer)
