"""Direct byte outputs for the image stem, residuals and pyramid."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image_hmx import direct_coefficients, direct_data  # noqa: E402


def test_hmx_exponents_and_bias():
    # Halfway bias makes truncation into rounding, including at a nonzero zero point.
    m = np.arange(1024)
    scale = (1024 + m) / 16384.0
    offset = np.linspace(-12, 12, len(m))
    data = direct_coefficients(scale, offset)
    config = np.frombuffer(data, "<i4").reshape(-1, 4, 32).transpose(1, 0, 2).reshape(4, -1)
    np.testing.assert_array_equal(config[0], (20 << 10) + m)
    np.testing.assert_array_equal(config[1], np.rint((offset + 0.5) / scale))
    with pytest.raises(ValueError):
        direct_coefficients(np.zeros(32), np.ones(32))


def test_rgb_padding_and_shortcut():
    w = np.zeros((64, 3, 7, 7), np.float32)
    w[:, 0, 1, 1] = 1
    data = direct_data(w, np.zeros(64), (0.01, 77), (0.01, 128))
    codes = np.frombuffer(data, "i1", count=64 * 160).reshape(1, 5, 2, 8, 32, 4).transpose(0, 2, 4, 1, 3, 5).reshape(64, 160)
    assert np.all(codes[:, 24] == 127) and np.count_nonzero(codes) == 64
    config = np.frombuffer(data, "<i4", offset=64 * 160).reshape(2, 4, 32)
    scale = np.ldexp(1 + (config[:, 0] & 1023) / 1024.0, (config[:, 0] >> 10) - 24)
    np.testing.assert_array_equal(config[:, 1], np.rint((128 - 77 + 0.5) / scale))
    data = direct_coefficients(np.full(64, 1 / 512), np.zeros(64), 1.25)
    assert len(data) == 20 * 64 + 2048
    assert np.frombuffer(data, "<i4", offset=20 * 64, count=1)[0] == 10240
    with pytest.raises(ValueError):
        direct_coefficients(np.full(64, 1 / 512), np.zeros(64), 4.0)
