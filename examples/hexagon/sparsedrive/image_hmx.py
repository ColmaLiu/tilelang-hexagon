"""Column parameters for saturated HMX stores and signed shortcut sums."""

from pathlib import Path
import numpy as np

HMX = Path(__file__).with_suffix(".h").read_text()


def direct_coefficients(scale, bias, skip=0):
    """Encode a multiplier and a bias in accumulator units for each output."""
    scale = np.asarray(scale, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if not np.all((scale >= 2.0**-18) & (scale < 1)) or not np.isfinite(bias).all():
        raise ValueError("Unrepresentable HMX scale or bias")
    exponent = np.floor(np.log2(scale)).astype(np.int64)
    if skip:
        shift = np.maximum(0, -exponent - 6)
        gain = np.rint(np.ldexp(scale, shift + 20)).clip(0, 32767).astype("<i2")
        factor = round(skip * 8192)
        if not 0 < factor < 32768 or (scale > 1 / 32).any():
            raise ValueError("Unrepresentable shortcut ratio")
        # Add 32768 so both byte planes are unsigned. Undo the offset with
        # one XOR before applying the remaining halfword multiplier.
        offset = np.rint(bias / scale + (32768.5 * (1 << shift)))
        word = (24 - shift) << 10
        params = (word, offset, word - (8 << 10), offset)
        tail = np.repeat(gain, 2).tobytes() + np.array([factor], "<i4").tobytes() + bytes(2044)
    else:
        word = ((exponent + 24) << 10) + np.rint((np.ldexp(scale, -exponent) - 1) * 1024).astype(np.int64)
        actual = np.ldexp(1 + (word & 1023) / 1024.0, (word >> 10) - 24)
        # The converter truncates to four fractional bits before multiplication.
        offset = np.rint((bias + 0.5) / actual)
        zeros = np.zeros_like(word)
        params = (word, offset, zeros, zeros)
        tail = b""
    if np.max(np.abs(offset)) >= 2**30:
        raise ValueError("HMX bias too large for this convolution")
    return np.stack(params).reshape(4, -1, 32).transpose(1, 0, 2).astype("<i4").tobytes() + tail


def direct_data(weight, bias, src, dst, other=None):
    sx, zx = src
    sy, zy = dst
    skip, zs = (other[0] / sy, other[1]) if other else (0, 0)
    n = len(bias)
    data = weight.transpose(0, 2, 3, 1).reshape(n, -1)
    if data.shape[1] % 32:
        data = np.pad(data, ((0, 0), (0, -data.shape[1] % 32)))
    # A few folded BatchNorm channels have effectively zero gain. Bound
    # their accumulator bias by imposing a minimum weight step.
    sw = np.maximum(np.abs(data).max(1).astype("d") / 127, sy / sx * 2.0**-18)
    codes = np.rint(data / sw[:, None]).astype(np.int8)
    scale = np.maximum(sw * (sx / sy), 2.0**-18)
    offset = bias.astype("d") / sy + zy - skip * zs - codes.sum(1) * zx * scale
    panel = codes.reshape(n // 64, 2, 32, -1, 8, 4).transpose(0, 3, 1, 4, 2, 5)
    return panel.tobytes() + direct_coefficients(scale, offset, skip)
