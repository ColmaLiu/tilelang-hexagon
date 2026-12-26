"""Packed INT8 C4, with a bit-exact check against ordinary CPU convolutions."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image_c4 import C4, c4_kernel, fixed_point, native, parameters, unpack  # noqa: E402
from sparsedrive.image_conv import quant_range  # noqa: E402


def test_four_pixel_tiles():
    x = np.random.default_rng(0).integers(256, size=(2, 16, 44, 256), dtype=np.uint8)
    t = native(x)
    assert t.shape == (2, 11, 8, 16, 32, 4)
    np.testing.assert_array_equal(t[0, 1, 1, 0], x[0].reshape(-1, 256)[64:68, 32:64].T)
    np.testing.assert_array_equal(unpack(t, 16, 44, 256), x)


def test_fixed_point_bounds():
    codes = np.full((2, 2304), -127, dtype=np.int8)
    scale = np.array([0.001, 0.0001])
    mult, bias, skip, shift = fixed_point(codes, scale, np.array([10.0, -10.0]), 1.3).astype(np.int64)
    assert (mult > 0).all() and (mult <= 65535).all()
    assert (mult * 2304 * 127 * 255 + abs(bias) + skip * 255 < 2**31).all()
    assert (abs((1 << shift) * scale - mult) <= 0.5).all()
    with pytest.raises(ValueError):
        fixed_point(codes, np.ones(2) * 100, np.zeros(2), 1.0)


def c4_reference(x, weights, quant):
    import torch
    from torch.nn.functional import conv2d

    f = {"c3": torch.from_numpy(x).permute(0, 3, 1, 2).double()}
    for l in C4:
        with np.load(weights / f"{l.name}.npz") as params:
            w, b = params["weight"], params["bias"]
        sx, _ = quant[l.source]
        sy, zy = quant[l.name]
        ss, zs = quant[l.add] if l.add else (0, 0)
        sw = abs(w).max((1, 2, 3)) / 127
        sw[sw == 0] = 1
        codes = np.rint(w / sw[:, None, None, None])
        p = fixed_point(
            codes.reshape(l.outputs, -1), sw * np.float32(sx / sy), b / np.float32(sy) + np.float32(zy) - np.float32(ss / sy * zs), ss / sy
        )
        acc = conv2d(f[l.source], torch.from_numpy(codes).double(), stride=l.stride, padding=l.size // 2).long()
        mul, bias, skip, shift = [torch.from_numpy(v).long().view(1, -1, 1, 1) for v in p]
        raw = acc * mul + bias
        if l.add:
            raw += f[l.add].long() * skip
        f[l.name] = (raw >> shift).clamp(0, 255).double()
        if l.add:
            yield native(f[l.name].permute(0, 2, 3, 1).numpy().astype("uint8"))


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not all(os.getenv(k) for k in ("TL_SD_GOLDEN", "TL_SD_WEIGHTS", "TL_SD_RANGES")),
    reason="requires an authorized device, golden NPZ, folded weights and calibration ranges",
)
def test_packed_c4_device():
    from tilelang.hexagon.runtime.session import Session

    weights = Path(os.environ["TL_SD_WEIGHTS"])
    ranges = json.loads(Path(os.environ["TL_SD_RANGES"]).read_text())
    quant = {k: quant_range(*v) for k, v in ranges.items()}
    with np.load(os.environ["TL_SD_GOLDEN"]) as g:
        x = np.clip(np.rint(g["backbone.1"][:1].transpose(0, 2, 3, 1) / quant["c3"][0]), 0, 255).astype("uint8")
    expected = list(c4_reference(x, weights, quant))
    assert len(expected) == 6
    data = (native(x), *parameters(weights, ranges))
    with Session([(c4_kernel(), [3])]) as session:
        args = []
        for item in data:
            buf = session.buffer(item.nbytes)
            buf.write(item)
            args.append(buf)
        y = session.buffer(expected[-1].nbytes)
        for steps, target in enumerate(expected, 1):
            session.kernels[0](*args, y, steps)
            assert y.read() == target.tobytes()
