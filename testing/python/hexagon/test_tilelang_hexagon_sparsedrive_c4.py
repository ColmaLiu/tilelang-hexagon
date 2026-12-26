"""Packed INT8 C4, with a bit-exact check against ordinary CPU convolutions."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image import image_graph, LEVELS  # noqa: E402
from sparsedrive.image_residual import fixed_point, native, parameters, residual, unpack  # noqa: E402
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


def quantized_reference(x, weights, quant, *, only_c4=False):
    """Use exact integral products and independent NCHW CPU convolutions."""
    import torch
    from torch.nn import functional as F

    f = {"c3" if only_c4 else "pool": torch.from_numpy(x).permute(0, 3, 1, 2).double()}
    layers = list(image_graph())[1:]
    for index, l in enumerate(layers):
        if only_c4 and not l.name.startswith("c4"):
            continue
        with np.load(weights / f"{l.name}.npz") as params:
            w, b = params["weight"], params["bias"]
        sx, zx = quant[l.source]
        sw = abs(w).max((1, 2, 3)) / 127
        sw[sw == 0] = 1
        codes = np.rint(w / sw[:, None, None, None])
        acc = F.conv2d(f[l.source] - zx, torch.from_numpy(codes).double(), stride=l.stride, padding=l.size // 2).long()
        if l.name.startswith("p"):
            scale = torch.from_numpy(sw * np.float32(sx)).view(1, -1, 1, 1)
            data = acc * scale.double() + torch.from_numpy(b).view(1, -1, 1, 1)
            yield l.name, data.permute(0, 2, 3, 1).numpy().astype("f")
            continue
        sy, zy = quant[l.name]
        ss, zs = quant[l.add] if l.add else (0, 0)
        params = fixed_point(
            codes.reshape(l.outputs, -1), sw * np.float32(sx / sy), b / np.float32(sy) + np.float32(zy) - np.float32(ss / sy * zs), ss / sy
        )
        mul, bias, skip, shift = [torch.from_numpy(v).long().view(1, -1, 1, 1) for v in params]
        raw = acc * mul + bias
        if l.add:
            other = f[l.add]
            if l.name.startswith("l"):
                other = F.interpolate(other, scale_factor=2, mode="nearest")
            raw += other.long() * skip
        f[l.name] = (raw >> shift).clamp(0, 255).double()
        if l.add and l.name.startswith("c") and (only_c4 or len(l.name) == 2):
            yield l.name, f[l.name].permute(0, 2, 3, 1).numpy().astype("uint8")
        live = {key for later in layers[index + 1 :] for key in (later.source, later.add)}
        f = {k: v for k, v in f.items() if k in live}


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
    expected = [native(data) for _, data in quantized_reference(x, weights, quant, only_c4=True)]
    assert len(expected) == 6
    data = (native(x), *parameters(weights, ranges))
    with Session([(residual(4), [3])]) as session:
        args = []
        for item in data:
            buf = session.buffer(item.nbytes)
            buf.write(item)
            args.append(buf)
        y = session.buffer(expected[-1].nbytes)
        for steps, target in enumerate(expected, 1):
            session.kernels[0](*args, y, steps)
            assert y.read() == target.tobytes()


@pytest.mark.parametrize("level", range(2, 6))
def test_padded_stage_geometry(level):
    from sparsedrive.image_residual import geometry
    from sparsedrive.image_pyramid import lateral_size

    h, w, n, c, projection, block = geometry(level)
    assert (h, w) == LEVELS[level - 2]
    assert projection <= block
    assert projection == (c + 16) * (4 * n + n)
    assert block == n * (4 * n + 16) + n * (9 * n + 16) + 4 * n * (n + 16)
    x = np.random.default_rng(1).integers(256, size=(1, h, w, 256), dtype=np.uint8)
    tiles = native(x)
    assert tiles.nbytes == lateral_size(level)
    np.testing.assert_array_equal(x, unpack(tiles, h, w, 256))
    if level == 5:
        assert not unpack(tiles, h, 24, 256)[:, :, 22:].any()


@pytest.mark.parametrize("byte", [False, True])
@pytest.mark.parametrize("rgb8", [False, True])
def test_camera_offsets(byte, rgb8):
    from sparsedrive.image_packed import PackedEncoder
    from sparsedrive.image import PIXELS, STARTS
    from sparsedrive.image_pyramid import lateral_size

    class Buffer:
        def __init__(self, size):
            self.nbytes = size

        def at(self, offset, size):
            assert offset % 128 == 0 and 0 < size <= self.nbytes - offset
            return self, offset, size

    encoder = PackedEncoder.__new__(PackedEncoder)
    encoder.dual = True
    encoder.batch_c5 = False
    encoder.pixel_bytes = 256 if byte else 512
    encoder.rgb8 = rgb8
    encoder.exact_stem = False
    encoder.rgb_bytes = 256 * 704 * 3 * (1 if rgb8 else 2)
    encoder.fn = range(9)
    encoder.stem = ()
    encoder.res = encoder.pyr = {i: () for i in range(2, 6)}
    encoder.rgb = Buffer(6 * encoder.rgb_bytes)
    encoder.arena = Buffer(6 * PIXELS * encoder.pixel_bytes)
    encoder.q = {name: (1.0, 0) for name in ("rgb", "pool", "l2", "l3", "l4", "l5")}
    encoder.backbone = {i: Buffer(6 * lateral_size(i) * (1 << (i - 2))) for i in range(2, 6)}
    encoder.scratch = [(Buffer(lateral_size(2)), Buffer(lateral_size(3))) for _ in range(2)]
    for first in range(3):
        stages = encoder.stages(first)
        assert [n for n, _ in stages] == ["stem", "c2", "c3", "c4", "c5", "p5", "p4", "p3", "p2"]
        for index, (name, ops) in enumerate(stages):
            for rank, (kernel, owner, args) in enumerate(ops):
                assert kernel == index and owner == rank
                if name == "stem":
                    _, offset, size = args[0]
                    assert size == encoder.rgb_bytes
                    assert offset == (first + 3 * rank) * size
                if name.startswith("p"):
                    i = int(name[1]) - 2
                    buffer, offset, size = args[-2]
                    assert buffer is encoder.arena
                    assert offset == ((first + 3 * rank) * PIXELS + STARTS[i]) * (256 if byte else 512)
                    assert size == np.prod(LEVELS[i]) * (256 if byte else 512)
                    assert args[1][0] is not args[-3][0]
    with pytest.raises(ValueError):
        encoder.stages(3)

    encoder.batch_c5 = True
    stages = [stage for i in range(3) for stage in encoder.stages(i)]
    assert [n for n, _ in stages] == ["stem", "c2", "c3", "c4"] * 3 + ["c5"] + ["p5", "p4", "p3", "p2"] * 3
    for rank, (_, owner, args) in enumerate(stages[12][1]):
        assert owner == rank
        for level, buf in ((4, args[0]), (5, args[1])):
            size = encoder.backbone[level].nbytes // 2
            assert buf == (encoder.backbone[level], rank * size, size)
    for view in range(3):
        for rank, (_, owner, args) in enumerate(stages[13 + 4 * view][1]):
            assert owner == rank
            assert args[-2][1] == ((rank * 3 + view) * PIXELS + STARTS[3]) * encoder.pixel_bytes


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not all(os.getenv(k) for k in ("TL_SD_GOLDEN", "TL_SD_WEIGHTS", "TL_SD_RANGES")),
    reason="requires an authorized device, golden NPZ, folded weights and calibration ranges",
)
def test_packed_view_device():
    import torch
    from torch.nn import functional as F
    from tilelang.hexagon.runtime.session import Session
    from sparsedrive.image_packed import PackedEncoder, packed_kernels
    from sparsedrive.image_encoder import pack_rgb

    weights = Path(os.environ["TL_SD_WEIGHTS"])
    ranges = json.loads(Path(os.environ["TL_SD_RANGES"]).read_text())
    with np.load(os.environ["TL_SD_GOLDEN"]) as g:
        image = pack_rgb(g["input.img"])[0]
    # Read a single camera. Release the board before running the CPU reference.
    results = {}
    with Session(packed_kernels()) as session:
        encoder = PackedEncoder(session, weights, ranges)
        encoder.rgb.write(image)
        stages = encoder.stages(0)
        for name, op in stages:
            session.pipeline([op], 1)
            assert 0 < session.last_run_seconds() < 0.040
            if name == "stem":
                pool = unpack(np.frombuffer(op[2][3].read(), np.uint8), 64, 176, 64)
            elif name.startswith("c"):
                i = int(name[1]) - 2
                results[name] = unpack(np.frombuffer(op[2][3].read(), np.uint8), *LEVELS[i], 256 << i)
            else:
                results[name] = np.frombuffer(op[2][5].read(), "<f2").reshape(1, *LEVELS[int(name[1]) - 2], 256)
    with np.load(weights / "stem.npz") as f:
        kernel = torch.from_numpy(f["weight"]).half().float()
        x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
        conv = F.conv2d(x, kernel, torch.from_numpy(f["bias"]), stride=2, padding=3).relu()
        target = F.max_pool2d(conv, 3, 2, 1).permute(0, 2, 3, 1).numpy()
    assert np.linalg.norm(pool * encoder.q["pool"][0] - target) / np.linalg.norm(target) < 0.02
    for name, ref in quantized_reference(pool, weights, encoder.q):
        got = results.pop(name)
        if name.startswith("p"):
            assert np.linalg.norm(got.astype("f") - ref) / np.linalg.norm(ref) < 0.002
        else:
            np.testing.assert_array_equal(got, ref)
    assert not results
