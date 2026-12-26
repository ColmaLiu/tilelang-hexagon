"""Packed INT8 tiles and camera offsets."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image import LEVELS  # noqa: E402
from sparsedrive.image_residual import fixed_point, native, unpack  # noqa: E402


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


@pytest.mark.parametrize("level", range(2, 6))
def test_padded_stage_geometry(level):
    from sparsedrive.image_residual import geometry
    from sparsedrive.image_pyramid import lateral_size

    h, w, n, c, projection, block = geometry(level)
    assert (h, w) == LEVELS[level - 2]
    assert projection <= block
    assert projection == (c + 16) * (4 * n + n)
    assert block == n * (4 * n + 16) + n * (9 * n + 16) + 4 * n * (n + 20) + 2048
    x = np.random.default_rng(1).integers(256, size=(1, h, w, 256), dtype=np.uint8)
    tiles = native(x)
    assert tiles.nbytes == lateral_size(level)
    np.testing.assert_array_equal(x, unpack(tiles, h, w, 256))
    if level == 5:
        assert not unpack(tiles, h, 24, 256)[:, :, 22:].any()


def test_camera_offsets():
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
    encoder.fn = range(9)
    encoder.stem = ()
    encoder.res = encoder.pyr = {i: () for i in range(2, 6)}
    encoder.rgb = Buffer(6 * encoder.rgb_bytes)
    encoder.arena = Buffer(6 * PIXELS * encoder.pixel_bytes)
    encoder.q = {name: (1.0, 0) for name in ("pixel_rgb", "pool", "l2", "l3", "l4", "l5")}
    encoder.backbone = {i: Buffer(6 * lateral_size(i) * (1 << (i - 2))) for i in range(2, 6)}
    encoder.scratch = [(Buffer(lateral_size(2)), Buffer(lateral_size(3))) for _ in range(2)]
    with pytest.raises(ValueError):
        encoder.stages(3)
    stages = [stage for i in range(3) for stage in encoder.stages(i)]
    assert [n for n, _ in stages] == ["stem", "c2", "c3", "c4"] * 3 + ["c5"] + ["p5", "p4", "p3", "p2"] * 3
    for rank, (_, owner, args) in enumerate(stages[12][1]):
        assert owner == rank
        for level, buf in ((4, args[0]), (5, args[1])):
            size = encoder.backbone[level].nbytes // 2
            assert buf == (encoder.backbone[level], rank * size, size)
    for view in range(3):
        for rank, (_, owner, args) in enumerate(stages[4 * view][1]):
            assert owner == rank
            assert args[0] == (encoder.rgb, (rank * 3 + view) * encoder.rgb_bytes, encoder.rgb_bytes)
        for step in range(4):
            for rank, (_, owner, args) in enumerate(stages[13 + 4 * view + step][1]):
                assert owner == rank
                i = 3 - step
                buffer, offset, size = args[-2]
                assert buffer is encoder.arena
                assert offset == ((rank * 3 + view) * PIXELS + STARTS[i]) * encoder.pixel_bytes
                assert size == np.prod(LEVELS[i]) * encoder.pixel_bytes
                assert args[1][0] is not args[-3][0]
