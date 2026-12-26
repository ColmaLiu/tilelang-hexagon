"""Direct byte outputs for the image stem, residuals and pyramid."""

import json
import os
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image import image_graph, LEVELS, STARTS  # noqa: E402
from sparsedrive.image_hmx import direct_coefficients, direct_data  # noqa: E402
from sparsedrive.image_residual import unpack  # noqa: E402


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


def hmx_reference(x, weights, quant):
    import torch
    from torch.nn import functional as F

    f = {"rgb": torch.from_numpy(x.copy()).permute(0, 3, 1, 2).double()}
    layers = list(image_graph())

    def column(values):
        return torch.from_numpy(np.asarray(values, dtype=np.int64)).reshape(1, -1, 1, 1)

    for i, l in enumerate(layers):
        with np.load(weights / f"{l.name}.npz") as data:
            w, b = data["weight"], data["bias"]
        pixels = l.name == "stem"
        sx, zx = quant["pixel_rgb"] if pixels else quant[l.source]
        sy, zy = quant["pool" if l.name == "stem" else l.name]
        ss, zs = quant[l.add] if l.add else (0, 0)
        ratio = ss / sy
        sw = np.maximum(abs(w).max((1, 2, 3)).astype("d") / 127, sy / sx * 2.0**-18)
        codes = np.rint(w / sw[:, None, None, None])
        scale = np.maximum(sw * (sx / sy), 2.0**-18)
        corr = codes.sum((1, 2, 3)) * zx
        offset = b.astype("d") / sy + zy - ratio * zs - corr * scale
        source, pad = f[l.source] - zx, l.size // 2
        if pixels:
            # Normalized zero corresponds to the RGB means in pixel coordinates.
            fill = column([124, 116, 104])
            source = F.pad(source - fill, (pad,) * 4) + fill
            pad = 0
        acc = F.conv2d(source, torch.from_numpy(codes).double(), stride=l.stride, padding=pad).long() + column(corr)
        e = np.floor(np.log2(scale)).astype(np.int64)
        if l.add:
            shift = np.maximum(0, -e - 6)
            gain = np.rint(np.ldexp(scale, shift + 20)).clip(0, 32767)
            factor = round(ratio * 8192)
            bias = np.rint(offset / scale + 32768.5 * (1 << shift))
            shifted = (acc + column(bias)) >> column(shift)
            signed = (shifted & 255) + ((shifted >> 8).clamp(0, 255) << 8) - 32768
            other = f[l.add]
            if l.name.startswith("l"):
                other = F.interpolate(other, scale_factor=2, mode="nearest")
            y = (((signed * column(gain) + 16384) >> 15) + ((other.long() * factor + 128) >> 8) + 16) >> 5
        else:
            word = np.rint(np.ldexp(scale, 10 - e)).astype(np.int64) + (e + 23) * 1024
            actual = np.ldexp(1 + (word & 1023) / 1024.0, (word >> 10) - 24)
            biased = acc + column(np.rint((offset + 0.5) / actual))
            y = (((biased << 4) >> column(24 - (word >> 10))) * column(1024 + (word & 1023))) >> 14
        if l.name == "stem":
            f["pool"] = F.max_pool2d(y.clamp(0, 255).double(), 3, 2, 1)
            yield "pool", f["pool"].permute(0, 2, 3, 1).numpy().astype("uint8")
            continue
        f[l.name] = y.clamp(0, 255).double()
        if len(l.name) == 2 and l.name[0] in "pc":
            yield l.name, f[l.name].permute(0, 2, 3, 1).numpy().astype("uint8")
        live = {key for later in layers[i + 1 :] for key in (later.source, later.add)}
        f = {key: v for key, v in f.items() if key in live}


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1"
    or os.getenv("TL_SD_DUAL") != "1"
    or not all(os.getenv(k) for k in ("TL_SD_FRAMES", "TL_SD_WEIGHTS")),
    reason="requires a dual cDSP board, a golden frame, fitted weights and pixel calibration",
)
def test_dual_dma_device():
    """Read both halves on both domains, then reuse the arena without a cache join."""
    from tilelang.hexagon import language as T
    from tilelang.hexagon.runtime.session import Session
    from sparsedrive.image import ARENA_SHAPE
    from sparsedrive.image_packed import PackedEncoder, packed_kernels
    from sparsedrive.image_stem8 import pack_rgb8

    ranges = json.loads((Path(os.environ["TL_SD_WEIGHTS"]) / "byte_ranges.json").read_text())
    rows, channels = ARENA_SHAPE
    tile = rows // 48
    assert tile * 48 == rows

    @T.prim_func
    def reader(X: T.Tensor((rows, channels), "uint8"), Y: T.Tensor((rows, channels), "uint8")):
        with T.Kernel(4, num_workers=4) as worker:
            T.annotate_dma_only(X, Y)
            data = T.alloc_shared((tile, channels), "uint8")
            for i in T.serial(12):
                start = (i * 4 + worker) * tile
                T.dma_copy(X[start : start + tile, :], data)
                T.dma_wait(0)
                T.dma_copy(data, Y[start : start + tile, :])
                T.dma_wait(0)

    with Session([*packed_kernels(), (reader, [1])], processes=2, domains=[3, 4]) as session:
        encoder = PackedEncoder(session, os.environ["TL_SD_WEIGHTS"], ranges, dual=True)
        with np.load(Path(os.environ["TL_SD_FRAMES"]) / "000.npz") as g:
            rgb = pack_rgb8(g["input.img"])
        copies = [session.buffer(rows * channels, processes=[r]) for r in range(2)]
        consumers = [(session.kernels[-1], r, (encoder.arena, dst)) for r, dst in enumerate(copies)]

        def read_both(views):
            encoder.rgb.write(np.ascontiguousarray(views))
            session.pipeline([op for i in range(3) for _, op in encoder.stages(i)], 1)
            assert 0 < session.last_run_seconds() < 0.040
            session.pipeline([consumers], 1)
            assert 0 < session.last_run_seconds() < 0.040
            a, b = (np.frombuffer(dst.read(), np.uint8).reshape(6, -1) for dst in copies)
            np.testing.assert_array_equal(a, b)
            return a

        original = read_both(rgb)
        assert np.all(np.ptp(original, axis=1) > 0)
        assert not np.array_equal(original[0], original[-1])
        np.testing.assert_array_equal(read_both(rgb[::-1]), original[::-1])


@pytest.mark.parametrize("level", [2, 3])
def test_byte_pyramid_dma_lowering(level):
    from tilelang.hexagon.runtime.session import lower_kernels
    from sparsedrive.image_pyramid import pyramid

    outputs = [5] if level == 2 else [4, 5]
    source = lower_kernels([(pyramid(level), outputs)])[0][1]
    transfers = [line for line in source.splitlines() if "tl_hexagon_dma_async_submit(" in line]
    assert any("Y_w[" in line for line in transfers)
    assert any("L_w[" in line for line in transfers) == (level == 3)
    assert "Q6_mxmem_AR_after_cm_sat_ub(" in source
    assert source.count("sd_join_panels(") >= 2  # declaration and call


def test_rgb8_input_order():
    from sparsedrive.image_stem8 import pack_rgb8

    image = np.zeros((1, 6, 3, 256, 704), np.float32)
    image[0, 3, :, 255, 703] = [-100, -0.5, 100]
    packed = pack_rgb8(image)
    assert packed.shape == (6, 256, 704, 3)
    assert packed.flags.c_contiguous and packed.dtype == np.uint8
    np.testing.assert_array_equal(packed[3, -1, -1], [0, 88, 255])
    assert np.all(packed[0] == [124, 116, 104])


def test_grouped_residual_lowering():
    from tilelang.hexagon.runtime.session import lower_kernels
    from sparsedrive.image_residual import residual

    programs = [(residual(4), [3]), (residual(5), [3])]
    c4, c5 = lower_kernels(programs)
    for _, source, _, _ in (c4, c5):
        # The direct helper also needs HMX enabled on all issuing workers.
        assert "tl_parallel_for<tl_hmx_worker_scope" in source
        assert "sd_hmx_output(" in source
    assert "tl_hexagon_dma_async_submit(" in c4[1]
    assert tuple(c5[2][0].shape) == (3 * 16 * 44 * 1024,)
    assert tuple(c5[2][3].shape) == (3 * 8 * 24 * 2048,)
    assert "tl_hexagon_hmx_gemm_int<true, true>(64, 1024, 512" in c5[1]


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not all(os.getenv(k) for k in ("TL_SD_FRAMES", "TL_SD_WEIGHTS")),
    reason="requires a device, input frame, fitted weights and pixel calibration",
)
def test_grouped_device():
    from tilelang.hexagon.runtime.session import Session
    from sparsedrive.image_packed import PackedEncoder, packed_kernels
    from sparsedrive.image_stem8 import pack_rgb8

    weights = Path(os.environ["TL_SD_WEIGHTS"])
    ranges = json.loads((weights / "byte_ranges.json").read_text())
    with Session(packed_kernels()) as session:
        encoder = PackedEncoder(session, weights, ranges)
        with np.load(Path(os.environ["TL_SD_FRAMES"]) / "000.npz") as g:
            rgb = pack_rgb8(g["input.img"])

        def read(images):
            encoder.rgb.write(np.ascontiguousarray(images))
            session.pipeline([op for i in range(6) for _, op in encoder.stages(i)], 1)
            assert 0 < session.last_run_seconds() < 0.040
            return np.frombuffer(encoder.arena.read(), np.uint8).reshape(6, -1, 256)

        # Capture the pooled view before a later camera reuses the scratch space.
        encoder.rgb.write(rgb)
        _, stem = encoder.stages(0)[0]
        session.pipeline([stem], 1)
        pool = np.frombuffer(stem[2][2].read(), np.uint8)
        stages = {"pool": unpack(pool, 64, 176, 64)}
        original = read(rgb)
        for i, (h, w) in enumerate(LEVELS):
            raw = np.frombuffer(encoder.backbone[i + 2].read(), np.uint8)
            stages[f"c{i + 2}"] = unpack(raw, h, w, 256 << i)[:1].copy()
        # Move every camera to a different slot, including across group boundaries.
        np.testing.assert_array_equal(read(rgb[::-1]), original[::-1])

    for name, reference in hmx_reference(rgb[:1], weights, encoder.q):
        if name in stages:
            np.testing.assert_array_equal(stages.pop(name), reference, err_msg=name)
        elif name.startswith("p") and len(name) == 2:
            start = STARTS[int(name[1]) - 2]
            values = reference.reshape(-1, 256)
            np.testing.assert_array_equal(original[0, start : start + len(values)], values, err_msg=name)
    assert not stages
