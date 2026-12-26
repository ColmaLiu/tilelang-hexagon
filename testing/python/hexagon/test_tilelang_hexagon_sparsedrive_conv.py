"""Packed convolution layout, HMX lowering and optional reference frame checks."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from tilelang.hexagon.runtime.session import Session, lower_kernels

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image import image_graph  # noqa: E402
from sparsedrive.image_conv import convolution, pack_weights, quant_range  # noqa: E402


def test_packing():
    rng = np.random.default_rng(21)
    w = rng.normal(size=(128, 64, 3, 3)).astype("f")
    b = rng.normal(size=128).astype("f")
    flat = w.transpose(0, 2, 3, 1).reshape(128, -1)
    n, k = np.indices(flat.shape)
    half, affine = pack_weights(w, b)
    index = ((n // 32) * 18 + k // 32) * 1024 + (k % 32 // 2) * 64 + (n % 32) * 2 + k % 2
    np.testing.assert_array_equal(half.ravel()[index], flat.astype(np.float16))
    np.testing.assert_array_equal(affine[1], b)
    sx, zx = quant_range(-3, 5)
    assert zx == 96
    packed, affine = pack_weights(w, b, (sx, zx))
    index = ((n // 64) * 18 + k // 32) * 2048 + (n % 64 // 32) * 1024 + (k % 32 // 4) * 128 + (n % 32) * 4 + k % 4
    codes = packed.ravel()[index]
    expected = np.rint(flat / (abs(flat).max(1, keepdims=True) / 127))
    np.testing.assert_array_equal(codes, expected)
    np.testing.assert_allclose(zx * codes.sum(1) * affine[0] + affine[1], b, atol=2e-5)


@pytest.mark.parametrize("integer", [True, False])
def test_hmx_lowering(integer):
    layer = next(l for l in image_graph() if l.name == "p2")
    src = lower_kernels([(convolution(layer, integer), [3])])[0][1]
    assert "sd_windows(" in src
    assert ("tl_hexagon_hmx_gemm_int<true, true>" if integer else "tl_hexagon_hmx_gemm<") in src


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not all(os.getenv(k) for k in ("TL_SD_GOLDEN", "TL_SD_WEIGHTS")),
    reason="requires an authorized device, golden frame NPZ and folded weights",
)
def test_projection_device():
    layer = next(l for l in image_graph() if l.name == "c4_0_a")
    with np.load(os.environ["TL_SD_GOLDEN"]) as g:
        x = np.ascontiguousarray(g["backbone.1"][0].transpose(1, 2, 0).reshape(-1, 512), dtype=np.float16)
    with np.load(Path(os.environ["TL_SD_WEIGHTS"]) / "c4_0_a.npz") as f:
        weight, bias = f["weight"], f["bias"]
    with Session([(convolution(layer, q), [3, 4]) for q in (False, True)]) as s:
        for q, fn in zip((False, True), s.kernels, strict=True):
            iq = (0.02, 0) if q else None
            oq = (0.025, 0) if q else None
            packed, affine = pack_weights(weight, bias, iq, oq)
            inp = np.clip(np.rint(x.astype("f") / iq[0]), 0, 255).astype("uint8") if q else x
            out, _ = fn(inp, packed, affine, 0, len(x), 0, np.zeros((1, 256), inp.dtype), 1.0)
            w = weight.reshape(256, -1)
            w = np.rint(w / (abs(w).max(1, keepdims=True) / 127)) if q else w.astype("e")
            ref = np.maximum(0, (inp.astype("f") @ w.astype("f").T) * affine[0] + affine[1])
            if q:
                torch.testing.assert_close(out.float(), torch.from_numpy(np.rint(ref).clip(0, 255)), rtol=0, atol=1)
            else:
                assert np.linalg.norm(out.numpy() - ref) < 0.003 * np.linalg.norm(ref)


def test_two_pixel_epilogue():
    layer = next(l for l in image_graph() if l.name == "c2_0_a")
    src = lower_kernels([(convolution(layer, True), [3])])[0][1]
    assert "uint8_t128" in src and "sd_copy64(" in src
