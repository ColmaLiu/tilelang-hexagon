"""Check scratch liveness and the complete six-view FP16 encoder."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest
from tilelang.hexagon.runtime.session import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image import image_graph  # noqa: E402
from sparsedrive.image_conv import image_kernels  # noqa: E402
from sparsedrive.image_encoder import BACKBONE, PYRAMID, ImageEncoder, compare_features, pack_rgb, workspace  # noqa: E402


def test_live_features():
    layers = list(image_graph())
    sizes = {l.name: int(np.prod(l.shape)) * 2 for l in layers if l.name not in BACKBONE + PYRAMID}
    sizes["pool"] = 64 * 176 * 64 * 2
    offsets, end = workspace(layers, sizes)
    assert set(offsets) == set(sizes)
    live = set()
    sequence = [(l.name, {l.source, l.add}) for l in layers]
    sequence.insert(1, ("pool", {"stem"}))
    for i, (key, _) in enumerate(sequence):
        if key in offsets:
            start = offsets[key]
            assert start % 128 == 0 and start + sizes[key] <= end
            for other in live:
                assert start + sizes[key] <= offsets[other] or offsets[other] + sizes[other] <= start
            live.add(key)
        live.intersection_update(set().union(*(inputs for _, inputs in sequence[i + 1 :])))


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not all(os.getenv(k) for k in ("TL_SD_GOLDEN", "TL_SD_WEIGHTS")),
    reason="requires an authorized device, golden frame NPZ and folded weights",
)
def test_encoder_device():
    kernels, index = image_kernels(os.environ["HEXAGON_DSP_ARCH"])
    with Session(kernels) as session, np.load(os.environ["TL_SD_GOLDEN"]) as golden:
        encoder = ImageEncoder(session, index, os.environ["TL_SD_WEIGHTS"])
        encoder.rgb.write(pack_rgb(golden["input.img"]))
        timings = encoder.run()
        assert all(0 < t < 40 for _, t in timings)
        errors = list(compare_features(encoder, golden))
        assert {name for name, _, _ in errors} == set(BACKBONE + PYRAMID)
        for name, error, cosine in errors:
            assert error < 0.05 and cosine > 0.999, (name, error, cosine)
