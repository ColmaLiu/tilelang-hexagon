"""Check scratch liveness and the complete six-view encoder."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
from tilelang.hexagon.runtime.session import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image import image_graph  # noqa: E402
from sparsedrive.image_conv import image_kernels  # noqa: E402
from sparsedrive.image_encoder import BACKBONE, PYRAMID, ImageEncoder, activation_quant, compare_features, pack_rgb, workspace  # noqa: E402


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


def test_pipeline_order():
    from sparsedrive.image_pipeline import bundles

    names = [layer.name for layer in image_graph()]
    groups = bundles(zip(names, names))
    assert [op for _, ops in groups for op in ops] == names
    assert [key for key, _ in groups] == ["stem"] + ["c2"] * 2 + ["c3"] * 2 + ["c4"] * 3 + ["c5"] * 2 + ["fpn"] * 4
    assert groups[-1][1] == ["l2", "p2"]


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not all(os.getenv(k) for k in ("TL_SD_GOLDEN", "TL_SD_WEIGHTS")),
    reason="requires an authorized device, golden frame NPZ and folded weights",
)
@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_encoder_device(integer, fused):
    from sparsedrive.image_pipeline import pipeline_frame

    if integer and not os.getenv("TL_SD_RANGES"):
        pytest.skip("requires calibration ranges")
    ranges = json.loads(Path(os.environ["TL_SD_RANGES"]).read_text()) if integer else None
    kernels, index = image_kernels(os.environ["HEXAGON_DSP_ARCH"], integer, smoothing_only=integer, fused=fused)
    with Session(kernels) as session, np.load(os.environ["TL_SD_GOLDEN"]) as golden:
        encoder = ImageEncoder(session, index, os.environ["TL_SD_WEIGHTS"], ranges)
        encoder.rgb.write(pack_rgb(golden["input.img"]))
        timings = pipeline_frame(encoder) if fused else encoder.run()
        assert all(0 < t < 40 for _, t in timings)
        errors = list(compare_features(encoder, golden))
        assert {name for name, _, _ in errors} == set(BACKBONE + PYRAMID)
        for name, error, cosine in errors:
            assert error < 0.05 and cosine > 0.999, (name, error, cosine)


def test_training_split(tmp_path):
    from sparsedrive.image_calibrate import TRAIN, training_views

    assert len(TRAIN) == 8 and TRAIN.isdisjoint({"0103", "0916"})
    with pytest.raises(ValueError, match="48"):
        list(training_views(tmp_path))
    (tmp_path / "cal_0103_0.raw").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        list(training_views(tmp_path))


def test_static_zero_points():
    from sparsedrive.image_conv import quant_range
    from sparsedrive.image_calibrate import calibrate

    assert quant_range(-1, 2) == (3 / 255, 85)
    assert quant_range(0, 3) == (3 / 255, 0)
    with pytest.raises(ValueError):
        quant_range(0, 0)
    assert calibrate(None, []) == {}


def test_clip_histogram():
    from sparsedrive.image_calibrate import clip_histogram

    # A rare large response can otherwise set the scale for a whole layer.
    counts = np.zeros(4096)
    counts[:512] = 1e6
    counts[-1] = 1
    low, high = clip_histogram(counts, 0.0, 8.0)
    assert low == 0 and 2 <= high < 3
    counts[:] = 1.0
    _, high = clip_histogram(counts, 0.0, 8.0)
    assert high > 7.9


def test_endpoint_ranges_are_optional():
    layers = list(image_graph())
    ranges = {l.name: [-1.0, 1.0] for l in layers} | {"pool": [0.0, 1.0]}
    names = set(ranges) - {"stem", *PYRAMID}
    quant = activation_quant(layers, ranges | {"rgb": [-2.0, 2.0]})
    assert set(quant) == names
    assert quant == activation_quant(layers, {name: ranges[name] for name in names})
    with pytest.raises(ValueError, match="c4_0_a"):
        activation_quant(layers, {name: ranges[name] for name in names - {"c4_0_a"}})
