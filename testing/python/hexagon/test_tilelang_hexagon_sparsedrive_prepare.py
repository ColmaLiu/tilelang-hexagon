"""Host contracts for the checkpoint and the raw mini dataset."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive import frames, prepare  # noqa: E402


def test_prepared_contract():
    def allocate(spec):
        if isinstance(spec, dict):
            return {k: allocate(v) for k, v in spec.items()}
        if isinstance(spec, tuple):
            return tuple(map(allocate, spec))
        return torch.empty_like(spec, device="cpu")

    weights = allocate(prepare.layout())
    priors = weights["frame_graph"]["motion_priors"]
    assert priors["ego"].shape == (11,)
    assert priors["motion"].shape == (10, 6, 2)
    assert weights["image_backbone"]["stem.conv1"][0].shape == (64, 256)
    logits = weights["modules"]["head.map_head.layers.2"]["logits_weight"]
    assert logits.shape == (9600, 256) and logits.dtype == torch.float16
    prepare.validate(weights)
    for invalid in (torch.zeros(1), torch.zeros(11, dtype=torch.float16), torch.zeros(22)[::2]):
        priors["ego"] = invalid
        with pytest.raises(ValueError, match="motion_priors.ego"):
            prepare.validate(weights)
    del priors["ego"]
    with pytest.raises(ValueError, match="motion_priors"):
        prepare.validate(weights)


def test_original_checkpoint_contract():
    with pytest.raises(ValueError, match=r"img_backbone.conv1.weight"):
        prepare.pack({"img_backbone.conv1.weight": torch.zeros(64, 3, 7, 7, dtype=torch.float16)}, {})


def test_frame_geometry_and_command():
    config = dict(data_aug_conf=dict(H=900, W=1600, final_dim=(256, 704), bot_pct_lim=(0, 0)))
    size, crop, transform = frames.geometry(config)
    assert (size, crop) == ((704, 396), (0, 140, 704, 396))
    np.testing.assert_allclose(transform @ [800, 450, 1, 1], [352, 58, 1, 1])
    for offset, index in ((2.0, 0), (-2.0, 1), (1.999, 2)):
        np.testing.assert_array_equal(frames.command(offset), np.eye(3, dtype=np.float32)[[index]])


def test_load_frame(tmp_path):
    keys = ("img", "timestamp", "projection_mat", "image_wh", "gt_ego_fut_cmd")
    inputs = {"input." + name: np.zeros(1, dtype=np.float32) for name in keys}
    for key in ("T_global", "T_global_inv", "timestamp"):
        inputs["input.img_metas.0." + key] = np.eye(4) if key != "timestamp" else 1.0
    np.savez(tmp_path / "frame.npz", **inputs)
    frame = frames.load_frame(tmp_path / "frame.npz")
    assert set(frame) == {*keys, "img_metas"}
    assert frame["img_metas"][0]["T_global"].dtype == np.float64
