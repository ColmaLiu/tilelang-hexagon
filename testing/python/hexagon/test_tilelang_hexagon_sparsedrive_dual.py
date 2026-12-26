"""Dependency order and first-frame results across both board cDSPs."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.dual import DualHeads, paired_groups
from sparsedrive.runner import Runner
from tilelang.hexagon.runtime.session import Session


def test_pairing():
    left = [0.5, 11, 2, 9]
    right = [12, 0.1, 10, 1, 0.1]
    pairs, ends = paired_groups(left, right)
    assert [i for i, _ in pairs if i is not None] == list(range(len(left)))
    assert [i for _, i in pairs if i is not None] == list(range(len(right)))
    assert (1, 0) in pairs and (3, 2) in pairs
    assert ends[-1] == len(pairs)
    for start, end in zip([0] + ends, ends):
        assert sum(max(left[i] if i is not None else 0, right[j] if j is not None else 0) for i, j in pairs[start:end]) <= 16


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1"
    or os.getenv("DSP_ARCH") != "v73"
    or not os.getenv("TL_SD_PREPARED")
    or not os.getenv("TL_SD_GOLDEN"),
    reason="requires dual cDSPs, prepared weights and golden captures",
)
def test_dual_device():
    import torch

    weights = torch.load(os.environ["TL_SD_PREPARED"], map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
    b = DualHeads(weights, 4, optimized=True)
    with Session(b.program.lower(), processes=2, domains=[3, 4]) as session:
        runner = Runner(b.bind(session))
        for i in (0, 1):
            with np.load(Path(os.environ["TL_SD_GOLDEN"]) / f"{i:03}.npz") as g:
                inputs = {k: g["input." + k] for k in ("timestamp", "gt_ego_fut_cmd", "projection_mat")}
                inputs["img_metas"] = [{k: g["input.img_metas.0." + k] for k in ("T_global", "T_global_inv")}]
                out = runner.run(inputs, pyramid=g["packed.0"][0].astype("e")).outputs
                delta = out["final_planning"] - g["decoded.final_planning"]
                assert np.linalg.norm(delta, axis=1).max() < 0.1
                if not i:
                    for key in ("map.prediction.5", "det.prediction.5"):
                        ref = g[key].ravel()
                        val = b.ex.read(b.program.exports[key]).ravel()
                        assert np.linalg.norm(val - ref) < 0.05 * np.linalg.norm(ref)
                assert max(b.times["perception"]) < 40
