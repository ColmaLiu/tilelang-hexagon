"""Host checks for the SparseDrive image graph, BN conversion and feature order."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.image import ARENA_SHAPE, fold, golden_arena, image_graph, level_view  # noqa: E402


def test_graph():
    shapes = {"rgb": (256, 704, 3), "pool": (64, 176, 64)}
    layers = list(image_graph())
    assert len(layers) == 61
    for layer in layers:
        assert shapes[layer.source] == (layer.height, layer.width, layer.channels)
        assert layer.name not in shapes
        shapes[layer.name] = layer.shape
        if layer.add:
            h, w, c = layer.shape
            scale = 2 if layer.name.startswith("l") else 1
            assert shapes[layer.add] == (h // scale, w // scale, c)
    assert shapes["stem"] == (128, 352, 64)
    assert shapes["c5"] == (8, 22, 2048)
    assert layers[-1].name == "p2" and layers[-1].k == 2304


def test_fold():
    rng = np.random.default_rng(11)
    weights, gamma, beta, mean, var, x = [rng.normal(size=s).astype("f") for s in [(4, 3, 1, 1), 4, 4, 4, 4, 3]]
    var = abs(var)
    w, b = fold(weights, gamma, beta, mean, var)
    y = (weights[:, :, 0, 0] @ x - mean) / np.sqrt(var + 1e-5) * gamma + beta
    assert w.dtype == b.dtype == np.float32
    np.testing.assert_allclose(w[:, :, 0, 0] @ x + b, y, atol=2e-6)


def test_layout():
    arena = np.empty(ARENA_SHAPE, np.float16)
    start = 0
    for level in range(2, 6):
        view = level_view(arena, level)
        assert np.shares_memory(view, arena)
        for camera in range(6):
            view[camera, -1, -1, 255] = 10 * camera + level
            assert arena[14960 * camera + start + view.shape[1] * view.shape[2] - 1, -1] == 10 * camera + level
        start += view.shape[1] * view.shape[2]
    assert start == 14960


@pytest.mark.skipif(not os.getenv("TL_SD_GOLDEN"), reason="requires a reference frame directory")
def test_golden_layout():
    path = Path(os.environ["TL_SD_GOLDEN"]) / "000.npz"
    with np.load(path, allow_pickle=False) as g:
        np.testing.assert_array_equal(golden_arena(path), g["packed.0"][0].astype(np.float16))
