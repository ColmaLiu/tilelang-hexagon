"""Check the production ranking, normalization and final-output schedules."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.perception import OPS, Perception  # noqa: E402
from sparsedrive.projection import rows_kernel  # noqa: E402
from sparsedrive.resident import Program, Tensor  # noqa: E402
from tilelang.hexagon.runtime.session import Session, lower_kernels  # noqa: E402


def test_rank_and_norm():
    p = Program({"modules": {}, "frame_graph": {}}, 4)
    graph = Perception(p)
    graph.row("Select", Tensor(1, 600, "i"), Tensor(900, 10), n=10, rows=900, k=600)
    assert graph.calls[0][2][-6:] == (OPS.index("Select"), 900, 10, 600, 0, 1)
    source = lower_kernels(p.lower())[0][1]
    assert "sd_top(buf, order," in source
    assert "sd_norm(out," in source


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_rank_and_norm_device():
    rng = np.random.default_rng(724)
    # Use repeated scores to exercise the lower-index tie breaker.
    logits = rng.integers(-32, 32, (900, 10)).astype("f")
    expected = np.argsort(-logits.max(axis=1), kind="stable")[:600]
    x, gamma, beta = [rng.standard_normal(shape, dtype=np.float32) for shape in ((900, 256), (256,), (256,))]
    ref = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5) * gamma + beta
    with Session([(rows_kernel(4), [0])]) as s:

        def put(a):
            buf = s.buffer(a.nbytes)
            buf.write(a)
            return buf

        values = put(logits)
        rank = s.buffer(600 * 4)
        s.kernels[0](rank, values, values, values, values, values, OPS.index("Select"), 900, 10, 600, 0, 1)
        np.testing.assert_array_equal(np.frombuffer(rank.read(), "i"), expected)
        out = s.buffer(x.nbytes)
        data = put(x)
        s.kernels[0](out, data, put(gamma), put(beta), data, data, OPS.index("Norm"), 900, 256, 0, 0, 900)
        np.testing.assert_allclose(np.frombuffer(out.read(), "f").reshape(x.shape), ref, atol=2e-5, rtol=2e-5)
