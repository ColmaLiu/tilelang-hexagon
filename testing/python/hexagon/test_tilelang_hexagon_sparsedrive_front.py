"""Check the feature contract for the sampling and ego branches."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.front import front_p5
from sparsedrive.perception import Perception
from sparsedrive.resident import Program, Tensor
from tilelang.hexagon.runtime.session import Session, lower_kernels


def test_quantization():
    weights = dict(modules={}, frame_graph={})
    q = np.array([[0.2, 0.3, 0.4, 0.5], [40, 50, 60, 70]], "f")
    for invalid in (q.T, q.astype("e"), q * 0, q + 0.5):
        with pytest.raises(ValueError):
            Program(weights, 4, sampler=object(), quantization=invalid)
    with pytest.raises(ValueError):
        Program(weights, 4, quantization=q)
    p = Program(weights, 4, sampler=object(), quantization=q)
    assert p.image.size == 89760 * 256 and p.quant.size == 32
    graph = Perception(p)
    graph.sample(Tensor(100, 900), Tensor(100, 57600))
    assert graph.calls[-1][-1][-3:] == (0, 100, p.quant)


def test_p5_source():
    for _, src, *_ in lower_kernels([(front_p5(byte, 4), [0]) for byte in (False, True)]):
        assert "tl_hexagon_dma_async_submit" in src and "tl_grid_sync" in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_p5_device():
    q = np.array([[0.2, 0.3, 0.4, 0.5], [40, 50, 60, 70]], "f")
    x = np.arange(176 * 256, dtype="B").reshape(176, 256)
    ref = ((x.astype("f") - q[1, 3]) * q[0, 3]).astype("e")
    with Session([(front_p5(byte, 4), [0]) for byte in (False, True)]) as session:
        buf = session.buffer(ref.nbytes)
        quant = session.buffer(128)
        quant.write(q)
        for kernel, data in zip(session.kernels, (ref, x)):
            arena = session.buffer(89760 * 256 * data.itemsize)
            arena.at(14784 * 256 * data.itemsize, data.nbytes).write(data)
            kernel(buf, arena, quant)
            np.testing.assert_array_equal(np.frombuffer(buf.read(), "e").reshape(ref.shape), ref)
