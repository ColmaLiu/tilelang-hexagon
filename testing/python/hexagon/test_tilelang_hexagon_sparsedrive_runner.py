"""Stage comparison and rollback do not require an accelerator."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.runner import Runner, compare_golden  # noqa: E402


class Backend:
    def reset(self):
        self.generation = 0

    def begin(self):
        self.saved = self.generation

    def rollback(self):
        self.generation = self.saved

    def commit(self):
        self.saved = None

    def state(self):
        return {"generation": self.generation}

    def encode(self, images):
        return images + 1

    def pack(self, x):
        return x

    def detect(self, x, meta):
        self.generation += 1
        return x + self.generation

    def map_lines(self, x, meta):
        return x + meta["time"]

    def predict(self, x, meta, det, lines):
        return det + lines, lines - det

    def decode(self, meta, det, lines, joint):
        return {"value": np.array(joint)}


def test_failure_then_retry():
    runner = Runner(Backend())
    runner.reset()
    result = runner.run({"time": 3, "img": 1})
    np.testing.assert_array_equal(result.outputs["value"], [8, 2])
    assert set(result.milliseconds) == {"total", "encoder", "packed", "det", "map", "joint", "decoded"}
    with pytest.raises(KeyError):
        runner.run({}, pyramid=2)
    assert runner.frames == runner.backend.generation == 1
    with pytest.raises(ValueError, match="Missing reference"):
        runner.run({"time": 3}, pyramid=2, check=lambda stages, state: compare_golden(stages, state, {}))
    assert runner.frames == runner.backend.generation == 1
    np.testing.assert_array_equal(runner.run({"time": 3}, pyramid=2).outputs["value"], [9, 1])


def test_stage_and_state():
    stages = {k: (np.arange(3), None) for k in ("packed", "det", "map", "joint", "decoded")}
    state = {"bank": {"mask": True}}
    golden = {f"{k}.0": v[0] for k, v in stages.items()}
    golden["after.bank.mask"] = np.asarray(True)
    with pytest.raises(ValueError, match="missing stages"):
        compare_golden({k: v for k, v in stages.items() if k != "decoded"}, state, golden)
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="Nonfinite reference"):
            compare_golden(stages, state, golden | {"det.0": np.full(3, bad)}, exact=False)
    assert compare_golden(stages, state, golden)["after"]["arrays"] == 1
    golden["after.bank.mask"] = np.asarray(False)
    with pytest.raises(AssertionError):
        compare_golden(stages, state, golden)
    golden["joint.0"] = np.arange(3, dtype=np.float32)
    with pytest.raises(ValueError):
        compare_golden(stages, state, golden, exact=False)
