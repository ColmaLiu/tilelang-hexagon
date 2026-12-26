"""Stateful SparseDrive inference from normalized images or a packed pyramid.

The optional host fallback takes an initialized upstream CPU model. The runner
does not import the training stack or require it for a resident backend.
"""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np


@dataclass
class Result:
    outputs: dict
    milliseconds: dict
    stages: dict


def check_metadata(meta):
    item = meta["img_metas"][0]
    for name in ("timestamp", "projection_mat", "gt_ego_fut_cmd", "T_global", "T_global_inv"):
        value = item[name] if name.startswith("T_global") else meta[name]
        if not np.isfinite(np.asarray(value)).all():
            raise ValueError(f"Nonfinite {name}")


class Runner:
    """Commit a generation only after decoding and any requested checks succeed.

    A failed check leaves the preceding generation available. A batch timeout
    closes the Hexagon Session. Rebuild it and its bound runner before replay.
    """

    def __init__(self, backend):
        self.backend = backend
        self.frames = 0

    def reset(self):
        self.backend.reset()
        self.frames = 0

    def run(self, inputs, *, pyramid=None, check=None):
        start = perf_counter_ns()
        times = {}
        stages = {}

        def call(name, fn, *args):
            t = perf_counter_ns()
            value = fn(*args)
            times[name] = (perf_counter_ns() - t) * 1e-6
            stages[name] = value
            return value

        b = self.backend
        meta = {k: v for k, v in inputs.items() if k != "img"}
        b.begin()
        try:
            if hasattr(b, "prepare"):
                b.prepare(meta)
            if pyramid is None:
                pyramid = call("encoder", b.encode, inputs["img"])
            packed = call("packed", b.pack, pyramid)
            if hasattr(b, "run_batch"):
                t = perf_counter_ns()
                stages.update(b.run_batch(packed))
                times["batch"] = (perf_counter_ns() - t) * 1e-6
                times["device"] = b.device_ms
                decoded = stages["decoded"]
            else:
                det = call("det", b.detect, packed, meta)
                lines = call("map", b.map_lines, packed, meta)
                joint = call("joint", b.predict, packed, meta, det, lines)
                decoded = call("decoded", b.decode, meta, det, lines, joint)
            t = perf_counter_ns()
            if check:
                check(stages, b.state())
            excluded = perf_counter_ns() - t
            b.commit()
        except BaseException:
            b.rollback()
            raise
        times["total"] = (perf_counter_ns() - start - excluded) * 1e-6
        self.frames += 1
        return Result(decoded, times, stages)


BANK = ("cached_feature", "cached_anchor", "mask", "confidence", "temp_confidence", "instance_id", "prev_id")
QUEUE = (
    "prev_instance_id",
    "prev_confidence",
    "period",
    "instance_feature_queue",
    "anchor_queue",
    "prev_ego_status",
    "ego_period",
    "ego_feature_queue",
    "ego_anchor_queue",
)


class FloatHeads:
    """Use the upstream modules under torch.inference_mode(), batch size one."""

    prepare = staticmethod(check_metadata)

    def __init__(self, model):
        self.model = model
        h = model.head
        self.detect = h.det_head
        self.map_lines = h.map_head
        self.owners = {
            "det": (h.det_head.instance_bank, BANK),
            "map": (h.map_head.instance_bank, BANK),
            "queue": (h.motion_plan_head.instance_queue, QUEUE),
        }
        self.saved = None

    def reset(self):
        for obj, _ in self.owners.values():
            obj.reset()

    def state(self):
        out = {name: {key: getattr(obj, key) for key in keys} for name, (obj, keys) in self.owners.items()}
        meta = self.detect.instance_bank.metas
        if meta is not None:
            out.update(timestamp=meta["timestamp"], img_metas=meta["img_metas"])
        return out

    def begin(self):
        from copy import deepcopy

        self.saved = deepcopy(self.state())

    def rollback(self):
        meta = {k: self.saved[k] for k in ("timestamp", "img_metas") if k in self.saved}
        for name, (obj, keys) in self.owners.items():
            obj.metas = meta or None
            for key in keys:
                setattr(obj, key, self.saved[name][key])
        self.saved = None

    def commit(self):
        self.saved = None

    def encode(self, images):
        return self.model.extract_feat(images)

    def pack(self, pyramid):
        import torch

        if isinstance(pyramid, list):
            return pyramid
        if pyramid.shape != (89760, 256) or pyramid.dtype not in (np.float32, np.float16) or not pyramid.flags.c_contiguous:
            raise ValueError("Expected contiguous camera-major FP16 or FP32 features")
        shapes = torch.tensor([[(64, 176), (32, 88), (16, 44), (8, 22)]] * 6)
        sizes = shapes.prod(-1).flatten()
        return [torch.from_numpy(pyramid)[None].float(), shapes, (sizes.cumsum(0) - sizes).reshape(6, 4)]

    def predict(self, packed, meta, det, lines):
        bank = self.detect.instance_bank
        return self.model.head.motion_plan_head(det, lines, packed, meta, self.detect.anchor_encoder, bank.mask, bank.anchor_handler)

    def decode(self, meta, det, lines, joint):
        return self.model.head.post_process((det, lines, *joint), meta)[0]


def leaves(name, value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(f"{name}.{k}", v)
    elif isinstance(value, (tuple, list)) and name != "decoded.vectors":
        for i, v in enumerate(value):
            yield from leaves(f"{name}.{i}", v)
    else:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        yield name, None if value is None else np.asarray(value)


def compare_golden(stages, state, golden, *, exact=True):
    """Compare FloatHeads arrays against the saved upstream stages and retained state."""
    expected_stages = {"packed", "det", "map", "joint", "decoded"}
    difference = expected_stages ^ (set(stages) - {"encoder"})
    if difference:
        raise ValueError(f"Unexpected or missing stages: {difference}")
    summary = {}
    for stage, value in {**stages, "after": state}.items():
        if stage == "encoder":
            continue
        count = integer_changes = 0
        worst = 0.0
        actual = set()
        for name, got in leaves(stage, value):
            if got is None:
                if name in golden:
                    raise ValueError(f"Missing {name}")
                continue
            if name not in golden:
                raise ValueError(f"Missing reference for {name}")
            ref = golden[name]
            if not np.isfinite(ref).all():
                raise ValueError(f"Nonfinite reference for {name}")
            actual.add(name)
            if got.shape != ref.shape or got.dtype != ref.dtype or not np.isfinite(got).all():
                raise ValueError(f"Invalid {name} {got.shape} {got.dtype}")
            count += 1
            if np.array_equal(got, ref):
                continue
            if exact:
                raise AssertionError(f"Mismatch in {name}")
            if got.dtype.kind == "f":
                ref = ref.astype(np.float64)
                diff = np.linalg.norm(got - ref)
                worst = max(worst, float(diff / max(np.linalg.norm(ref), 1e-12)))
            else:
                integer_changes += int(np.count_nonzero(got != ref))
        expected = {k for k in golden.keys() if k.startswith(stage + ".")}
        # Hooks also save intermediate tensors inside these stages.
        expected = {k for k in expected if k.split(".")[1] not in {"initial", "merged", "history", "ego", "motion_modes", "plan_modes"}}
        if not actual or actual != expected:
            raise ValueError(f"Incomplete {stage} comparison: {actual ^ expected}")
        summary[stage] = dict(arrays=count, max_relative_l2=worst, integer_changes=integer_changes)
    return summary
