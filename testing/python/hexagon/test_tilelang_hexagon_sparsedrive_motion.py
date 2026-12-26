"""History, planner and decoding checks using fixed upstream perception outputs."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.device import Heads
from sparsedrive.decode import DECODE, decoding_rows, unpack
from sparsedrive.motion import JOINT, motion_rows
from sparsedrive.motion_modes import SOURCE
from sparsedrive.resident import metadata
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


@pytest.mark.parametrize("func,label,entries", [(motion_rows, "Joint", JOINT), (decoding_rows, "Decode", DECODE)])
def test_operations(func, label, entries):
    _, s, *_ = lower_kernels([(func(4), [0])])[0]
    enum = s.split("enum Sd" + label)[1].split("{")[1].split("}")[0]
    assert [x.strip() for x in enum.split(",") if x.strip()] == entries


def test_unpack():
    x = {
        key: np.zeros(shape, "f")
        for key, shape in dict(rank=(300, 5), objects=(301, 51), traj=(300, 150), lines=(100, 42), paths=(18, 12), chosen=(1, 30)).items()
    }
    x["objects"][-1, -1] = 17
    x["rank"][0] = [453, 0.51, 7, 0, 0.85]
    ids = [2**24, 2**24 + 1, -1, 2**31 - 1]
    x["rank"][:4, 3].view(np.int32)[:] = ids
    for length in range(1, 5):
        row = unpack(x, length)
        assert row["ego_anchor_queue"][0, -1, -1] == 17 and row["anchor_queue"].shape == (300, length, 10)
        assert row["instance_ids"].dtype == np.int64
        np.testing.assert_array_equal(row["instance_ids"][:4], ids)
        assert row["cls_scores"][0] == np.float32(0.85) and row["scores_3d"][0] == np.float32(0.51)
    with pytest.raises(ValueError):
        unpack(x, 5)


def frozen(b, g, frame):
    """Feed identical features, tracks and old queue into the joint stage."""
    b.reset()
    b.begin()
    p = b.program
    ex = b.ex

    def load(tensor, arr):
        ex.bind(tensor).write(np.ascontiguousarray(arr, dtype=tensor.dtype))

    def old(key):
        return p.state[key][0]

    if frame:
        b.prev = (g["before.timestamp"].item(), g["before.img_metas.0.T_global"])
        b.length = frame
        stats = np.zeros((901, 4), "f")
        stats[:900, 0].view("i")[:] = g["before.queue.prev_instance_id"][0]
        stats[:900, 1] = g["before.queue.prev_confidence"][0]
        stats[:900, 2].view("i")[:] = g["before.queue.period"][0]
        stats[900, 2:3].view("i")[:] = g["before.queue.ego_period"].item()
        load(old("tracks"), stats)
        load(old("status"), g["before.queue.prev_ego_status"])
        for name, source, n in (("features", "instance_feature_queue", 256), ("boxes", "anchor_queue", 11)):
            buf = np.zeros((901, 4, n), "f")
            for j in range(frame):
                buf[:900, 4 - frame + j] = g[f"before.queue.{source}.{j}"][0]
                buf[900, 4 - frame + j] = g[f"before.queue.ego_{'feature_queue' if n == 256 else source}.{j}"][0, 0]
            load(old(name), buf)
    item = {k: g["input.img_metas.0." + k] for k in ("T_global", "T_global_inv")}
    pose, _ = metadata(dict(img_metas=[item], timestamp=g["input.timestamp"], gt_ego_fut_cmd=g["input.gt_ego_fut_cmd"]), b.prev)
    load(p.pose, pose)
    load(p.image, g["packed.0"][0])
    for key, t in p.exports.items():
        if key == "det.instance_id":
            load(t, np.r_[g[key].ravel(), 0])
        elif key.startswith(("det.", "map.")):
            load(t, g[key])
    scores = {}
    for key, t in b.stage("joint").items():
        x = ex.read(t).ravel()
        y = g[key].ravel()
        scores[key] = float(np.linalg.norm(x - y) / np.linalg.norm(y))
        assert scores[key] < 0.05 and x @ y > 0.999 * np.linalg.norm(x) * np.linalg.norm(y), scores
        load(t, y)
    actual = b.decode(None, None, None, None)
    for k, v in actual.items():
        ref = g["decoded." + k]
        assert v.dtype == ref.dtype and v.shape == ref.shape, k
        if v.dtype == np.int64:
            np.testing.assert_array_equal(v, ref, err_msg=k)
        else:
            np.testing.assert_allclose(v, ref, atol=1.0e-4, rtol=1.0e-4, err_msg=k)
    return scores


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_PREPARED") or not os.getenv("TL_SD_GOLDEN"),
    reason="requires device, prepared weights and golden captures",
)
def test_joint_device():
    import torch

    weights = torch.load(os.environ["TL_SD_PREPARED"], map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
    b = Heads(weights, 6 if os.getenv("DSP_ARCH") == "v79" else 4)
    with Session(b.program.lower()) as s:
        b.bind(s)
        for i in (0, 3):
            with np.load(Path(os.environ["TL_SD_GOLDEN"]) / f"{i:03}.npz") as g:
                frozen(b, g, i)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_collision_penalty():
    logits = np.linspace(-2, 2, 18, dtype="f")
    paths = np.arange(18 * 12, dtype="f").reshape(18, 12)
    flags = np.zeros((900, 6), "f")
    pose = np.zeros(32, "f")
    pose[20] = 1
    with Session([(decoding_rows(4), [0])]) as s:

        def upload(x):
            b = s.buffer(x.nbytes)
            b.write(x)
            return b

        # Compare all six collision flags with HierarchicalPlanningDecoder.rescore
        # on one moving agent. Both examples change mode zero at step two if
        # the sine offset reads flattened row seven instead of row six.
        directions = np.array([[0, 3], [0.9, 1.5], [-1, 4], [2, 1], [-3, 2], [4, 5]], "f")
        plans = directions[:, None, :] * np.arange(1, 7, dtype="f")[None, :, None]
        ego = s.buffer(6 * 30 * 4)
        trajectories = upload(plans)
        command = upload(pose)
        s.kernels[0](ego, trajectories, command, command, command, command, DECODE.index("EgoBoxes"), 6, 30, 0, 0, 6)
        y = s.buffer(128)
        for x, pos_y, speed, expected in [(0, 3, 1, [0, 1, 1, 1, 0, 1]), (1, 9, -2, [1, 0, 1, 0, 0, 0])]:
            box = np.zeros(11, "f")
            box[:2], box[3:5], box[7] = (x, pos_y), np.log([4.6, 1.9]), 1
            motion = np.zeros((6, 12, 2), "f")
            motion[0, :, 0] = speed
            score = upload(np.arange(6, 0, -1, dtype="f"))
            track = upload(np.array([0, 0.95, 0, 0], "f"))
            s.kernels[0](y, ego, upload(box), score, upload(motion), track, DECODE.index("Collision"), 1, 6, 0, 0, 1)
            np.testing.assert_array_equal(np.frombuffer(y.read(24), "f"), expected)

        ids = np.arange(900, dtype="i") + 2**24
        quality = upload(np.zeros((900, 2), "f"))
        scores = np.zeros((900, 10), "f")
        scores[:3, 0] = [3, 2, 1]
        rank = s.buffer(300 * 5 * 4)
        s.kernels[0](rank, upload(scores), quality, upload(ids), quality, quality, DECODE.index("Rank"), 1, 5, 0, 0, 1)
        np.testing.assert_array_equal(np.frombuffer(rank.read(60), "i").reshape(3, 5)[:, 3], ids[:3])

        scores = upload(logits)
        for collisions in (1, 6):
            flags[0, -collisions:] = 1
            s.kernels[0](y, scores, upload(paths), upload(flags), upload(pose), scores, DECODE.index("Choose"), 1, 30, 0, 0, 1)
            actual = np.frombuffer(y.read(120), "f")
            expected = 1 / (1 + np.exp(-logits))
            if collisions == 1:
                expected[5] = 0
            np.testing.assert_allclose(actual[:18], expected, atol=1.0e-5)
            np.testing.assert_array_equal(actual[18:], paths[np.argmax(expected[:6])])


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_motion_modes():
    coords = np.linspace(-55, 55, 36, dtype="f").reshape(18, 2)
    inv = np.reciprocal(np.logspace(0, 4, 64, dtype="f"))
    t = coords[:, ::-1, None] * np.float32(2 * np.pi) * inv
    ref = np.stack([np.sin(t), np.cos(t)], axis=-1).reshape(18, 256)

    @T.prim_func
    def modes(out: T.Tensor((64, 256), "float16"), x: T.Tensor((18, 2), "float32"), w: T.Tensor((64,), "float32")):
        with T.Kernel(4, num_workers=4) as wk:
            T.import_source(SOURCE)
            if wk == 0:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "sd_mode_tiles",
                        out.access_ptr("w"),
                        x.access_ptr("r"),
                        w.access_ptr("r"),
                        x.access_ptr("r"),
                        x.access_ptr("r"),
                        0,
                        18,
                    )
                )

    with Session([(modes, [0])]) as session:
        out = session.buffer(64 * 256 * 2)
        x = session.buffer(coords.nbytes)
        w = session.buffer(inv.nbytes)
        x.write(coords)
        w.write(inv)
        session.kernels[0](out, x, w)
        pairs = np.frombuffer(out.read(), "e").reshape(2, 8, 16, 32, 2)
        got = pairs.transpose(0, 2, 4, 1, 3).reshape(64, 256)
        # The production packer rounds to half after evaluating the angles.
        np.testing.assert_allclose(got[:18], ref, atol=4e-4, rtol=1e-5)
        np.testing.assert_array_equal(got[18:], 0)
