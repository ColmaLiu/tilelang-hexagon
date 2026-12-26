"""Dependency order and first-frame results across both board cDSPs."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.device import Heads
from sparsedrive.motion import Motion
from sparsedrive.resident import Executor, Program, Schedule, Tensor
from sparsedrive.runner import Runner
from tilelang.hexagon.runtime.session import Session


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_image_groups(dual, batched):
    b = Heads.__new__(Heads)
    b.dual = dual
    counts = (4, 4, 17) if batched else (9, 9, 9)
    cameras = range(3 if dual else 6)

    def stages(camera):
        return [("stage", (camera, i)) for i in range(counts[camera % 3])]

    b.encoder = SimpleNamespace(batch_c5=batched, stages=stages)
    groups = list(b.image_groups())
    assert [len(group) for group in groups] == ([25 if dual else 50] if batched else [9] * len(cameras))
    assert [op for group in groups for op in group] == [op for camera in cameras for _, op in stages(camera)]


@pytest.mark.parametrize(
    "dual,arch,workers,rounds",
    [
        (True, "v73", 4, 2),
        (False, "v73", 4, 2),
        (False, "v79", 4, 2),
        (False, "v79", 6, 3),
        (False, "v81", 6, 2),
    ],
    ids=["dual", "board", "four_workers", "phone", "other_arch"],
)
def test_batch(dual, arch, workers, rounds, monkeypatch):
    monkeypatch.setenv("HEXAGON_DSP_ARCH", arch)
    b = Heads.__new__(Heads)
    b.program = SimpleNamespace(workers=workers)
    b.dual = dual
    b.encoder = None
    b.control = None
    b.reset()
    session = Mock()
    session.Independent.side_effect = lambda a, b: (a, b)
    session.Publish.side_effect = lambda x: x
    b.ex = Mock(session=session, kernels={"op": 1}, buffers={"outputs": "shared"})
    b.ex.completed.return_value = "published"
    b.ex.bind.side_effect = lambda x: x.pool if isinstance(x, Tensor) else x
    b.peer_workspace = Mock()
    b.peer_workspace.at.return_value = "private"
    b.graphs = {}
    for name, count in (("det", 6), ("map", 6), ("joint", 2), ("decoded", 1)):
        g = Schedule(SimpleNamespace(kernels={}))
        for i in range(count):
            if i:
                g.split()
            for _ in range(2 if name == "det" else 1):
                args = (Tensor(1, 32), Tensor(1, 32, pool="old"))
                if not dual:
                    args += (name, i)
                g.call("op", 0, *args)
        b.graphs[name] = [g.finish()]

    b.joint_parts = [b.graph("joint")] * 2
    labels, items = zip(*b.items())
    det = [(1, 0, ("work", "old"))] * 2
    if dual:
        assert labels[:4] == ("perception",) * 3 + ("join",)
        assert items[:3] == ((det * 2, [(1, 1, ("private", "old"))] * 2),) * 3
        assert items[3] == "shared"
        assert labels[4:] == ("joint", "publish", "decoded")
        assert items[4] == (det, [(1, 1, ("private", "old"))] * 2)
        assert items[5] == "published"
    else:
        count = 6 // rounds
        assert labels == ("det",) * count + ("map",) * count + ("joint_decoded",)
        assert [len(group) for group in items] == [2 * rounds] * count + [rounds] * count + [3]
        original = [op for name in b.graphs for group in b.groups(name) for op in group]
        assert [op for group in items for op in group] == original

    b.begin()
    session.pipeline_batch.return_value = SimpleNamespace(item_ns=[1000000] * len(items), board_wall_ns=25000000)
    b.submit(b.items())
    session.pipeline_batch.assert_called_once_with(items, call_limit_ms=40, control=None)
    assert b.times["joint" if dual else "joint_decoded"] == [1] and b.device_ms == 25

    for batched, byte in ((True, True), (False, True), (True, False)):
        b.encoder = SimpleNamespace(batch_c5=batched, stages=lambda camera: [("stage", ("image", camera))])
        b.program.quant = byte
        labels, with_image = zip(*b.items())
        image = list(b.image_groups())
        if rounds == 3 and batched and byte:
            assert labels == ("image_det", "det", "map", "map_joint_decoded")
            det = items[0] + items[1]
            assert with_image == (image[0] + det[:4], det[4:], items[2], items[3] + items[4])
        else:
            assert with_image == (*image, *items)
    b.encoder = None
    b.program.image = object()
    b.pack = lambda _: b.program.image
    b.prepare = lambda meta: setattr(b, "pending", 1)
    session.pipeline_batch.side_effect = RuntimeError("incomplete")
    with pytest.raises(RuntimeError, match="incomplete"):
        Runner(b).run({}, pyramid=object())
    assert b.prev is None and b.pending is None and b.length == 0
    b.ex.advance.assert_not_called()


def test_current_state():
    b = Heads.__new__(Heads)
    b.reset()
    b.program = SimpleNamespace(state={"tracks": ("old", "new")})
    buffers = {"old": 1, "new": 2}

    def advance():
        buffers["old"], buffers["new"] = buffers["new"], buffers["old"]

    b.ex = SimpleNamespace(read=buffers.get, advance=advance)
    b.pending = object()
    assert b.state()["tracks"] == 2
    b.commit()
    assert b.state()["tracks"] == 2
    b.pending = object()
    b.rollback()
    assert b.state()["tracks"] == 2
    b.reset()
    assert b.state() == {}


def test_publish_after_state_swap():
    p = Program({"modules": {}, "frame_graph": {}}, 4)
    p.history("tracks", 1, 32)
    p.reserve(1, 64, "outputs")
    p.constant("dummy", np.ones(32, "f"))
    session = Mock(kernels=[])

    def allocate(size, **kwargs):
        buf = Mock(nbytes=size)
        buf.at.side_effect = lambda offset, n: Mock(offset=offset, nbytes=n)
        return buf

    session.buffer.side_effect = allocate
    ex = Executor(p, [SimpleNamespace(work_size=0)], session)
    assert ex.shared.nbytes == 512
    assert ex.buffers["outputs"].offset == 128
    for start, old in [(128, 0), (0, 384), (128, 0)]:
        view = ex.completed()
        assert (view.offset, view.nbytes) == (start, 384)
        assert ex.buffers["old"].offset == old
        ex.advance()


@pytest.mark.parametrize("start,end", [(-64, 128), (0, 450), (32, 901), (448, 448), (896, 902)])
def test_motion_boundaries(start, end):
    with pytest.raises(ValueError, match="motion row"):
        Motion(None).build(start, end)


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
    b = Heads(weights, 4)
    with Session(b.program.lower(), processes=2, domains=[3, 4]) as session:
        runner = Runner(b.bind(session))
        for i in (0, 1):
            with np.load(Path(os.environ["TL_SD_GOLDEN"]) / f"{i:03}.npz") as g:
                inputs = {k: g["input." + k] for k in ("timestamp", "gt_ego_fut_cmd", "projection_mat")}
                inputs["img_metas"] = [{k: g["input.img_metas.0." + k] for k in ("T_global", "T_global_inv")}]

                def compare_joint(stages, state):
                    # The current outputs and next state have been published.
                    # Replay on a single domain against the same previous state.
                    expected = {k: b.ex.read(t) for k, t in stages["joint"].items()}
                    actual = b.stage("joint")
                    for k, t in actual.items():
                        np.testing.assert_array_equal(b.ex.read(t).view("B"), expected[k].view("B"), err_msg=k)
                    for k, value in b.state().items():
                        np.testing.assert_array_equal(value.view("B"), state[k].view("B"), err_msg=k)

                out = runner.run(inputs, pyramid=g["packed.0"][0].astype("e"), check=compare_joint if i else None).outputs
                delta = out["final_planning"] - g["decoded.final_planning"]
                assert np.linalg.norm(delta, axis=1).max() < 0.1
                if not i:
                    for key in ("map.prediction.5", "det.prediction.5"):
                        ref = g[key].ravel()
                        val = b.ex.read(b.program.exports[key]).ravel()
                        assert np.linalg.norm(val - ref) < 0.05 * np.linalg.norm(ref)
                assert len(b.times["perception"]) == 3
                assert max(b.times["perception"]) < 40


@pytest.mark.parametrize("rgb8", [False, True])
def test_runner_stem(rgb8, monkeypatch):
    from sparsedrive import device
    from sparsedrive.image_packed import PackedEncoder

    session = SimpleNamespace(domains=[3])
    encoder = PackedEncoder.__new__(PackedEncoder)
    encoder.session, encoder.dual, encoder.rgb8 = session, False, rgb8
    encoder.q = {"rgb": (0.5, 128)}
    encoder.quantization = np.ones((2, 4), dtype="f")
    encoder.arena = SimpleNamespace(nbytes=89760 * 256)
    encoder.rgb = Mock()
    b = Heads.__new__(Heads)
    b.graphs = {}
    quant = encoder.quantization.copy()
    b.program = SimpleNamespace(
        image=SimpleNamespace(size=encoder.arena.nbytes), quant=True, constants={"pyramid_quantization": (None, quant)}
    )
    monkeypatch.setattr(device, "Executor", Mock())
    b.run_batch = Mock(return_value={"decoded": {}})
    runner = Runner(b.bind(session, encoder=encoder))
    images = np.zeros((1, 6, 3, 256, 704), dtype="f")
    images[0, 5, :, 3, 4] = [-1, 0.5, 2]
    runner.run({"img": images})
    b.run_batch.assert_called_once_with(b.program.image, {})
    packed = encoder.rgb.write.call_args.args[0]
    assert packed.shape == (6, 256, 704, 3)
    assert packed.dtype == (np.uint8 if rgb8 else np.float16)
    np.testing.assert_array_equal(packed[5, 3, 4], [126, 129, 132] if rgb8 else [-1, 0.5, 2])
    quant[0, 1] = 2
    with pytest.raises(ValueError, match="scales"):
        b.bind(session, encoder=encoder)


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1"
    or not all(os.getenv(k) for k in ("TL_SD_GOLDEN", "TL_SD_PREPARED", "TL_SD_WEIGHTS", "TL_SD_RANGES", "TL_SD_STEM_OUTPUTS")),
    reason="requires two input frames, FP16 stem calibration and same-target decoded outputs",
)
@pytest.mark.parametrize("dual", [False, True] if os.getenv("DSP_ARCH") == "v73" else [False])
def test_fp16_stem_device(dual):
    import json

    import torch

    from sparsedrive.image_conv import quant_range
    from sparsedrive.image_packed import PackedEncoder, packed_kernels

    weights = torch.load(os.environ["TL_SD_PREPARED"], map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
    ranges = json.loads(Path(os.environ["TL_SD_RANGES"]).read_text())
    q = np.array([quant_range(*ranges[f"p{i}"]) for i in range(2, 6)], "f").T.copy()
    workers = 4 if os.environ["DSP_ARCH"] == "v73" else 6
    options = dict(processes=2, domains=[3, 4]) if dual else {}
    if workers == 6:
        options["rpc_pm_qos"] = True
    precision = dict(direct=True, byte=True, rgb8=False)
    image = packed_kernels(**precision, batch_c5=True)
    heads = Heads(weights, workers, quantization=q)
    with Session(image + heads.program.lower(), **options) as session, np.load(os.environ["TL_SD_STEM_OUTPUTS"]) as expected:
        encoder = PackedEncoder(session, os.environ["TL_SD_WEIGHTS"], ranges, dual=dual, **precision)
        runner = Runner(heads.bind(session, index=len(image), encoder=encoder))
        for i in (0, 1):
            with np.load(Path(os.environ["TL_SD_GOLDEN"]) / f"{i:03}.npz") as g:
                inputs = {k: g["input." + k] for k in ("img", "timestamp", "gt_ego_fut_cmd", "projection_mat")}
                inputs["img_metas"] = [{k: g["input.img_metas.0." + k] for k in ("T_global", "T_global_inv")}]
            outputs = runner.run(inputs).outputs
            if workers == 6:
                assert tuple(heads.times) == ("image_det", "det", "map", "map_joint_decoded")
            else:
                assert "image" in heads.times
            assert max(t for values in heads.times.values() for t in values) < 40
            assert len(outputs) == 17
            for name, actual in outputs.items():
                reference = expected[f"{i:03}.{name}"]
                assert actual.shape == reference.shape and actual.dtype == reference.dtype
                assert actual.tobytes() == reference.tobytes(), name


@pytest.mark.parametrize("field", ["timestamp", "T_global", "T_global_inv", "gt_ego_fut_cmd", "projection_mat"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_bad_metadata_before_upload(field, value):
    b = Heads.__new__(Heads)
    b.program, b.ex, b.encoder = Mock(), Mock(), Mock()
    b.reset()
    pose = dict(T_global=np.eye(4), T_global_inv=np.eye(4))
    frame = dict(
        img=object(), timestamp=np.zeros(1), projection_mat=np.zeros((1, 6, 4, 4), "f"), gt_ego_fut_cmd=np.eye(3)[0], img_metas=[pose]
    )
    (pose if field in pose else frame)[field].flat[0] = value
    with pytest.raises(ValueError, match=field):
        Runner(b).run(frame)
    assert not b.ex.mock_calls and not b.encoder.mock_calls
    assert b.pending is None and b.prev is None
