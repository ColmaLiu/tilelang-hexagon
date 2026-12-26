"""On-chip attention, trajectories, and persistent state of the fused planner."""

from pathlib import Path
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.device import Heads
from sparsedrive.motion import JOINT, motion_rows
from sparsedrive.motion_attention import small_attention
from sparsedrive.motion_ego import ego_kernel, ego_weights
from sparsedrive.motion_history import HISTORY, update_queue, encode_past, prepare_slots, attend_history
from sparsedrive.motion_modes import predict_modes
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.sequence import Run
from tilelang.hexagon.runtime.session import Session, lower_kernels


def test_ego_tiles():
    x = np.random.default_rng(35).normal(size=(256, 256, 9)).astype("e")
    packed = ego_weights(x)
    pixels = packed.reshape(8, 72, 16, 32, 2).transpose(0, 3, 1, 2, 4).reshape(256, 9, 256)
    np.testing.assert_array_equal(pixels, x.transpose(0, 2, 1))


def test_compact_source():
    ops = [update_queue(4), encode_past(32, 4), prepare_slots(4), attend_history(4)]
    queue, encode, slots, attend = [x[1] for x in lower_kernels([(op, [0]) for op in ops])]
    assert "sd_order(" in queue and "tl_grid_sync" in queue and "sd_queue(" in queue
    assert "sd_scatter_anchor<32>" in encode
    assert slots.count("tl_hexagon_hmx_gemm<") == 1
    assert "sd_reduce_slots(" in attend and "sd_projected<false>" in attend
    assert "tl_hexagon_dma_" in attend and "tl_grid_sync" in attend


def test_motion_source():
    ops = [ego_kernel(4), small_attention(True, 4), small_attention(False, 4), predict_modes(4)]
    ego, obj, lanes, modes = [x[1] for x in lower_kernels([(op, [0]) for op in ops])]
    assert "sd_ego_windows<1>" in ego and "sd_ego_windows<2>" in ego
    for src, d in [(obj, 64), (lanes, 32)]:
        assert f"sd_motion_heads<{d},true>" in src and f"sd_motion_heads<{d},false>" in src
        assert f"sd_motion_softmax<{d}>" in src and "tl_grid_sync" in src
        assert "tl_crouton_pack_transposed" not in src
    assert "sd_mode_tiles(" in modes and "sd_mode_skip(" in modes
    assert "sd_mode_layer(" in modes and "sd_prediction(" in modes


def check_history(b, g, frame):
    p = b.program

    def read(name):
        return b.ex.read(p.state[name][1])

    def ref(key):
        return g["after.queue." + key].reshape(-1)

    tracks = read("tracks")
    np.testing.assert_array_equal(tracks[:900, 0].view("i"), ref("prev_instance_id"))
    np.testing.assert_array_equal(tracks[:900, 2].view("i"), ref("period"))
    np.testing.assert_array_equal(tracks[900:, 2].view("i"), ref("ego_period"))
    np.testing.assert_allclose(tracks[:900, 1], ref("prev_confidence"), atol=1e-6)
    np.testing.assert_allclose(read("status").ravel(), ref("prev_ego_status"), atol=0.01, rtol=0.01)
    for key, field, n in [("boxes", "anchor_queue", 11), ("features", "instance_feature_queue", 256)]:
        data = read(key).reshape(901, 4, n)
        for i in range(frame + 1):
            slot = data[:, 3 - frame + i]
            np.testing.assert_allclose(slot[:900].ravel(), ref(f"{field}.{i}"), atol=1e-4, rtol=1e-4)
            ego = ref(f"ego_{field.removeprefix('instance_')}.{i}")
            if key == "features" and i == frame:
                assert np.linalg.norm(slot[900] - ego) < 0.01 * np.linalg.norm(ego)
            else:
                np.testing.assert_allclose(slot[900], ego, atol=1e-4, rtol=1e-4)


def check_full_queue(b):
    # Exercise the final padded group, first match and confidence cutoff.
    ex = b.ex
    graph = b.graphs["joint"][0]
    _, key, args = next(call for call in graph.calls if call[1][0] is update_queue)
    fn = ex.kernels[key]
    tracks, index = args[:2]
    ids, old = args[6:8]
    pose = args[-1]
    previous = np.zeros((901, 4), "f")
    previous[:, 0].view("i")[:] = np.arange(901)
    previous[:, 1] = 0.9
    previous[:, 2].view("i")[:] = 4
    data = np.zeros(32, "f")
    data[:16] = np.eye(4).ravel()
    data[18:20] = 1
    ex.bind(pose).write(data)
    ex.bind(old).write(previous)
    ex.bind(ids).write(np.arange(901, dtype="i"))
    fn(*map(ex.bind, args))
    order = ex.read(index).ravel()
    np.testing.assert_array_equal(order[:2], [2703, 901])
    np.testing.assert_array_equal(order[960:1862], np.arange(902) * 4)
    np.testing.assert_array_equal(order[1888 : 1888 + 3604], np.arange(3604))
    np.testing.assert_array_equal(ex.read(tracks)[:, 2].view("i"), 4)
    previous[:3, 0].view("i")[:] = -1
    previous[0, 1] = 0.2
    current = np.arange(901, dtype="i")
    current[:3] = [-1, 0, 2047]
    data[18] = 0
    ex.bind(pose).write(data)
    ex.bind(ids).write(current)
    ex.bind(old).write(previous)
    fn(*map(ex.bind, args))
    state = ex.read(tracks).view("i")
    np.testing.assert_array_equal(state[:3, 3], [1, -1, -1])
    np.testing.assert_array_equal(state[[0, 1, 2, 900], 2], [4, 1, 1, 1])


def short_kernel():
    @T.prim_func
    def short(q: T.Tensor((96, 512), "float32"), k: T.Tensor((384, 512), "float32"), v: T.Tensor((384, 512), "float32")):
        with T.Kernel(4, num_workers=4) as wk:
            T.import_source(HISTORY)
            for i in T.serial(24):
                r = i * 4 + wk
                T.evaluate(
                    T.call_extern(
                        "void", "sd_short_vector", T.address_of(q[r, 0]), T.address_of(k[r * 4, 0]), T.address_of(v[r * 4, 0]), 2 + r % 3
                    )
                )

    return short


def check_short(session):
    rng = np.random.default_rng(51)
    # Invalid keys and values must not contribute to any weighted sum.
    q = rng.normal(size=(96, 8, 64)).astype("f")
    k = rng.normal(size=(96, 4, 8, 64)).astype("f")
    v = rng.normal(size=k.shape).astype("f")
    ref = np.zeros_like(q)
    for r in range(len(q)):
        n = 2 + r % 3
        k[r, n:] = v[r, n:] = np.nan
        t = (k[r, :n] * q[r]).sum(-1) / 8
        e = np.exp(t - t.max(0))
        ref[r] = np.sum(v[r, :n] * (e / e.sum(0))[:, :, None], axis=0)
    args = []
    for x in (q, k, v):
        dev = session.buffer(x.nbytes)
        dev.write(x)
        args.append(dev)
    session.kernels[-1](*args)
    got = np.frombuffer(args[0].read(), "f").reshape(q.shape)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def check_angles(b, session):
    # Large arguments expose reciprocal and cancellation errors that
    # a relative norm over all features can hide.
    wave = np.repeat(np.logspace(0, 4, 64, dtype="f"), 2)
    positions = np.linspace(-55, 55, 1536, dtype="f").reshape(-1, 2)
    angles = positions[:, ::-1, None] * np.float32(2 * np.pi) / wave[::2]
    expected = np.stack([np.sin(angles), np.cos(angles)], axis=-1).reshape(-1, 256)
    batch = (len(positions) + 17) // 18
    coords = np.zeros((batch, 64), "f")
    padded = np.pad(positions, ((0, batch * 18 - len(positions)), (0, 0)))
    coords[:, :36] = padded.reshape(batch, 36)
    jobs = []
    fn = b.ex.kernels[(motion_rows,)]
    w = session.buffer(wave.nbytes)
    w.write(wave)
    inputs = session.buffer(coords.nbytes)
    inputs.write(coords)
    size = 18 * 256 * 4
    outputs = session.buffer(batch * size)
    for i in range(batch):
        x = inputs.at(i * 256, 256)
        args = (outputs.at(i * size, size), x, w, x, x, x, JOINT.index("Modes"), 18, 256, 1, 0, 18)
        jobs.append(Run(fn, args))
    session.run_sequence(jobs)
    result = np.frombuffer(outputs.read(), "f").reshape(-1, 256)[: len(positions)]
    np.testing.assert_allclose(result, expected, atol=1e-4, rtol=1e-5)


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_PREPARED") or not os.getenv("TL_SD_GOLDEN"),
    reason="requires device, prepared weights and golden captures",
)
def test_fused_joint_device():
    import torch
    from test_tilelang_hexagon_sparsedrive_motion import frozen

    params = torch.load(os.environ["TL_SD_PREPARED"], map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
    b = Heads(params, 6 if os.getenv("DSP_ARCH") == "v79" else 4, fused=True)
    with Session(b.program.lower() + [(short_kernel(), [0])]) as session:
        check_short(session)
        b.bind(session)
        for i in (0, 3):
            with np.load(Path(os.environ["TL_SD_GOLDEN"]) / f"{i:03}.npz") as g:
                frozen(b, g, i)
                check_history(b, g, i)
        check_full_queue(b)
        check_angles(b, session)
