"""SparseDrive resident scheduling and opt-in stage comparisons."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "hexagon"))
from sparsedrive.perception import Perception, OPS
from sparsedrive.geometry import embed_rows
from sparsedrive.projection import rows_kernel
from sparsedrive.dense import anchor_embedding, tiles
from sparsedrive.sampler import fused_sampler
from sparsedrive.resident import Executor, Program, Tensor, metadata, workspace
from tilelang.hexagon.runtime.session import Session, lower_kernels


def bundle(times, limit=18):
    """Partition by single-call measurements, leaving margin for input-dependent work."""
    ends = []
    elapsed = 0
    for i, ms in enumerate(times):
        if elapsed and elapsed + ms > limit:
            ends.append(i)
            elapsed = 0
        elapsed += ms
    return ends + [len(times)]


def test_lifetime():
    a, b, c, d = [Tensor(1, k) for k in (32, 3, 32, 4)]
    calls = [("", None, args) for args in [(a, b), (b, c), (c, d)]]
    assert workspace(calls, [b]) == 384
    assert c.offset == a.offset
    assert len({x.offset for x in [b, c, d]}) == 3
    assert bundle([1.0, 3.0, 6.0, 7.0, 3.0], 10) == [3, 5]


def test_pose():
    t = 1_537_000_000.0
    old = np.eye(4)
    old[1, 3] = 1.0
    inp = dict(timestamp=np.array([t + 0.25]), img_metas=[dict(T_global=np.eye(4), T_global_inv=np.eye(4))], gt_ego_fut_cmd=np.eye(3)[1])
    x, _ = metadata(inp, (t, old))
    np.testing.assert_array_equal(x[16:23], [0.25, 0.25, 1, 1, 0, 1, 0])
    assert x[7] == 1
    x, _ = metadata(inp, (t - 10.0, old))
    np.testing.assert_array_equal(x[16:20], [10.25, 0.5, 0, 1])
    x, _ = metadata(inp, None)
    np.testing.assert_array_equal(x[16:20], [0, 0.5, 0, 0])


def test_projections():
    with pytest.raises(ValueError, match="workers"):
        anchor_embedding(3)
    _, s, *_ = lower_kernels([(anchor_embedding(4), [0])])[0]
    assert s.count("tl_grid_sync(") == 1 and s.count("tl_hexagon_dma_async_submit(") == 4
    assert "tl_hmx_worker_scope" in s and s.count("tl_hexagon_hmx_gemm<") == 4
    for width, offset in ((128, 0), (32, 128), (32, 160), (64, 192)):
        assert f"sd_anchor_layer<{width},{offset},256>" in s
    assert "sd_group_norm" in s and "Q6_W_vdeal_VVR" in s
    _, s, *_ = lower_kernels([(rows_kernel(4), [0])])[0]
    assert "sd_rows(" in s and "sd_warp(" in s
    enum = s.split("enum SdRow")[1].split("{")[1].split("}")[0]
    assert [token.strip() for token in enum.split(",") if token.strip()] == OPS


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_PREPARED") or not os.getenv("TL_SD_GOLDEN"),
    reason="requires device, prepared weights and golden captures",
)
def test_perception_device():
    import torch

    weights = torch.load(os.environ["TL_SD_PREPARED"], map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
    p = Program(weights, 6 if os.getenv("DSP_ARCH") == "v79" else 4)
    plans = [Perception(p).build(name, False) for name in ("det", "map")]
    with np.load(Path(os.environ["TL_SD_GOLDEN"]) / "000.npz") as ref, Session(p.lower()) as s:
        ex = Executor(p, plans, s)
        ex.bind(p.image).write(ref["packed.0"][0].astype("e"))
        ex.bind(p.camera).write(ref["input.projection_mat"])
        pose = np.zeros(32, "f")
        pose[17] = 0.5
        ex.bind(p.pose).write(pose)
        for g in plans:
            times = ex.run(g)
            ex.run(g, bundle(times))
            for key, tensor in g.results.items():
                x = ex.read(tensor).ravel()
                y = ref[key].ravel()
                if key == "det.instance_id":
                    np.testing.assert_array_equal(x[:-1], y)
                    assert x[-1] == 900
                else:
                    assert np.isfinite(x).all() and np.linalg.norm(x - y) <= 0.05 * np.linalg.norm(y), key
                    assert x @ y >= 0.999 * np.linalg.norm(x) * np.linalg.norm(y), key


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_position_across_long_gap():
    """Translation can exceed FP16 range by three orders of magnitude."""
    rng = np.random.default_rng(9)
    x = rng.normal(size=(65, 11)).astype("f")
    x[:, :3] = rng.uniform(-5e7, 5e7, (len(x), 3))
    x[0, :3] = [1, 2, -4]
    inputs, references = [], []
    for start, count, width in ((0, 3, 128), (3, 3, 32), (6, 2, 32), (8, 3, 64)):
        w = np.zeros((width, width), "e")
        w[:, :count] = rng.normal(size=(width, count))
        # Use identity layers after the scaled projection, each with its
        # trained ordering of activation and normalization.
        weights = np.stack([tiles(w)] + [tiles(np.eye(width, dtype="e"))] * 3)
        params = np.zeros((4, 3, width), "f")
        params[0, 0] = rng.normal(size=width)
        params[:, 1] = 1
        inputs.extend((weights, params))
        ref = x[:, start : start + count] @ w[:, :count].astype("f").T + params[0, 0]
        for _ in range(4):
            ref = np.maximum(ref, 0)
            ref = (ref - ref.mean(axis=1, keepdims=True)) / np.sqrt(ref.var(axis=1, keepdims=True) + 1e-5)
        references.append(ref)
    # Use an odd number of rows, the size of the map bank. Include one
    # normal row and an extreme value in the final pair of coordinates.
    lines = rng.normal(size=(33, 40)).astype("f")
    lines[1::2] += np.tile(np.array([30000, 18000], "f"), 20)
    lines[-1, -1] = -5e7
    w0 = np.zeros((256, 128), "e")
    w0[:, :40] = rng.normal(size=(256, 40))
    w1 = np.eye(256, dtype="e")
    affine = np.zeros((2, 3, 256), "f")
    affine[0, 0] = rng.normal(size=256)
    affine[:, 1] = 1
    expected = lines @ w0[:, :40].astype("f").T + affine[0, 0]
    for _ in range(2):
        expected = np.maximum(expected, 0)
        expected = (expected - expected.mean(1, keepdims=True)) / np.sqrt(expected.var(1, keepdims=True) + 1e-5)
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(anchor_embedding(workers), [0]), (embed_rows(40, workers), [0])]) as s:

        def upload(a):
            b = s.buffer(a.nbytes)
            b.write(a)
            return b

        a = upload(x)
        out = s.buffer(len(x) * 256 * 4)
        s.kernels[0](out, a, *map(upload, inputs), len(x))
        actual = np.frombuffer(out.read(), "f").reshape(len(x), 256)
        assert np.isfinite(actual).all()
        for part, ref in zip(np.split(actual, (128, 160, 192), axis=1), references, strict=True):
            assert np.linalg.norm(part - ref) < 0.002 * np.linalg.norm(ref)
            np.testing.assert_allclose(part[0], ref[0], atol=0.02, rtol=0.002)

        s.kernels[1](out, upload(lines), upload(tiles(w0)), upload(tiles(w1)), upload(affine), len(lines))
        actual = np.frombuffer(out.read(expected.nbytes), "f").reshape(expected.shape)
        assert np.isfinite(actual).all()
        error = np.linalg.norm(actual - expected, axis=1) / np.linalg.norm(expected, axis=1)
        assert error.max() < 0.002, error


@pytest.mark.parametrize("rows,points", [(100, 300), (900, 13)])
def test_sampling_interface(rows, points):
    p = Program({"modules": {}, "frame_graph": {}}, 4)
    g = Perception(p)
    xyz, logits, bias = Tensor(rows, points * 3), Tensor(rows + 6, points * 32), Tensor(1, points * 32)
    out = g.sample(xyz, logits, bias)
    assert g.calls == [("", (fused_sampler, rows), (p.image, xyz, logits, p.camera, out, 0, rows, bias))]
    assert out.rows == rows and out.cols == 256 and out.dtype == "f"


def test_initial_queries():
    module = "head.det_head.layers.0"
    data = {
        module: dict(
            offset_weight=np.zeros((64, 256), "e"),
            offset_bias=np.zeros(64, "f"),
            prior=np.zeros((7, 3), "f"),
            logits_weight=np.zeros((416, 256), "e"),
            logits_bias=np.zeros(416, "f"),
        )
    }
    for name, width in (("pos", 128), ("size", 32), ("yaw", 32), ("vel", 64)):
        for layer in range(4):
            prefix = f"head.det_head.anchor_encoder.{name}_fc."
            data[prefix + str(3 * layer)] = dict(weight=np.zeros((width, width), "e"), bias=np.zeros(width, "f"))
            data[prefix + str(3 * layer + 2)] = dict(gamma=np.ones(width, "f"), beta=np.zeros(width, "f"))
    p = Program(dict(modules=data, frame_graph={}), 4)
    x = p.constant("queries", np.zeros((900, 256), "f"))
    a = p.constant("anchors", np.zeros((900, 11), "f"))
    g = Perception(p).initial_queries(x, a)
    assert [key for _, key, _ in g.calls if key == (anchor_embedding,)] == [(anchor_embedding,)]
    assert g.calls[0][2][:2] == (g.results["pos"], a)
    assert all(t.pool in {"constant", "work", "fixed"} for _, _, args in g.calls for t in args if isinstance(t, Tensor))
    logits, camera = g.results["logits"], g.results["camera"]
    assert logits.pool == camera.pool == "fixed"
    assert camera.offset == logits.offset + 900 * 416 * 4
    assert logits.offset + logits.size == camera.offset + camera.size == p.sizes["fixed"]
    assert g.calls[-1][2][-1] == 900
