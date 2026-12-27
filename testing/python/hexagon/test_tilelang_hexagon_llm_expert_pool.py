"""MoE experts as records of the bundle, and decoding with only some of them in
memory: the file's layout, the placement of the pools, and Decoders in
hexagon-sim against the same model with every expert resident."""

import json
import os
import sys
from pathlib import Path

import pytest
import torch

import tilelang.hexagon.runtime.session as runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.kernels.lfm import decode_moe_q4 as moe  # noqa: E402
from engine.kernels.lfm import prefill_moe_w8a8 as moe_prefill  # noqa: E402
from engine.kernels.qwen3 import decode_q4 as qwen, prefill_moe_w8a8 as qwen_prefill  # noqa: E402
from engine.model.config import Config  # noqa: E402
from engine.model.tiny import tiny_lfm2_moe_decode, tiny_qwen3_moe  # noqa: E402
from engine.runtime import stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.weights import bundle  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from qwen3_moe_test_utils import QWEN3_30B_A3B  # noqa: E402
from test_tilelang_hexagon_llm_qwen3_stages import host_session as host_session  # noqa: E402

V79 = {"kind": "hexagon", "mcpu": "hexagonv79"}
V73 = {"kind": "hexagon", "mcpu": "hexagonv73"}
EXPERTS = ["moe.w13", "moe.w13.scale", "moe.w2", "moe.w2.scale"]
TINY = {"lfm2": tiny_lfm2_moe_decode, "qwen3": lambda: tiny_qwen3_moe(3)}


@pytest.fixture(scope="module", params=TINY)
def packed(request, tmp_path_factory):
    """A tiny model of each family, with its experts in records."""
    c, w = TINY[request.param]()
    path = str(tmp_path_factory.mktemp("expert_pool") / "tiny.bundle")
    return c, w, path, bundle.write(path, c.to_dict(), *build_tensors(c, w, expert_records=True))


def _stacked(tensors: dict) -> dict:
    return {name: t[:4] for name, t in tensors.items()}


def _bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint8).numpy().tobytes()


# ---- the file ---------------------------------------------------------------


def test_records_hold_each_expert_once(packed, tmp_path):
    c, w, path, header = packed
    E, r = c.moe.experts, header["records"]
    assert header == bundle.read_header(path)
    assert r["tensors"] == EXPERTS and r["count"] == len(c.moe_layers) * E
    assert r["stride"] % 4096 == 0 and (header["data_offset"] + r["offset"]) % 4096 == 0
    end = 0
    for name in EXPERTS:
        piece = r["pieces"][name]
        assert piece["offset"] == end and piece["offset"] % 128 == piece["nbytes"] % 128 == 0
        end += piece["nbytes"]
    assert end <= r["stride"] < end + 4096

    # The same tensors as in the stacked layout, whose header has no trace of records.
    tensors, quant = build_tensors(c, w, expert_records=True)
    stacked = str(tmp_path / "stacked.bundle")
    old = bundle.write(stacked, c.to_dict(), _stacked(tensors), quant)
    assert "records" not in old and all("stride" not in t for t in old["tensors"].values())
    for name in header["tensors"]:
        want = _bytes(bundle.read_tensor(stacked, old, name))
        assert _bytes(bundle.read_tensor(path, header, name)) == want, name
        assert _bytes(bundle.map_tensor(path, header, name)) == want, name
    raw = Path(path).read_bytes()
    assert len(raw) == header["data_offset"] + bundle.data_size(header)
    for e in (0, E + 1, r["count"] - 1):
        for name in EXPERTS:
            size = old["tensors"][name]["nbytes"] // r["count"]
            entry = bundle._read_bytes(stacked, old, name, e * size, size)
            at = header["data_offset"] + r["offset"] + e * r["stride"] + r["pieces"][name]["offset"]
            assert raw[at : at + size] == entry
    assert bundle.has_normal_scales(path, header) == bundle.has_normal_scales(stacked, old)
    ids = torch.tensor([11, 23, 19])
    assert BundleModel(path).generate(ids, 3) == BundleModel(stacked).generate(ids, 3)


def test_only_qwen3_moe_has_records_by_default():
    c, w = tiny_lfm2_moe_decode()
    assert "records" not in bundle.declare(c.to_dict(), *build_tensors(c, w))[0]
    c, w = tiny_qwen3_moe()
    assert "records" in bundle.declare(c.to_dict(), *build_tensors(c, w))[0]


def test_padded_pieces(tmp_path):
    """Entries of 100, 8 and 4100 bytes: pieces are padded to cache lines and records to pages."""
    torch.manual_seed(0)
    data = {name: torch.randint(-128, 128, (5, n), dtype=torch.int8) for name, n in (("a", 100), ("b", 8), ("c", 4100), ("d", 7))}
    tensors = {name: (t, "int8", tuple(t.shape), "row_major", *([True] if name != "d" else [])) for name, t in data.items()}
    path = str(tmp_path / "x.bundle")
    header = bundle.write(path, {}, tensors, {})
    r = header["records"]
    assert r["pieces"] == {"a": {"offset": 0, "nbytes": 128}, "b": {"offset": 128, "nbytes": 128}, "c": {"offset": 256, "nbytes": 4224}}
    assert r["stride"] == 8192 and header["tensors"]["d"]["offset"] == 5 * 8192
    for name, t in data.items():
        assert torch.equal(bundle.read_tensor(path, header, name), t) and torch.equal(bundle.map_tensor(path, header, name), t)
    with pytest.raises(ValueError, match="different numbers of entries"):
        bundle.declare({}, {**tensors, "e": (None, "int8", (4, 8), "row_major", True)}, {})


class _File:
    """A buffer whose loads read a local file."""

    def __init__(self, nbytes):
        self.data, self.offset, self.nbytes, self.requests = bytearray(nbytes), 0, nbytes, []

    def at(self, offset, nbytes):
        view = _File(0)
        view.data, view.offset, view.nbytes, view.requests = self.data, self.offset + offset, nbytes, self.requests
        return view

    def write(self, raw):
        self.data[self.offset : self.offset + len(raw)] = raw

    def load(self, path, start, piece=None, stride=None):
        self.requests.append((start, piece, stride))
        piece, stride = piece or self.nbytes, stride or 0
        raw = Path(path).read_bytes()
        got = b"".join(raw[start + i * stride :][:piece] for i in range(self.nbytes // piece))
        self.write(got)
        return len(got)


def test_loads_of_any_part(packed):
    """From the host and on the device, parts of a tensor in records are those of the stack."""
    _, _, path, header = packed
    t = header["tensors"]["moe.w13.scale"]
    entry, count = t["nbytes"] // t["shape"][0], t["shape"][0]
    want = _bytes(bundle.read_tensor(path, header, "moe.w13.scale"))
    for start, nbytes, requests in (
        (0, count * entry, 1),
        (3 * entry, 2 * entry, 1),
        (entry, entry, 1),
        (entry + 128, 256, 1),
        (entry - 128, 256, 2),
        (128, 3 * entry, 3),
    ):
        for device in (None, path):
            buf = _File(nbytes)
            bundle.load_bytes(buf, path, header, "moe.w13.scale", start, nbytes, device)
            assert buf.data == want[start : start + nbytes]
        assert len(buf.requests) == requests


# ---- placement ---------------------------------------------------------------


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """Qwen3-30B-A3B's config and bundle header."""
    path = tmp_path_factory.mktemp("30b")
    (path / "config.json").write_text(json.dumps(QWEN3_30B_A3B))
    c = Config.from_hf(path)
    header, reserved, _ = bundle.declare(c.to_dict(), *build_tensors(c, {}))
    return c, {**header, "data_offset": bundle.data_offset(reserved)}


@pytest.mark.parametrize("gb", [4, 6, 8, 10, 12])
def test_30b_fits_with_a_pool(big, gb):
    c, header = big
    nbytes, record = gb * 10**9, 2_506_752
    parts, plan = stages.plan_qwen3(c, header, 4096, "auto", 4096, target=V79, expert_pool=nbytes)
    assert [i for st in parts for i in st.layers] == list(range(48))
    assert [st.process for st in parts] == list(range(len(parts))) and len(parts) <= 4
    assert max(plan.check()) <= stages.PROCESS_BUDGET
    slots = [plan.pools[st.process].slots for st in parts]
    assert slots == [nbytes // record * len(st.layers) // 48 for st in parts]
    assert sum(slots) * record <= nbytes < (sum(slots) + len(parts) + 1) * record
    for st in parts:
        pool = plan.pools[st.process]
        assert (pool.first, pool.records, st.first_record) == (st.layers.start * 128, len(st.layers) * 128, 0)
        assert pool.start == header["data_offset"] + header["records"]["offset"] + pool.first * header["records"]["stride"]
        assert pool.start % 4096 == 0 and all(size < 1 << 31 for size in pool.buffers.values())
        # No expert has a place outside the pool.
        assert not any((st.index, name) in plan.views for name in EXPERTS) and (st.index, "experts") not in plan.buffers
    if len(parts) > 1:
        with pytest.raises(ValueError, match="no Qwen3-MoE placement fits"):
            stages.plan_qwen3(c, header, 4096, len(parts) - 1, 4096, target=V79, expert_pool=nbytes)


@pytest.mark.parametrize("gb, layers", [(1, [12, 12]), (3, [13, 11]), (4, [13, 11])])
def test_8b_keeps_its_processes_with_a_pool(gb, layers):
    """LFM2-8B-A1B needs two processes with all experts, and its unrolled kernels keep to two."""
    from test_tilelang_hexagon_llm_lfm2_moe_decode import _real_config
    from test_tilelang_hexagon_llm_lfm2_moe_stages import _tensors

    c = _real_config()
    header, reserved, _ = bundle.declare(c.to_dict(), *_tensors(c, expert_records=True))
    header = {**header, "data_offset": bundle.data_offset(reserved)}
    parts, plan = stages.plan_lfm2_moe(c, header, 4096, "auto", 4096, target=V79, expert_pool=gb * 10**9)
    assert stages.slot_limit(header) == 585 and [len(st.layers) for st in parts] == layers
    assert max(plan.check()) <= plan.budget and 0 <= gb * 10**9 // 5_849_088 - sum(pool.slots for pool in plan.pools.values()) < len(layers)
    (one,), _ = stages.plan_lfm2_moe(c, header, 4096, 1, 4096, target=V79, expert_pool=10**9)
    assert len(one.layers) == 24
    # The prefill's scratch counts, and its processes use the same pools.
    _, resident = stages.plan_lfm2_moe(c, header, 4096, 2, 4096, target=V79, prefill_rows="auto")
    parts, both = stages.plan_lfm2_moe(c, header, 4096, "auto", 4096, target=V79, prefill_rows="auto", expert_pool=gb * 10**9)
    assert [len(st.layers) for st in parts] == layers and both.pools == plan.pools and max(both.check()) <= both.budget
    added = {key: buf.nbytes for key, buf in both.buffers.items() if key not in plan.buffers}
    assert added.pop("extra_x") == 3 * 1024 * c.dim * 4
    assert added == {key: resident.buffers[key].nbytes for key in ("batch_x", (0, "prefill"), (1, "prefill"))}
    with pytest.raises(ValueError, match="no LFM2-MoE placement fits"):
        stages.plan_lfm2_moe(c, header, 4096, 1, 4096, target=V79, prefill_rows="auto", expert_pool=4 << 30)


def test_pool_sizes(big):
    c, header = big
    assert stages.slot_limit(header) == 1365  # w1 and w3 of 1.5 MB in less than 2 GiB
    record = 2_506_752
    plan = stages.plan_qwen3(c, header, 4096, 1, 4096, target=V79, expert_pool=8 * record)[1]
    assert plan.pools[0].slots == 8
    with pytest.raises(ValueError, match=rf"room for 7 of the experts.*a token needs 8.*at least {8 * record} bytes"):
        stages.plan_qwen3(c, header, 4096, 1, 4096, target=V79, expert_pool=8 * record - 1)
    with pytest.raises(ValueError, match="room for 4 of the experts of its 11 MoE layers"):
        stages.plan_qwen3(c, header, 4096, 3, 4096, target=V79, expert_pool=20 * record)


def test_layer_batches(packed, host_session, monkeypatch):
    """One full group then a tail, with separate residuals and absolute batch indices."""
    from tilelang.hexagon import target

    c, _, path, header = packed
    monkeypatch.setattr(target, "hexagon_arch", lambda _: "v79")
    size = sum(p["nbytes"] for p in header["records"]["pieces"].values())
    d = Decoder(path, path, 768, 768, processes=1, expert_pool=c.moe.experts * size, prefill_rows=128, prefill_workers=4)
    try:
        (st,) = d.stages
        runs = []

        def pipeline(calls, steps):
            assert steps == 1
            d.session._pipeline_plan(calls)
            runs.append([(*args[-4:], args[st.residual_arg]) for _, _, args in calls])

        monkeypatch.setattr(d.session, "pipeline", pipeline)
        d.prefill([1] * 650, 7)
        assert len(d._layer_slots) == 4 and d.last_run_seconds() == 0.5
        assert runs == [
            [(layer, 7, 650, batch, d._layer_slots[batch % 4]) for layer in range(c.layers) for batch in group]
            for group in (range(4), range(4, 6))
        ]
        assert d.batch_x is d._layer_slots[1]
        d.prefill([1] * 3, 657)
        assert d.batch_x is d._layer_slots[0]
        assert len(runs[-1]) == 1
        only, pos0, n, step, residual = runs[-1][0]
        assert (only, pos0, n, step.first, residual) == (-1, 657, 3, 0, d.batch_x)
    finally:
        d.close()


def test_residual_budget(packed):
    """Keep the pool and stage cut even if only two batches or one will fit."""
    c, _, _, header = packed
    rows = 128
    size = sum(piece["nbytes"] for piece in header["records"]["pieces"].values())
    if c.is_qwen3:
        _, plan = stages.plan_qwen3(c, header, 768, 1, 768, target=V79, rows=rows, expert_pool=c.moe.experts * size)
    else:
        _, plan = stages.plan_lfm2_moe(c, header, 768, 1, 768, target=V79, prefill_rows=rows, expert_pool=c.moe.experts * size)
    slot = plan.buffers["batch_x"].nbytes
    assert plan.buffers.pop("extra_x").nbytes == 3 * slot
    (base,) = plan.check()
    plan.budget = base + slot
    stages.reserve_layer_batches(plan, c, "v79", rows, 768)
    assert plan.buffers.pop("extra_x").nbytes == slot
    plan.budget = base
    stages.reserve_layer_batches(plan, c, "v79", rows, 768)
    assert "extra_x" not in plan.buffers


def test_a_process_can_hold_several_stages(packed):
    """One pool serves them. Its records start with the process's first MoE layer."""
    c, _, _, header = packed
    E, first = c.moe.experts, c.layers - len(c.moe_layers)
    size = sum(p["nbytes"] for p in header["records"]["pieces"].values())
    parts = [
        stages.Stage(i, r, 1, i == 0, i == 2) for i, r in enumerate((range(first), range(first, first + 1), range(first + 1, c.layers)))
    ]
    (pool,) = stages.expert_pools(c, header, [st for st in parts if st.layers], 1 << 40).values()
    assert (pool.first, pool.records, pool.slots) == (0, len(c.moe_layers) * E, len(c.moe_layers) * E)  # capped
    assert [st.first_record for st in parts] == [None, 0, E]
    (pool,) = stages.expert_pools(c, header, parts[2:], 1 << 40).values()
    assert pool.first == E and parts[2].first_record == 0
    assert pool.start - header["data_offset"] - header["records"]["offset"] == E * header["records"]["stride"]
    (pool,) = stages.expert_pools(c, header, parts[1:], c.moe.top_k * size).values()
    assert pool.slots == c.moe.top_k


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"streamed": True}, "Remove --streamed"),
        ({"streamed_kv": True}, "Remove --streamed"),
        ({"tensor_parallel": True}, "Remove --tensor-parallel"),
        ({"overlap": True}, "Remove --tensor-parallel and --overlap"),
        ({"expert_pool": 0}, "positive number of bytes"),
        ({"expert_pool": 1.5}, "positive number of bytes"),
        ({"expert_pool": 1}, "room for 0 of the experts"),
        ({"device_path": None}, "give its path there"),
    ],
)
def test_rejected_requests(packed, monkeypatch, options, message):
    path = packed[2]
    monkeypatch.setattr(runtime, "lower_kernels", lambda *_, **__: pytest.fail("lowered a kernel"))
    with pytest.raises(ValueError, match=message):
        Decoder(path, **{"device_path": path, "max_pos": 256, "max_tokens": 64, "expert_pool": 1 << 30, **options})


@pytest.mark.parametrize("target", [V73, V79])
def test_qwen3_moe_prefill_buffers(big, target):
    c, header = big
    args = (c, header, 4096, "auto", 4096)
    steps, decode = stages.plan_qwen3(*args, target=target, expert_pool=8_000_000_000)
    parts, both = stages.plan_qwen3(*args, target=target, expert_pool=8_000_000_000, rows="auto")
    assert decode.processes == both.processes == 3
    for split in (steps, parts):
        assert [len(st.layers) for st in split] == ([1] * c.layers if target == V73 else [16, 17, 15])
        assert [st.process for st in split for _ in st.layers] == [0] * 16 + [1] * 17 + [2] * 15
    assert both.pools == decode.pools and max(both.check()) <= both.budget
    assert both.buffers["batch_x"].nbytes == 512 * 2048 * 4
    residual = both.buffers["batch_x"].nbytes
    if target == V79:
        assert both.buffers["extra_x"].nbytes == 3 * residual
        residual += both.buffers["extra_x"].nbytes
    else:
        assert "extra_x" not in both.buffers
    for i in range(both.processes):
        assert both.views[i, "hid"][2] == both.views[i, "queries"][2] == 512 * 4096 * 2
        assert both.views[i, "codes"][2] == 512 * 2048
        assert both.views[i, "expert_out"][2] == 512 * 9 * 2048 * 4
        assert (i, "partial") not in both.views
        assert both.check()[i] - decode.check()[i] == residual + both.buffers[i, "prefill"].nbytes


def test_rejected_bundles(packed, tmp_path):
    from engine.weights.tiny_q4 import tiny_qwen3

    c, w, path, _ = packed
    tensors, quant = build_tensors(c, w, expert_records=True)
    stacked = str(tmp_path / "stacked.bundle")
    bundle.write(stacked, c.to_dict(), _stacked(tensors), quant)
    with pytest.raises(ValueError, match="quantize.py --rtn --expert-records"):
        Decoder(stacked, stacked, 256, 64, expert_pool=1 << 30)
    dense, w, q = tiny_qwen3(vocab=1409, layers=3)
    bundle.write(stacked, dense.to_dict(), *build_tensors(dense, w, q))
    with pytest.raises(ValueError, match="Qwen3 has none"):
        Decoder(stacked, stacked, 512, 64, expert_pool=1 << 30)
    with pytest.raises(ValueError, match="has no experts"):
        build_tensors(dense, w, q, expert_records=True)


@pytest.mark.parametrize("processes", [1, 2])
def test_bindings(packed, host_session, processes):
    """The slots and control page of its process's pool, and the first record before the position."""
    c, _, path, header = packed
    E, K = c.moe.experts, c.moe.top_k
    size = sum(p["nbytes"] for p in header["records"]["pieces"].values())
    d = Decoder(path, path, 256, 64, processes=processes, expert_pool=(len(c.moe_layers) * K + 5) * size)
    try:
        assert (d.prefill_rows, d.w8a8) == (512, True)
        assert len(d.pools) == processes
        assert len(d.stages) == c.layers
        assert sum(pool.slots for pool in d.pools) <= len(c.moe_layers) * K + 5
        args = qwen.kernel_args(c, True).buffers if c.is_qwen3 else moe.POOL_ARGS
        offsets = [0] * processes
        workspaces = {}
        pools = sorted(d.pools, key=lambda pool: pool.process)
        for st in d.stages:
            if not any(map(c.is_moe_layer, st.layers)):
                assert st.first_record is None
                continue
            pool = pools[st.process]
            offset = offsets[st.process]
            named = dict(zip(args, st.decode))
            assert [named[name].id for name in EXPERTS] == [buf.id for buf in pool.buffers]
            assert named["pool"].id == pool.control.id and named["pool"].offset == 0
            assert st.decode[len(args) :] == ([len(st.layers), offset] if c.is_qwen3 else [offset])
            assert st.first_record == offset and pool.path == path
            offsets[st.process] += sum(map(c.is_moe_layer, st.layers)) * E
            if d.prefill_rows:
                names = qwen_prefill.buffer_args(c, True) if c.is_qwen3 else moe_prefill.POOL_ARGS
                same = dict(zip(names, st.prefill))
                assert all(same[name] is named[name] for name in (*EXPERTS, "pool", "kv_k", "kv_v", "moe.router"))
                if c.is_qwen3:
                    workspace = tuple(same[k] for k in qwen_prefill.scratch_shapes(c, d.prefill_rows))
                    assert workspace == workspaces.setdefault(st.process, workspace)
                    assert all(buf.processes == (st.process,) for buf in workspace)
                else:
                    assert same["conv_state"] is named["conv_state"]
                assert st.prefill[len(names) :] == [offset]
        assert offsets == [p.records for p in pools]
        assert d.pool_stats() == (0,) * 6
    finally:
        d.close()
    d = Decoder(path, path, 256, 64, prefill_rows=None)
    assert d.pools == [] and d.pool_stats() is None
    d.close()
    d = Decoder(path, path, 256, 64, prefill_rows=None, expert_pool=1 << 30)
    assert d.pools and d.prefill_rows is None and not any(st.prefill for st in d.stages)
    d.close()


def test_pools_of_all_sizes_share_kernels(packed, host_session, monkeypatch):
    """A kernel takes minutes to build, so its source must not depend on the pool's size."""
    c, _, path, header = packed
    size, least = sum(p["nbytes"] for p in header["records"]["pieces"].values()), len(c.moe_layers) * c.moe.top_k
    lower, sources = runtime.lower_kernels, []

    def record(kernels, target):
        sources.append([str(func.body) for func, _ in kernels])
        return lower(kernels, target)

    monkeypatch.setattr(runtime, "lower_kernels", record)
    seen = []
    for slots in (least, least + 3):
        sources.clear()
        d = Decoder(path, path, 256, 64, processes=2, expert_pool=slots * size)
        seen.append(([pool.slots for pool in d.pools], list(sources)))
        d.close()
    assert seen[0][0] != seen[1][0] and seen[0][1] == seen[1][1]


def test_command_line():
    import argparse

    from engine.runtime import cli

    p = argparse.ArgumentParser()
    cli.add_placement_arguments(p)
    assert cli.placement_options(p.parse_args(["--expert-pool", "1.5"]))["expert_pool"] == 1_500_000_000
    assert "expert_pool" not in cli.placement_options(p.parse_args([]))
    for bad in ("0", "-1", "x", "nan", "inf"):
        with pytest.raises(SystemExit):
            p.parse_args([f"--expert-pool={bad}"])


def test_bench_line():
    from bench import pool_line
    from tilelang.hexagon.runtime.pool import PoolStats

    line = pool_line(PoolStats(20, 60, 20, 0, 50_000_000, 0.03), 10)
    assert line == "experts per token: 6.0 hits, 2.0 misses (75.0% hits), 5.00 MB read, 3.00 ms waited, summed over workers"
    assert "0.0% hits" in pool_line(PoolStats(0, 0, 0, 0, 0, 0.0), 10)


# ---- in the simulator --------------------------------------------------------
PROMPT, STEPS = [1, 523, 77, 3001], 7


def _run(d) -> dict:
    ids, logits = d.run(PROMPT, 0, STEPS, len(PROMPT))
    run = {"ids": ids, "logits": logits, "kv": [t for k, v, _ in d.kv_positions(STEPS) for t in (k, v)], "conv": d.conv_states()}
    run["scores"] = d.score(ids)
    return run


def _check_equal(got, want):
    assert got["ids"] == want["ids"] and got["scores"] == want["scores"]
    assert torch.equal(got["logits"], want["logits"]) and torch.equal(got["conv"], want["conv"])
    assert len(got["kv"]) == len(want["kv"]) and all(map(torch.equal, got["kv"], want["kv"]))


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
def test_decoder_in_the_simulator(packed, monkeypatch, tmp_path):
    """With the fewest slots and with some more, on one process and on two, and
    with three stages that share a process's pool: every bit of the resident run.
    A failed read is an error, after which the Decoder goes on."""
    from test_tilelang_hexagon_llm_lfm2_moe_stages_sim import SimSession
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    c, _, path, header = packed
    K, E, L = c.moe.top_k, c.moe.experts, len(c.moe_layers)
    size = sum(p["nbytes"] for p in header["records"]["pieces"].values())
    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: os.environ.get("HEXAGON_DSP_ARCH", "v79"))
    monkeypatch.setattr(runtime, "Session", SimSession)

    def decoder(name, **options):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(SimSession, "workdir", tmp_path / name)
        return Decoder(path, path, 256, 64, prefill_rows=None, **options)

    d = decoder("resident", processes=1)
    want = _run(d)
    d.close()
    # As the host's reference, so that the runs do not agree on nonsense.
    ref = BundleModel(path).decode_model
    state = ref.new_state()
    with torch.no_grad():
        logits = [ref.decode(token, state) for token in want["ids"][:STEPS]]
    assert want["ids"][len(PROMPT) :] == [int(x.argmax()) for x in logits[len(PROMPT) - 1 :]]

    asked = 2 * STEPS * L * K
    for name, processes, slots in (("fewest", 1, K), ("more", 1, K + 5), ("two", 2, L * K), ("two-more", 2, L * K + 7)):
        d = decoder(name, processes=processes, expert_pool=slots * size)
        got = _run(d)
        stats = d.pool_stats()
        print(f"\n{c.family}, {processes} process(es), {[pool.slots for pool in d.pools]} slots: {stats}")
        _check_equal(got, want)
        assert stats.requests == 2 * STEPS * L and stats.hits + stats.misses == asked
        assert stats.bytes_read == stats.misses * size and stats.wait_seconds > 0
        d.close()

    # Force three stages onto one process on both architectures.
    make = stages._stages

    def one_process(*args):
        parts = make(*args)
        for st in parts:
            st.process = 0
        return parts

    monkeypatch.setattr(stages, "_stages", one_process)
    monkeypatch.setattr(stages, "_layer_stages", one_process)
    d = decoder("shared", processes=3, expert_pool=(K + 3) * size)
    assert [pool.slots for pool in d.pools] == [K + 3] and d.stages[-1].first_record in range(E, L * E, E)
    _check_equal(_run(d), want)

    d.session.broken = True
    with pytest.raises(runtime.PoolError):
        d.run(PROMPT, 0, STEPS, len(PROMPT))
    d.session.broken = False
    d.reset()
    _check_equal(_run(d), want)
    d.close()
