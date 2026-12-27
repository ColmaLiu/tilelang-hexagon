"""Staged Qwen3-MoE prefill and the decode that consumes its KV cache."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from tilelang.hexagon.runtime.session import lower_kernels
from test_tilelang_hexagon_llm_expert_pool_prefill import PoolSession, SimSession, pool_session as pool_session, sim_session as sim_session
from test_tilelang_hexagon_llm_lfm2_moe_prefill import DECODE_TOL, HOST_MEDIAN_TOL, HOST_TOL, _half_tables
from test_tilelang_hexagon_llm_qwen3_moe_decode import vtcm
from test_tilelang_hexagon_llm_qwen3_moe_stages import V73, V79, real
from test_tilelang_hexagon_llm_qwen3_stages import host_session as host_session
from engine.kernels import make_prefill
from engine.kernels.qwen3 import prefill_moe_w8a8 as kernel
from engine.model.tiny import tiny_qwen3_moe
from engine.runtime.decoder import Decoder
from engine.weights import bundle
from engine.weights.evaluate import BundleModel, StreamedW8A8Model
from engine.weights.q4 import build_tensors

PROMPTS = ([1, 523, 77, 3001, 95, 212, 7, 12, 6, 8], [11, 32, 91, 71])
STEPS = 3


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    c, w = tiny_qwen3_moe(3, layers=2)
    path = str(tmp_path_factory.mktemp("qwen3_prefill") / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w))
    return path


@pytest.mark.parametrize(("target", "workers", "rows", "by_layer"), [(V79, 6, 512, False), (V79, 6, 512, True), (V73, 4, 1024, False)])
def test_30b_prefill_lowers(tmp_path, target, workers, rows, by_layer):
    c, h = real(tmp_path, 48)
    shapes = {k: tuple(t["shape"]) for k, t in h["tensors"].items()}
    f = kernel.make_prefill(c, shapes, rows, 4096, 4096, range(16), workers=workers, target=target, slots=1365, by_layer=by_layer)
    ((_, source, params, _),) = lower_kernels([(f, [])], target)
    arena, shared = vtcm(source)
    assert arena * workers + shared <= 8 << 20
    assert len(params) == len(kernel.buffer_args(c, True)) + 4 + int(by_layer)
    assert "tl_pool_request_scan(" in source and "tl_pool_release(" in source
    assert ("tl_pool_prefetch_scan(" in source) == by_layer


def test_default_prefill_and_opt_out(model, host_session):
    h = bundle.read_header(model)
    with closing(Decoder(model, max_pos=256, max_tokens=64, processes=2)) as d:
        assert d.w8a8 and d.prefill_rows == 512 and d.prefill_workers == 4
        names = kernel.buffer_args(d.c, False)
        for st in d.stages:
            args = dict(zip(names, st.prefill, strict=True))
            assert args["batch_x"] is d.batch_x
            assert [args["kv_k"], args["kv_v"]] == st.kv
        shapes = {k: tuple(t["shape"]) for k, t in h["tensors"].items()}
        f = make_prefill(d.c, shapes, 128, 256, 64, workers=4)
        assert len(f.params) == len(names) + 3
    with closing(Decoder(model, max_pos=256, max_tokens=64, w8a8=False)) as d:
        assert not d.w8a8 and d.prefill_rows is None


def test_host_batch_arithmetic(model, monkeypatch):
    _half_tables(monkeypatch)
    arch = os.environ.get("HEXAGON_DSP_ARCH", "v79")
    eager = BundleModel(model, token_batch=True, arch=arch, rows=128)
    streamed = StreamedW8A8Model(model, arch=arch, rows=128)
    ids = torch.arange(131)
    assert torch.equal(eager.run(ids, eager.new_state()), streamed.layer_major([ids])[0])


def snapshot(d, prompt, *, forced=False):
    """The prompt except for the last token, then greedy continuation as in generate."""
    d.reset()
    n = len(prompt) - 1
    if forced:
        _, pp = d.run(prompt[:-1], 0, n, n)
    else:
        d.prefill(prompt[:-1])
        last = (n - 1) % d.prefill_rows + 1
        pp = torch.frombuffer(bytearray(d.batch_x.read()), dtype=torch.float32).view(-1, d.c.dim)[:last]
    cache = [t for k, v, _ in d.kv_positions(n) for t in (k, v)]
    ids, logits = [prompt[-1]], []
    for step in range(STEPS):
        pair, scores = d.run(ids[-1:], n + step, 1, 1)
        ids.append(pair[-1])
        logits.append(scores)
    return ids, pp, cache, torch.stack(logits)


def relative(x, y):
    return float((x - y).abs().max() / y.abs().max())


def check_reference(host, prompt, run, forced):
    ids, x, cache, logits = run
    state = host.new_state()
    expected = host.run(torch.tensor(prompt[:-1]), state)
    rows = [
        (a - b).abs().amax(dim=(0, 2)) / b.abs().max()
        for a, b in zip(cache, [u for pair in zip(state.k, state.v) for u in pair], strict=True)
    ]
    # The kernel leaves the residual in batch_x. Apply the same head to
    # both sets of rows. Generation itself reads the device head below.
    pp = host.logits(x)

    def continuation(state):
        want, scores = [prompt[-1]], []
        for _ in range(STEPS):
            scores.append(host.decode(want[-1], state))
            want.append(int(scores[-1].argmax()))
        return want, torch.stack(scores)

    want, scores = continuation(state)
    other = host.decode_model.new_state()
    host.decode_model.run(torch.tensor(prompt[:-1]), other)
    forced_ids, forced_scores = continuation(other)
    # Compare greedy logits through the first different prediction. Later
    # steps have different inputs and each has its own reference.
    common = next((i for i in range(1, STEPS) if ids[i] != forced[0][i]), STEPS)
    stats = {
        "kv median": max(float(t.median()) for t in rows),
        "kv max": max(float(t.max()) for t in rows),
        "residual": relative(x, expected),
        "pp logits": relative(pp, host.logits(expected)),
        "tg logits": relative(logits, scores),
        "forced host": relative(forced[3], forced_scores),
        "forced kv": max(relative(a, b) for a, b in zip(cache, forced[2], strict=True)),
        "forced pp": relative(pp[-1], forced[1]),
        "forced tg": relative(logits[:common], forced[3][:common]),
    }
    print(f"ids {ids} host {want} forced {forced[0]} {stats}", flush=True)
    assert stats["kv median"] <= HOST_MEDIAN_TOL and stats["kv max"] <= HOST_TOL
    assert max(stats[k] for k in ("residual", "pp logits", "tg logits", "forced host")) <= HOST_MEDIAN_TOL
    assert max(stats[k] for k in ("forced kv", "forced pp", "forced tg")) <= DECODE_TOL
    assert ids == want and forced[0] == forced_ids
    assert ids[1] == forced[0][1]


def check_equal(got, want):
    assert got[0] == want[0]
    for a, b in zip((got[1], *got[2], got[3]), (want[1], *want[2], want[3]), strict=True):
        assert torch.isfinite(a).all()
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("HEXAGON_DSP_ARCH") != "v79",
    reason="requires a v79 device",
)
def test_expert_rows_device(model, monkeypatch):
    """Cover qf32 spills in w2 and in the FP32 SwiGLU fallback across stage splits."""
    from engine.runtime.stages import BufferPlan

    # Keep the bundle in the Session's private directory for its lifetime.
    allocate = BufferPlan.allocate

    def stage(plan, session, path, device_path):
        return allocate(plan, session, path, session._conn.push(path))

    monkeypatch.setattr(BufferPlan, "allocate", stage)
    record = sum(p["nbytes"] for p in bundle.read_header(model)["records"]["pieces"].values())

    def run(processes, slots):
        with closing(
            Decoder(model, model, 256, 256, processes=processes, prefill_rows=128, prefill_workers=4, expert_pool=slots * record or None)
        ) as d:
            names = kernel.buffer_args(d.c, bool(slots))
            output = d.stages[-1].prefill[names.index("expert_out")]
            prompt = [(239 * i + 1) % d.c.vocab for i in range(213)]
            d.prefill(prompt[:128])
            nbytes = 128 * d.c.dim * 4
            rows = output.read(nbytes * d.c.moe.top_k)
            result = torch.frombuffer(bytearray(rows + d.batch_x.read(nbytes)), dtype=torch.float32)
            assert torch.isfinite(result).all()
            # The longer prompt also checks the last batch's residual,
            # both batches' KV and the decode that follows them.
            assert bool(d._layer_slots) == (processes == 1 and slots == 16)
            return result.view(torch.uint8), snapshot(d, prompt)

    resident, continuation = run(1, 0)
    for processes, slots in ((1, 8), (1, 16), (2, 16)):
        rows, seen = run(processes, slots)
        assert torch.equal(resident, rows)
        check_equal(seen, continuation)


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1" or os.environ.get("HEXAGON_DSP_ARCH") != "v73",
    reason="requires the v73 SDK simulator with the gang harness's HMX stand-in",
)
@pytest.mark.parametrize("processes", [1, 2])
def test_simulator(model, pool_session, monkeypatch, tmp_path, processes):
    """Keep pool state between prompts, including past decode requests."""
    h = bundle.read_header(model)
    record = sum(p["nbytes"] for p in h["records"]["pieces"].values())
    monkeypatch.setattr(PoolSession, "forget", False)
    host = BundleModel(model, token_batch=True, arch="v73", rows=128)
    resident = []
    for slots in (0, 8 * processes, (8 * processes + 32) // 2, 32):
        with TemporaryDirectory(dir=tmp_path) as work:
            monkeypatch.setattr(SimSession, "directory", Path(work))
            print(f"processes {processes}, slots {slots}", flush=True)
            with closing(Decoder(model, model, 256, 64, processes=processes, prefill_rows=128, expert_pool=slots * record or None)) as d:
                assert sum(p.slots for p in d.pools) == slots
                for i, prompt in enumerate(PROMPTS):
                    seen = snapshot(d, prompt)
                    if slots:
                        check_equal(seen, resident[i])
                    else:
                        check_reference(host, prompt, seen, snapshot(d, prompt, forced=True))
                        resident.append(seen)
                if slots:
                    stats = d.session.counts()
                    print(stats, flush=True)
                    assert stats["scans"] == len(PROMPTS) * d.c.layers
                    assert stats["requests"] == stats["scans"] * (1 + STEPS)
                    if slots == 32:
                        assert stats["misses"] <= slots and stats["hits"] > 0
