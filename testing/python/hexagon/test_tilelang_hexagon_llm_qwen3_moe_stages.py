"""Qwen3-MoE's resident stages: the placement planner, the Decoder's bindings
on a host session, and a Decoder in hexagon-sim."""

import json
import os

import numpy as np
import pytest
import torch

import tilelang.hexagon.runtime.session as runtime
from test_tilelang_hexagon_llm_qwen3_stages import host_session as host_session

from engine.kernels.qwen3 import decode_q4 as qwen
from engine.model.config import Config
from engine.model.tiny import tiny_qwen3_moe
from engine.runtime import stages
from engine.runtime.decoder import Decoder
from engine.weights import bundle
from engine.weights.evaluate import BundleModel
from engine.weights.q4 import build_tensors
from qwen3_moe_test_utils import QWEN3_30B_A3B

V73, V79 = ({"kind": "hexagon", "mcpu": "hexagon" + arch} for arch in ("v73", "v79"))
# As in test_tilelang_hexagon_llm_qwen3_moe_decode.py.
PROMPT, STEPS, SEED = [1, 523, 77, 3001], 7, 3


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    c, w = tiny_qwen3_moe(SEED)
    path = str(tmp_path_factory.mktemp("qwen3_moe_stages") / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w))
    return path


def real(tmp_path, layers) -> tuple:
    """Qwen3-30B-A3B cut to `layers` layers: its config and bundle header."""
    (tmp_path / "config.json").write_text(json.dumps({**QWEN3_30B_A3B, "num_hidden_layers": layers}))
    c = Config.from_hf(tmp_path)
    header, reserved, _ = bundle.declare(c.to_dict(), *build_tensors(c, {}))
    return c, {**header, "data_offset": bundle.data_offset(reserved)}


def test_plan_keeps_every_expert_resident(tmp_path):
    c, header = real(tmp_path, 20)
    parts, plan = stages.plan_qwen3(c, header, 4096, "auto", 4096, target=V79)
    assert [len(st.layers) for st in parts] == [10, 10]  # the fewest processes
    assert max(plan.check()) <= stages.PROCESS_BUDGET and plan.streamed_budget == 0
    for st in parts:
        i, n = st.index, len(st.layers)
        experts, weights = plan.buffers[i, "experts"], plan.buffers[i, "weights"]
        assert experts.processes == weights.processes == [i] and max(experts.nbytes, weights.nbytes) < 1 << 31
        assert plan.views[i, "moe.w13"][2] == n * 128 * 1536 * 1024 and plan.views[i, "moe.w13"][0] == (i, "experts")
        assert plan.views[i, "moe.router"][2] == n * 128 * 2048 * 4 and plan.views[i, "moe.router"][0] == (i, "weights")
        assert plan.views[i, "mix"][2] == 4096 * 4 and plan.views[i, "part"][2] == 8 * 2048 * 4 and (i, "ff") not in plan.views


def test_plan_says_that_the_30b_does_not_fit(tmp_path):
    """On a phone: one cDSP, so four processes."""
    c, header = real(tmp_path, 48)
    message = r"no Qwen3-MoE placement fits.*Every expert stays resident: 15\.4 GB in 48 layers, at most 10 layers a process, on up to 4 processes"
    for processes in ("auto", 4):
        with pytest.raises(ValueError, match=message):
            stages.plan_qwen3(c, header, 4096, processes, 4096, target=V79)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"streamed": True}, "keeps its weights, experts and KV resident"),
        ({"streamed_kv": True}, "keeps its weights, experts and KV resident"),
        ({"tensor_parallel": True}, "splits its layers over processes only"),
        ({"overlap": True}, "splits its layers over processes only"),
        ({"w8a8": True}, "no prefill kernel yet"),
        ({"prefill_rows": 512}, "no prefill kernel yet"),
        ({"profile_prefill": True}, "--profile-prefill requires"),
        ({"prefill_workers": 4}, "--workers requires"),
        ({"max_pos": 128}, "256-aligned"),
        ({"processes": 4}, "Qwen3-MoE --processes must be auto or 1 to 3"),
    ],
)
def test_unsupported_requests(model, monkeypatch, options, message):
    monkeypatch.setattr(runtime, "lower_kernels", lambda *_: pytest.fail("lowered a kernel"))
    with pytest.raises(ValueError, match=message):
        Decoder(model, **{"max_pos": 512, "max_tokens": 64, **options})


@pytest.mark.parametrize("options", [{}, {"processes": 2}, {"processes": 3}, {"domains": [3, 4]}])
def test_bindings(model, host_session, options):
    """Every argument has its registered size times the stage's layers, and
    each stack holds the stage's slice of the bundle."""
    h = bundle.read_header(model)
    d = Decoder(model, max_pos=512, max_tokens=300, **options)
    try:
        assert d.qwen3 and not d.moe and d.prefill_rows is None and not d.w8a8
        assert len(d.stages) == options.get("processes", len(options.get("domains", [0])))
        args = qwen.kernel_args(d.c)
        for st in d.stages:
            *buffers, count = st.decode
            assert count == len(st.layers)
            named = dict(zip(args.buffers, buffers, strict=True))
            for param, (name, buf) in zip(d.session.kernels[st.kernel].plans, named.items()):
                assert buf.nbytes == param.nbytes * (count if name in args.layer else 1), name
            with open(model, "rb") as f:
                for name in args.stacks:
                    t = h["tensors"][name]
                    entry = t["nbytes"] // d.c.layers
                    f.seek(h["data_offset"] + t["offset"] + st.layers.start * entry)
                    assert named[name].read() == f.read(count * entry), name
        # The host session's stand-in for a step: a prompt runs through the decode.
        d.prefill([5, 8, 1])
        assert d.session.calls == [(0, 3)] and d.conv_states().numel() == 0
        assert len(d.generate([5, 8, 1], 4)) == 4
    finally:
        d.close()


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
@pytest.mark.parametrize("processes", [1, 2])
def test_decoder_in_the_simulator(model, monkeypatch, tmp_path, processes):
    """A forced prompt and greedy steps, then scoring, through the Decoder:
    the reference's tokens, logits, log-probabilities and KV cache."""
    from test_tilelang_hexagon_llm_lfm2_moe_stages_sim import SimSession
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    arch = os.environ.get("HEXAGON_DSP_ARCH", "v79")
    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: arch)
    monkeypatch.setattr(runtime, "Session", SimSession)
    monkeypatch.setattr(SimSession, "workdir", tmp_path)
    d = Decoder(model, max_pos=256, max_tokens=64, processes=processes)
    try:
        assert len(d.stages) == processes
        ids, logits = d.run(PROMPT, 0, STEPS, len(PROMPT))
        cache = d.kv_positions(STEPS)
        scores = d.score(ids)
    finally:
        d.close()
    ref = BundleModel(model).decode_model
    state, want = ref.new_state(), []
    with torch.no_grad():
        for token in ids[:STEPS]:
            want.append(ref.decode(token, state))
    assert ids[: len(PROMPT)] == PROMPT
    assert ids[len(PROMPT) :] == [int(w.argmax()) for w in want[len(PROMPT) - 1 :]]
    error = float((logits - want[-1]).abs().max() / want[-1].abs().max())
    logp = [torch.log_softmax(w.double(), -1)[t].item() for w, t in zip(want, ids[1:])]
    kv = 0.0
    for layer, (k, v, _) in enumerate(cache):
        for got, expected in ((k, state.k[layer]), (v, state.v[layer])):
            expected = expected.reshape(got.shape).float()
            kv = max(kv, float((got.float() - expected).abs().max() / expected.abs().max()))
    print(f"\n{arch}, {processes} process(es): logits {error:.2e}, KV {kv:.2e}")
    assert error <= 1e-3 and kv <= 2e-3 and len(cache) == ref.c.layers
    np.testing.assert_allclose(scores, logp, rtol=1e-3)
