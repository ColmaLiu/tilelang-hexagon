"""Qwen3-MoE on the host: its configuration, the reference against
transformers, and the device's softmax routing."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

LLM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LLM))
from engine.model.config import FULL, Config, MoE  # noqa: E402
from engine.model.reference import LazyWeights, Model  # noqa: E402
from engine.model.tiny import random_weights  # noqa: E402
from engine.weights import moe  # noqa: E402
from qwen3_moe_test_utils import QWEN3_30B_A3B, hf_config, hf_weights  # noqa: E402


def small(**changes):
    """A model for the host only, below the shapes of the device kernels."""
    config = {"vocab": 397, "dim": 128, "ff": 256, "heads": 4, "kv_heads": 2, "head_dim": 64, "layer_types": (FULL,) * 3, "eps": 1e-6}
    experts = MoE(experts=12, top_k=8, ff=64, dense_layers=0, expert_bias=False, scoring="softmax")
    c = Config(**{**config, "bos": None, "tied": False, "moe": experts, **changes})
    return c, random_weights(c)


def test_qwen3_moe_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(QWEN3_30B_A3B))
    c = Config.from_hf(tmp_path)
    assert c.model_type == "qwen3_moe" and c.is_moe and c.is_qwen3
    assert c.moe == MoE(experts=128, top_k=8, ff=768, dense_layers=0, expert_bias=False, scoring="softmax")
    assert (c.vocab, c.dim, c.heads, c.kv_heads, c.head_dim, c.layers) == (151936, 2048, 32, 4, 128, 48)
    assert (c.rope, c.eps, c.bos, c.eos, c.tied) == ({FULL: (1e6, 1.0)}, 1e-6, None, 151645, False)
    assert c.moe_layers == c.attention_layers == tuple(range(48))
    assert Config.from_dict(json.loads(json.dumps(c.to_dict()))) == c
    c.require_device_model(fp16=False)
    with pytest.raises(ValueError, match="Qwen3-MoE device kernels require a Q4 bundle"):
        c.require_device_model(fp16=True)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"mlp_only_layers": [0]}, "Dense layers"),
        ({"decoder_sparse_step": 2}, "Dense layers"),
        ({"shared_expert_intermediate_size": 768}, "Shared experts"),
        ({"norm_topk_prob": False}, "norm_topk_prob"),
        ({"norm_topk_prob": None}, "norm_topk_prob"),
        ({"attention_bias": True}, "biases"),
        ({"hidden_act": "gelu"}, "SwiGLU"),
        ({"use_sliding_window": True, "sliding_window": 4096}, "full attention"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 2.0}}, "RoPE"),
        ({"num_experts_per_tok": 129}, "top_k <= experts"),
    ],
)
def test_qwen3_moe_config_rejects_unsupported_variants(tmp_path, changes, message):
    (tmp_path / "config.json").write_text(json.dumps({**QWEN3_30B_A3B, **changes}))
    with pytest.raises(ValueError, match=message):
        Config.from_hf(tmp_path)


def test_qwen3_moe_config_requires_the_normalization_key(tmp_path):
    """transformers does not normalize when the key is absent."""
    config = {key: value for key, value in QWEN3_30B_A3B.items() if key != "norm_topk_prob"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="norm_topk_prob"):
        Config.from_hf(tmp_path)


@pytest.mark.parametrize("fields", [{"expert_bias": True}, {"norm_topk": False}, {"scaling": 2.0}, {"scoring": "tanh"}])
def test_softmax_routing_rejects_other_weights(fields):
    with pytest.raises(ValueError, match="softmax routing|unsupported expert scoring"):
        MoE(**{"experts": 8, "top_k": 2, "ff": 64, "dense_layers": 0, "expert_bias": False, "scoring": "softmax", **fields})


def test_reference_matches_transformers_qwen3_moe(tmp_path):
    transformers = pytest.importorskip("transformers")
    from safetensors.torch import save_file

    c, w = small()
    (tmp_path / "config.json").write_text(json.dumps(hf_config(c)))
    save_file(hf_weights(w), tmp_path / "model.safetensors", {"format": "pt"})
    hf, info = transformers.AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32, output_loading_info=True)
    assert not any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    assert type(hf).__name__ == "Qwen3MoeForCausalLM"
    assert Config.from_hf(tmp_path).moe == c.moe
    model = Model(c, LazyWeights(tmp_path))
    torch.manual_seed(1)
    ids = torch.randint(c.vocab, (40,))
    with torch.no_grad():
        want = hf.eval()(ids[None]).logits[0]
    got = model.logits(model.run(ids, model.new_state()))
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5 * want.abs().max().item())
    # One token at a time.
    logits, state = model.prefill(ids[:30])
    steps = torch.stack([logits] + [model.decode(int(t), state) for t in ids[30:39]])
    torch.testing.assert_close(steps, want[29:39], rtol=0, atol=1e-5 * want.abs().max().item())


def test_softmax_routing_normalizes_and_breaks_ties_low():
    c, w = small()
    p = "model.layers.1.feed_forward."
    # Experts 3, 5 and 9 tie above the others for tokens with a positive
    # first input, and 8 of the 12 are selected.
    w[p + "gate.weight"][[3, 5, 9]] = 0
    w[p + "gate.weight"][[3, 5, 9], 0] = 50.0
    torch.manual_seed(2)
    x = torch.randn(32, c.dim)
    x[:, 0] = x[:, 0].abs() + 0.5
    experts, weights = Model(c, w)._route(1, x)
    assert torch.equal(experts[:, :3], torch.tensor([[3, 5, 9]] * len(x)))
    assert torch.equal(weights[:, 0], weights[:, 2])
    torch.testing.assert_close(weights.sum(-1), torch.ones(len(x)))
    scores = (x @ w[p + "gate.weight"].t()).softmax(-1).gather(-1, experts)
    torch.testing.assert_close(weights, scores / scores.sum(-1, keepdim=True))

    # The device's arithmetic picks the same experts and close weights.
    logits = moe.router_logits(x.numpy(), w[p + "gate.weight"].numpy())
    sel, wts = moe.route_softmax(moe.softmax_scores(logits), logits, c.moe.top_k)
    assert np.array_equal(sel, experts.numpy())
    assert np.abs(wts - weights.numpy()).max() < 1e-5


def test_softmax_routing_far_below_the_best():
    """Scores relative to the best do not overflow, and the tail may vanish."""
    logits = np.array([[500.0, -500.0, 499.0, 0.0]], np.float32)
    sel, wts = moe.route_softmax(moe.softmax_scores(logits), logits, 3)
    assert sel.tolist() == [[0, 2, 3]] and np.isfinite(wts).all() and abs(wts.sum() - 1) < 1e-6 and wts[0, 2] == 0
