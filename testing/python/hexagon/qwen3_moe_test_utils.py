"""A Qwen3-MoE checkpoint for tests: the 30B's config.json and the names of its tensors."""

# The parts of Qwen/Qwen3-30B-A3B's config.json that describe the model.
QWEN3_30B_A3B = {
    "attention_bias": False,
    "bos_token_id": 151643,
    "decoder_sparse_step": 1,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "max_window_layers": 48,
    "mlp_only_layers": [],
    "model_type": "qwen3_moe",
    "moe_intermediate_size": 768,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 48,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000.0,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "use_sliding_window": False,
    "vocab_size": 151936,
}


def hf_config(c):
    return {
        **QWEN3_30B_A3B,
        "vocab_size": c.vocab,
        "hidden_size": c.dim,
        "intermediate_size": c.ff,
        "num_attention_heads": c.heads,
        "num_key_value_heads": c.kv_heads,
        "head_dim": c.head_dim,
        "num_hidden_layers": c.layers,
        "max_window_layers": c.layers,
        "rms_norm_eps": c.eps,
        "tie_word_embeddings": c.tied,
        "num_experts": c.moe.experts,
        "num_experts_per_tok": c.moe.top_k,
        "moe_intermediate_size": c.moe.ff,
        "eos_token_id": c.eos,
    }


def hf_weights(w):
    """The reference's weights by the checkpoint's names."""
    out = {}
    for name, t in w.items():
        for ours, theirs in (
            (".w1.", ".gate_proj."),
            (".w3.", ".up_proj."),
            (".w2.", ".down_proj."),
            (".feed_forward.", ".mlp."),
            ("operator_norm", "input_layernorm"),
            ("ffn_norm", "post_attention_layernorm"),
            ("q_layernorm", "q_norm"),
            ("k_layernorm", "k_norm"),
            ("out_proj", "o_proj"),
            ("embedding_norm", "norm"),
        ):
            name = name.replace(ours, theirs)
        out[name] = t.contiguous()
    return out
