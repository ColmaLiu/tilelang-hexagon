"""The Q4 bundle of a Qwen3-MoE, and packing a checkpoint shard by shard."""

import json
import sys
from pathlib import Path

import pytest
import torch

LLM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LLM))
from engine.model.config import Config  # noqa: E402
from engine.model.reference import LazyWeights, Model  # noqa: E402
from engine.model.tiny import tiny_qwen3_moe  # noqa: E402
from engine.weights import bundle, shards  # noqa: E402
from engine.weights.evaluate import BundleModel, StreamedBundleModel  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from qwen3_moe_test_utils import QWEN3_30B_A3B, hf_config, hf_weights  # noqa: E402


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    c, w = tiny_qwen3_moe()
    path = tmp_path_factory.mktemp("qwen3_moe") / "tiny.bundle"
    header = bundle.write(path, c.to_dict(), *build_tensors(c, w))
    return c, w, path, header


def test_qwen3_moe_bundle(tiny_bundle):
    c, w, path, header = tiny_bundle
    m, entries = c.moe, c.layers * c.moe.experts
    shapes = {name: tuple(t["shape"]) for name, t in header["tensors"].items()}
    assert shapes["moe.w13"] == (entries, 1, 2 * m.ff, c.dim) and shapes["moe.w2"] == (entries, 1, c.dim, m.ff)
    assert shapes["out_proj"] == (c.layers, 2, c.dim, 2048)
    assert shapes["moe.router"] == (c.layers, m.experts, c.dim)
    assert not any(name.startswith(("ffn.w", "conv")) or name == "moe.bias" for name in shapes)
    assert Config.from_dict(header["config"]) == c
    eager, streamed = BundleModel(path), StreamedBundleModel(path)
    ids = torch.tensor([11, 23, 19])
    assert streamed.generate(ids, 3) == eager.generate(ids, 3)
    # Four bits keep the direction of the fp32 model's logits.
    got, _ = eager.prefill(ids)
    want, _ = Model(c, w).prefill(ids)
    assert torch.nn.functional.cosine_similarity(got, want, dim=0) > 0.9


def test_qwen3_30b_bundle_shapes(tmp_path):
    """Declared without reading the checkpoint."""
    (tmp_path / "config.json").write_text(json.dumps(QWEN3_30B_A3B))
    c = Config.from_hf(tmp_path)
    with pytest.raises(ValueError, match="Qwen3-MoE bundles use round to nearest"):
        build_tensors(c, {}, {})
    header, _, size = bundle.declare(c.to_dict(), *build_tensors(c, {}))
    t = header["tensors"]
    assert t["attn.qkv"]["shape"] == [48, 1, 5120, 2048] and t["out_proj"]["shape"] == [48, 2, 2048, 2048]
    assert t["moe.w13"]["shape"] == [6144, 1, 1536, 2048] and t["moe.w2"]["shape"] == [6144, 1, 2048, 768]
    expert = sum(t[name]["nbytes"] for name in ("moe.w13", "moe.w13.scale", "moe.w2", "moe.w2.scale")) // 6144
    assert expert == 2_506_752
    assert 16e9 < size < 17e9


def sharded(c, w, model, split):
    """Write config and index, and return {shard: its tensors} for
    split(name) -> shard number."""
    model.mkdir()
    (model / "config.json").write_text(json.dumps(hf_config(c)))
    files = {}
    for name, t in hf_weights(w).items():
        files.setdefault(f"model-{split(name):05}.safetensors", {})[name] = t.bfloat16()
    weight_map = {name: shard for shard, tensors in files.items() for name in tensors}
    (model / shards.INDEX).write_text(json.dumps({"weight_map": weight_map}))
    return files


def test_pack_shard_by_shard(tmp_path):
    """One shard in the directory at a time, except where an entry spans two:
    the bundle of the whole checkpoint, byte for byte."""
    from safetensors.torch import save_file

    c, w = tiny_qwen3_moe(layers=2)

    def split(name):
        # Layer 0 | layer 1 to expert 3's gate_proj | the rest | the head.
        # Expert 3's w1 and w3 are stacked, so the middle two overlap.
        if name.startswith("model.layers.0."):
            return 1
        if name.startswith("model.layers.1.self_attn.") or any(f"layers.1.mlp.experts.{e}." in name for e in range(3)):
            return 2
        if name == "model.layers.1.mlp.experts.3.gate_proj.weight":
            return 2
        return 4 if name.startswith("lm_head") else 3

    model, whole, out = tmp_path / "shards", tmp_path / "whole", tmp_path / "out.bundle"
    files = sharded(c, w, model, split)
    whole.mkdir()
    save_file({name: t for tensors in files.values() for name, t in tensors.items()}, whole / "model.safetensors")
    want = tmp_path / "want.bundle"
    bundle.write(want, c.to_dict(), *build_tensors(c, LazyWeights(whole)))

    first, second, third, fourth = sorted(files)
    lines = []

    def pack():
        lines.clear()
        return shards.pack_shards(model, out, lines.append)

    assert not pack()
    assert [line for line in lines if line.startswith("still needed")] == [f"still needed: {name}" for name in sorted(files)]
    save_file(files[second], model / second)
    assert not pack()
    assert f"keep: {second}, until {third} is here too" in lines
    save_file(files[first], model / first)
    assert not pack()
    assert f"can be deleted: {first}" in lines and f"can be deleted: {second}" not in lines
    (model / first).unlink()
    # A shard that is still being copied is left alone.
    save_file(files[third], model / third)
    data = (model / third).read_bytes()
    (model / third).write_bytes(data[: len(data) // 2])
    assert not pack() and f"skipped, incomplete: {third}" in lines
    (model / third).write_bytes(data)
    assert not pack()
    assert {f"can be deleted: {second}", f"can be deleted: {third}", f"still needed: {fourth}"} <= set(lines)
    assert not out.exists()
    (model / second).unlink()
    (model / third).unlink()
    save_file(files[fourth], model / fourth)
    assert pack() and f"can be deleted: {fourth}" in lines
    assert out.read_bytes() == want.read_bytes()
    assert sorted(path.name for path in tmp_path.glob("out.bundle*")) == ["out.bundle"]


def test_pack_resumes_after_an_interruption(tmp_path, monkeypatch):
    """Only the entries since the last saved progress are repeated."""
    from safetensors.torch import save_file

    c, w = tiny_qwen3_moe(layers=1)
    model, out = tmp_path / "model", tmp_path / "out.bundle"
    ((name, tensors),) = sharded(c, w, model, lambda _: 1).items()
    save_file(tensors, model / name)
    want = tmp_path / "want.bundle"
    bundle.write(want, c.to_dict(), *build_tensors(c, LazyWeights(model)))

    packed, pack_entry = [], shards.pack_entry

    def interrupted(p, layout, parts):
        if len(packed) == 7:
            raise KeyboardInterrupt
        packed.append(p.name)
        return pack_entry(p, layout, parts)

    monkeypatch.setattr(shards, "SYNC_BYTES", 1 << 20)
    monkeypatch.setattr(shards, "pack_entry", interrupted)
    with pytest.raises(KeyboardInterrupt):
        shards.pack_shards(model, out)
    saved = json.loads(Path(f"{out}.progress").read_text())["done"]
    count = sum(map(len, saved.values()))
    assert 0 < count <= 7 and not out.exists()
    repeated = []
    monkeypatch.setattr(shards, "pack_entry", lambda *args: repeated.append(args[0].name) or pack_entry(*args))
    assert shards.pack_shards(model, out)
    assert len(repeated) == 2 + 2 * c.moe.experts - count  # qkv, out_proj and the experts
    assert out.read_bytes() == want.read_bytes()


def test_pack_keeps_an_irregular_scale_across_runs(tmp_path):
    """A scale below fp16's normal range, packed in the first run, still
    clears normal_scales in the header that the last run writes."""
    from safetensors.torch import save_file

    c, w = tiny_qwen3_moe(layers=2)
    w["model.layers.0.feed_forward.experts.2.w2.weight"][0, :64] = 1e-5
    model, out = tmp_path / "model", tmp_path / "out.bundle"
    files = sharded(c, w, model, lambda name: 1 if ".layers.0." in name else 2)
    for name, tensors in sorted(files.items()):
        save_file(tensors, model / name)
        done = shards.pack_shards(model, out)
        (model / name).unlink()
    assert done
    header = bundle.read_header(out)
    # The padding rows of the head always have zero scales.
    assert [name for name, q in header["quant"].items() if not q["normal_scales"]] == ["moe.w2", "head"]


def test_pack_rejects_a_mismatched_checkpoint(tmp_path):
    from safetensors.torch import save_file

    c, w = tiny_qwen3_moe(layers=1)
    model, out = tmp_path / "model", tmp_path / "out.bundle"
    files = sharded(c, w, model, lambda name: 1 + name.startswith("lm_head"))
    name = sorted(files)[1]
    save_file(files[name], model / name)
    assert not shards.pack_shards(model, out)
    config = hf_config(c)
    (model / "config.json").write_text(json.dumps({**config, "rms_norm_eps": 1e-5}))
    with pytest.raises(ValueError, match="another checkpoint"):
        shards.pack_shards(model, out)
    (model / "config.json").write_text(json.dumps({**config, "num_hidden_layers": 2}))
    with pytest.raises(ValueError, match="does not match the config"):
        shards.pack_shards(model, out)
    (model / shards.INDEX).unlink()
    with pytest.raises(ValueError, match="shard by shard needs"):
        shards.pack_shards(model, out)
