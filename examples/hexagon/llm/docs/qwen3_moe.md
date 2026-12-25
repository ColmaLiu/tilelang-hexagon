# Qwen3-MoE on Hexagon

[LLM examples](../README.md) · [Qwen3](qwen3.md) · [LFM2-MoE](lfm2_moe.md)

Qwen3-MoE is Qwen3's attention with a sparse FFN in every layer. A softmax
router picks 8 of Qwen3-30B-A3B's 128 experts for each token, and their
weights are scaled to sum to one.

## Pack a bundle

The bundle is packed with RTN, one expert at a time. Qwen3-30B-A3B's takes
16.5 GB, 15.4 GB of it experts. A checkpoint that fits on the disk packs in
one run:

    MODEL=/path/to/Qwen3-30B-A3B
    B=qwen3-30b-a3b.bundle
    python quantize.py --model "$MODEL" --rtn --out "$B"

The bf16 checkpoint takes 61 GB. If it does not fit, download its
`config.json` and `model.safetensors.index.json` first, then pack the shards
as they arrive:

    python quantize.py --model "$MODEL" --rtn --partial --out "$B"

Each run packs what the shards in the directory allow, and lists the shards
that can be deleted, those to keep until a neighbour has arrived, and those
still needed. A shard that is only partly there is skipped. The unfinished
bundle is `$B.partial`, with its progress in `$B.progress`: keep both
between runs. An interrupted run continues where the progress was last
saved. The finished bundle is the one that a single run writes, byte for
byte.
