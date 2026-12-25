# Qwen3-MoE on Hexagon

[LLM examples](../README.md) · [Qwen3](qwen3.md) · [LFM2-MoE](lfm2_moe.md)

Qwen3-MoE is Qwen3's attention with a sparse FFN in every layer. A softmax
router picks 8 of Qwen3-30B-A3B's 128 experts for each token, and their
weights are scaled to sum to one.

**Qwen3-30B-A3B itself does not run yet.** The stages keep every expert
resident, 15.4 GB in all, and a phone's four DSP processes hold at most 40
of its 48 layers. The planner rejects it before it opens a session. The host
reference, the bundle and the decode kernel are ready for it, and smaller
models of the family run. On an SM8750 phone, a small random model's greedy
tokens equal the host reference's on one, two and three processes. No real
checkpoint has been packed yet, and speed has not been measured.

## Pack a bundle

The bundle is packed with RTN, one expert at a time. Qwen3-30B-A3B's takes
16.6 GB, 15.4 GB of it experts. Each expert is one record of the file: its
w1 and w3, their scales, its w2 and its scales, one after another. A
checkpoint that fits on the disk packs in one run:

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

## Run a smaller model

A bundle whose experts fit runs through `Decoder`, `generate.py` and
`bench.py` like [Qwen3](qwen3.md), with its layers split over processes:

    python generate.py model.bundle /data/local/tmp/model.bundle MODEL_DIR --processes 2 --prompt "What is 17 times 23?"

A process holds up to 10 layers of the 30B's shapes, since the experts' w1
and w3 of a stage share a buffer below 2 GiB. There is no prefill kernel, so
a prompt takes one decode step per token. `--streamed`, `--streamed-kv`,
`--tensor-parallel`, `--overlap` and `--w8a8` are rejected.

## Decode kernel

[`engine/kernels/qwen3/decode_q4.py`](../engine/kernels/qwen3/decode_q4.py)
runs a stage's layers in one loop, for Qwen3 and Qwen3-MoE. The experts come
from [`engine/kernels/common/moe.py`](../engine/kernels/common/moe.py),
which LFM2-MoE's decode shares.

- **Routing.** Every worker routes the token by itself. It takes the top 8
  of the 128 logits, the lower expert first on a tie, and weighs them with
  exp(logit - best) over their sum. That equals the softmax normalized over
  the selected experts.
- **Experts.** Worker w of 4 runs the experts of selection slots w and
  w + 4, one after the other. Both are in one weight stream, so the last
  blocks of the first submit the first blocks of the second.
- **VTCM.** A layer's fp32 router, 1 MB, loads into VTCM that the workers
  share while attention streams. With the head, a worker's arena takes
  1.74 MB: 8.02 MB in all, of 8 MiB (8.39 MB).
- **Reads.** A token of the 30B reads 1.81 GB of weights: 963 MB of
  experts, 481 MB for attention, 312 MB for the head and 50 MB of routers.
  The KV cache adds up to 403 MB at 4096 positions.

`Experts.index` alone turns a layer and a selection slot into an entry of
the expert stacks.
