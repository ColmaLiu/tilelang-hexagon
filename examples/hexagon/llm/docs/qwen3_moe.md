# Qwen3-MoE on Hexagon

[LLM examples](../README.md) · [Qwen3](qwen3.md) · [LFM2-MoE](lfm2_moe.md)

Qwen3-MoE is Qwen3's attention with a sparse FFN in every layer. A softmax
router picks 8 of Qwen3-30B-A3B's 128 experts for each token, and their
weights are scaled to sum to one.

Qwen3-30B-A3B has 15.4 GB of experts, and a phone's four DSP processes hold
at most 40 of its 48 layers with all of them. With
[`--expert-pool`](#experts-in-a-pool), memory holds only some experts and the
kernels read the others from the bundle while they run. The whole model is
then planned and compiled for a phone, but it has not run on one yet. On an
SM8750 phone, a small random model's greedy tokens equal the host reference's
on one, two and three processes.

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

## Experts in a pool

    python generate.py qwen3-30b-a3b.header /data/local/tmp/qwen3-30b-a3b.bundle MODEL_DIR --expert-pool 8 --prompt "What is 17 times 23?"

`--expert-pool GB` is the memory for experts, over all processes. Each
process gets a share by its number of layers and keeps the experts that were
used last. All other weights and the KV cache stay resident. The tokens are
those of a run with every expert in memory. The planner takes the fewest
processes that fit. For Qwen3-30B-A3B on a phone at 4096 positions:

| pool | processes | layers | experts in memory, of 6144 | mapped by a process | all buffers |
|---|---|---|---|---|---|
| 4 GB | 2 | 24, 24 | 1594 | 2.8 GB | 5.6 GB |
| 6 GB | 2 | 24, 24 | 2392 | 3.8 GB | 7.6 GB |
| 8 GB | 3 | 16, 17, 15 | 3190 | 3.1 to 3.3 GB | 9.6 GB |
| 10 GB | 4 | 11, 13, 13, 11 | 3988 | 2.8 to 3.0 GB | 11.6 GB |
| 12 GB | 4 | 11, 13, 13, 11 | 4786 | 3.3 to 3.5 GB | 13.6 GB |

The w1 and w3 codes of a process's slots share one buffer below 2 GiB, so a
process holds at most 1365 experts. The kernels do not depend on the pool's
size, so trying another one builds nothing new unless the number of
processes changes.

A token needs 384 experts, 963 MB. Each that is not in memory is a read of
2.5 MB. `bench.py` prints the hits, reads and waits per token. A pool needs
room for the 8 experts of a token in each process. It works with decode
only: `--streamed`, `--tensor-parallel`, `--overlap`, `--w8a8` and exported
packages are rejected. When a read fails, the call raises `PoolError`, and
the `Decoder` can go on after `reset()`.

[LFM2-MoE](lfm2_moe.md#experts-in-a-pool) has the same option.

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
the expert stacks. With a pool of experts, that is the slot which holds the
expert:

- **Request.** After routing, worker 0 asks for the 8 experts and all workers
  meet at a barrier.
- **Wait.** A worker waits for an expert just before it submits its first
  block. The first expert runs while the second may still be read. The dense
  weights that the DMA prefetches arrive during a wait.
- **Reuse.** The barrier after the experts comes before the next layer's
  request. Every worker has drained its stream by then, so no transfer still
  reads a slot that a request may refill.
