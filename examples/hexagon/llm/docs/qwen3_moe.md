# Qwen3-MoE on Hexagon

[LLM examples](../README.md) · [Qwen3](qwen3.md) · [LFM2-MoE](lfm2_moe.md)

Qwen3-MoE is Qwen3's attention with a sparse FFN in every layer. A softmax
router picks 8 of Qwen3-30B-A3B's 128 experts for each token, and their
weights are scaled to sum to one.

Qwen3-30B-A3B has 15.4 GB of experts, and a phone's four DSP processes hold
at most 40 of its 48 layers with all of them. With
[`--expert-pool`](#experts-in-a-pool), memory holds only some experts and the
kernels read the others from the bundle while they run. The stages of
the 30B compile for the SM8750 phone and SA8650P board. The device checks
below use a small random model.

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
and w3 of a stage share a buffer below 2 GiB. The default prefill runs
512 rows per batch. Use `--prefill-rows 128`, `256`, `512` or `1024` to
set it, or `--prefill-rows none` for forced decode, one token per step.

## Prefill kernel

[`prefill_moe_w8a8.py`](../engine/kernels/qwen3/prefill_moe_w8a8.py)
uses the same Q4 weights and KV cache as decode. It converts weight panels
to int8 for HMX. The 30B has eight queries per KV head. Each attention
job handles four queries (two with 1024 rows), with Qwen3's per-head
normalization and RoPE. Two 2048-column slices of the output projection
reduce the 4096 attention channels to the 2048 residual channels.

The [shared expert loop](../engine/kernels/common/moe_prefill.py) groups
rows by expert after softmax routing. It runs each selected expert once
per batch and folds the routing weight into the input scale of w2. The
residual adds the eight outputs in selection order. With a pool the first
worker requests the active experts in that same traversal order and
releases each slot after every worker has finished reading it.

`generate.py` leaves the last prompt token for decode. Prefill rounds
activations differently from forced decode, so routes and tokens can
differ. Use `quantize.py --eval BUNDLE --model MODEL_DIR --w8a8` for the
host prefill arithmetic and omit `--w8a8` for the decode arithmetic.

### Accuracy

The [tiny model test](../../../../testing/python/hexagon/test_tilelang_hexagon_llm_qwen3_moe_prefill.py)
uses two layers, 16 experts, four workers and 128-row batches. It applies
the host head to the prefill residuals and reads the device logits for the
three tokens that follow. These are the largest absolute differences
divided by the reference peak, over two prompts and one or two processes.

| device | prefill logits vs W8A8 host | following logits vs host | last prefill logits vs forced decode |
|---|---:|---:|---:|
| SM8750 | 0.000006 | 0.00041 | 0.049 |
| SA8650P | 0.013 | 0.0041 | 0.048 |

Both paths matched their own host reference on all six greedy tokens.
They agreed with each other on five. On both devices, the residuals,
KV, logits and tokens with the minimum, middle and full pools matched
the resident runs bit for bit.

## Experts in a pool

    python generate.py qwen3-30b-a3b.header /data/local/tmp/qwen3-30b-a3b.bundle MODEL_DIR --expert-pool 8 --prompt "What is 17 times 23?"

`--expert-pool GB` is the memory for experts, over all processes. Each
process gets a share by its number of layers and keeps the experts that were
used last. All other weights and the KV cache stay resident. Prefill and
decode share the pool. With the same batch size their results match a
resident run bit for bit.

The planner takes the fewest processes that fit. These Qwen3-30B-A3B
plans for a phone at 4096 positions include a shared 4 MiB residual and
45 MiB of scratch per process for 512-row batches.

| pool | processes | layers | experts in memory, of 6144 | mapped by a process | all buffers |
|---|---|---|---|---|---|
| 4 GB | 2 | 24, 24 | 1594 | 2.83 GB | 5.66 GB |
| 6 GB | 2 | 24, 24 | 2392 | 3.83 GB | 7.66 GB |
| 8 GB | 3 | 16, 17, 15 | 3190 | 3.16 to 3.34 GB | 9.70 GB |
| 10 GB | 4 | 11, 13, 13, 11 | 3988 | 2.87 to 3.01 GB | 11.75 GB |
| 12 GB | 4 | 11, 13, 13, 11 | 4786 | 3.33 to 3.56 GB | 13.75 GB |

The w1 and w3 codes of a process's slots share one buffer below 2 GiB, so a
process holds at most 1365 experts. The kernels do not depend on the pool's
size, so trying another one builds nothing new unless the number of
processes changes.

A token needs 384 experts, 963 MB. Each that is not in memory is a read of
2.5 MB. `bench.py` prints the hits, reads and waits per token. A pool needs
room for the 8 experts of a token in each process. A long prompt can use all
128 experts of a layer. At 512 rows that can mean reading all 15.4 GB of
experts in one cold batch.

On v73 with a pool, prefill and decode dispatch one layer at a time.
Layers on one process share its slots and prefill workspace. At a grid
barrier the workers can release the DSP while the agent reads records.
Check the longest resource hold before running a large model on a board
with a watchdog.

`--streamed`, `--streamed-kv`, `--tensor-parallel`, `--overlap` and phase
profiling are unsupported with a pool. When a read fails, the Python call
raises `PoolError`, and the `Decoder` can go on after `reset()`.

[LFM2-MoE](lfm2_moe.md#experts-in-a-pool) has the same option.

    python bench.py qwen3-30b-a3b.header /data/local/tmp/qwen3-30b-a3b.bundle --expert-pool 8 --pp 512 --tg 64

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
