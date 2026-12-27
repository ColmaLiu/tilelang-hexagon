# Running without Python

`export.py` turns a model on one placement into a package: the DSP kernels,
the setup of their buffers, the Decoder's calls as templates, and `llm`, a
program for the device. The package generates the tokens of
`Decoder.stream`, greedy and sampled, without Python, adb or a host. With the
checkpoint's tokenizer and chat format it also takes and prints text as
`generate.py` does.

## Export

On the host, from `examples/hexagon/llm`. No device is needed, and the
bundle's [header](qwen3.md#prepare-the-bundle-and-header) is enough:

    python export.py qwen3-8b-gptq.header --device-bundle /data/local/tmp/qwen3-8b-gptq.bundle \
        --checkpoint Qwen3-8B --target v79 --processes 2 --out qwen3-8b-v79

- `--checkpoint` adds the [text support](#text) for LFM2, LFM2-MoE and Qwen3.
  Only the tokenizer's files and the chat template are read. Without it, and
  for LFM3, the package takes and prints token IDs only.
- `--target v79` builds for a phone, `v73` for the SA8650 board. Each needs
  its [environment](../../../../docs/hexagon_env_setup.md). A board's package also
  needs `TILELANG_HEXAGON_LINUX_RPC_LIB_DIR`, and `--target v73` keeps
  `TILELANG_HEXAGON_ELF_CRC` and `TILELANG_HEXAGON_LEGACY_COMPUTE_RES` if they
  are set, so unset a phone's values.
- The [placement](placements.md) and prefill options are those of
  `generate.py`. They, `--max-pos` and the target are fixed in the package.
- LFM2 Q4 always uses the decode kernel that streams its tokens.
- Compiling the kernels takes 2 to 12 minutes, unless they are in the build cache.
- `--tool` stores [`tl_package`](../../../../docs/hexagon_backend.md#running-a-package-on-the-device)
  in place of `llm`, to run single programs.

A package takes 5 to 15 MB. The weights stay in the bundle.

For LFM2-MoE with a [record pool](lfm2_moe.md#experts-in-a-pool), give the records bundle
and the total slot budget in decimal GB. For example, on the board:

    python export.py lfm2-8b-a1b-records.bundle --device-bundle /data/local/tmp/lfm2-8b-a1b-records.bundle \
        --expert-pool 3 --processes 2 --prefill-rows 128 --max-pos 512 --target v73 --out moe-v73

The package creates one pool per process. The device reads missing experts
from the bundle during generation. Pools start empty and keep their records
between turns. On v73, pooled layers run one at a time and can give up the
DSP resources while waiting for storage.

## Run

Copy the bundle to `--device-bundle` and the package to a directory from
which the device can run programs, such as one under `/data/local/tmp/`:

    adb push qwen3-8b-v79 /data/local/tmp/
    adb shell
    cd /data/local/tmp/qwen3-8b-v79 && chmod 755 llm
    ./llm generate --prompt "What is the capital of France?"
    ./llm generate --chat --system "Answer briefly." --no-think
    ./llm generate --ids 9707,11,1879 --max-new 64
    ./llm generate --ids-file prompt.txt --temperature 0.7 --seed 1 --stop 151645
    ./llm generate --turns turns.txt
    ./llm bench --pp 512,1024 --tg 128

With text, `generate` prints what `generate.py` prints, and ends the reply at the
model's stop tokens:

- `--prompt` answers a message from a fresh conversation, and repeats.
- `--chat` holds one conversation from stdin, a turn a line, until the input
  ends. It reuses the context of the turns before, as `--reuse-prefix` does.
- `--system` and `--no-think` are those of `generate.py`. Models that do not
  think first ignore `--no-think`.
- `--show-ids` also prints the IDs of the prompt and the reply.

With IDs, it prints each token as it is sampled, then the speeds. Without
`--stop` it generates all `--max-new` tokens. Each line of a `--turns` file is a
whole prompt, and reuses the context of the one before.

`--bundle PATH` replaces the path given at the export for both resident
weights and pool reads. The program compares the
bundle's size and header with the exported ones before it loads the weights.

`bench` measures as `bench.py` does, with the same prompts. For LFM2 Q4,
compare it with `bench.py --stream-decode`, which has the same kernel.

Ctrl-C ends the reply after the current step and closes the DSP. A second
one during the same reply exits at once. In a `--chat`, the first ends only the
reply and the conversation goes on: it keeps the question and the part of the
reply that was generated, or neither if there was no token yet. The device's
context is lost, so the next turn processes the whole conversation again. Ctrl-C
between turns ends the program.

Do not run `llm` beside a live Session on the same DSP.

## Text

The export turns `tokenizer.json` into `tokenizer.bin`, 1.4 or 3.5 MB, and records the
chat format and the stop tokens in the manifest. It supports one kind of
tokenizer, byte-level BPE with the splitting patterns of these models, and
refuses any other with a message that names the difference. The chat formats are
written by hand: the export renders a set of conversations with the checkpoint's
template and refuses it if the format differs. Tools are not supported.

The IDs are those of the `tokenizers` library that made the export, whose Unicode
data the package contains. Two things differ from `generate.py`:

- A special token that a message spells, such as `<|im_end|>`, is ordinary text
  here, so a message cannot end its own turn. `generate.py` encodes the rendered
  conversation as a whole and takes it for the token. Added tokens that the
  tokenizer does not mark as special, such as Qwen3's `<think>`, are tokens in both.
- Input that is not valid UTF-8 is accepted. Each invalid sequence counts as
  U+FFFD, as with Python's `errors="replace"`.

## Measurements

Packages of Q4 bundles against the Python Decoder with the same kernels, which a
workstation drives over adb (phone, SM8750) or ssh (SA8650 board). Prompt of
512 tokens, 256 greedy tokens, medians.

| | LFM2-1.2B, phone | LFM2-8B-A1B, phone | Qwen3-8B, phone, two processes | LFM2-8B-A1B, board, both cDSPs |
|---|---:|---:|---:|---:|
| Decode, package / Python (t/s) | 82.4 / 81.6 | 59.5 / 59.4 | 13.4 / 13.4 | 49.7-52.3 / 52.1 |
| First token, package / Python (ms) | 51 / 70 | 192 / 225 | 488 / 505 | 225-232 / 308 |
| Cancel to return, package / Python (ms) | 11.5 / 63 | 16.2 / 72 | 73 / 186 | 19 / 37 |
| Open, bundle in the page cache / not (s) | 0.3 / 0.6 | 1.4 / 2.4 | 2.1 / 3.1 | 6.6 / 9.8 |
| Memory of the process, without the weights (MB) | 11 | 11 | 14 | 10 |

The DSP does the same work on both paths, so decode runs at the same speed. On the
board the speed differs between process starts. The package saves the round trips
to the host. A cancel, measured during replies to a prompt of 32 tokens, takes the
rest of the current step. The weights are in shared memory of the size of the
bundle, which the memory row leaves out. Encoding 4096 tokens with Qwen3's
tokenizer takes 2.2 ms on the phone.

## From C or C++

[`native/llm.h`](../native/llm.h) is the interface behind the program: open,
generate with a callback per token, cancel and close. `llm_text` is the package's
text support. It encodes text and conversations and turns the IDs of a reply back
into text as they arrive, with or without an open model. To build an application
into the package, pass its sources, and those of `native/` without
`main.cc`, as an `Executable` to `engine.runtime.export.export_decoder`.
