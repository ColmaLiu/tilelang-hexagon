# Running without Python

`export.py` turns a model on one placement into a package: the DSP kernels,
the setup of their buffers, the Decoder's calls as templates, and `llm`, a
program for the device. The package generates the tokens of
`Decoder.stream`, greedy and sampled, without Python, adb or a host.
It takes and prints token IDs. Text input, with the tokenizer and the chat
template, is not supported yet.

## Export

On the host, from `examples/hexagon/llm`. No device is needed, and the
bundle's [header](qwen3.md#prepare-the-bundle-and-header) is enough:

    python export.py qwen3-8b-gptq.header --device-bundle /data/local/tmp/qwen3-8b-gptq.bundle \
        --target v79 --processes 2 --out qwen3-8b-v79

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

A package takes 5 to 13 MB. The weights stay in the bundle.

## Run

Copy the bundle to `--device-bundle` and the package to a directory from
which the device can run programs, such as one under `/data/local/tmp/`:

    adb push qwen3-8b-v79 /data/local/tmp/
    adb shell
    cd /data/local/tmp/qwen3-8b-v79 && chmod 755 llm
    ./llm generate --ids 9707,11,1879 --max-new 64
    ./llm generate --ids-file prompt.txt --temperature 0.7 --seed 1 --stop 151645
    ./llm generate --turns turns.txt
    ./llm bench --pp 512,1024 --tg 128

`generate` prints each token as it is sampled, then the speeds as
`generate.py` does. Without `--stop` it generates all `--max-new` tokens.
Each line of a `--turns` file is a whole prompt, and reuses the context of the
one before as `--reuse-prefix` does. `--bundle PATH` replaces the path given at the
export. The program compares the bundle's size and header with the exported
ones before it loads the weights.

`bench` measures as `bench.py` does, with the same prompts. For LFM2 Q4,
compare it with `bench.py --stream-decode`, which has the same kernel.

Ctrl-C ends the reply after the current step and closes the DSP. A second
one exits at once. Do not run it beside a live Session on the same DSP.

## From C or C++

[`native/llm.h`](../native/llm.h) is the interface behind the program: open,
generate with a callback per token, cancel and close. To build an application
into the package, pass its sources, and those of `native/` without
`main.cc`, as an `Executable` to `engine.runtime.export.export_decoder`.
