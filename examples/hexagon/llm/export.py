"""Export a model for a phone or a board as a package that runs there without
Python: its kernels, the setup of its buffers and its calls as templates.
No device is needed.

    python export.py qwen3-8b-gptq.header --device-bundle /data/local/tmp/qwen3-8b-gptq.bundle \\
        --checkpoint Qwen3-8B --target v79 --processes 2 --out qwen3-8b-v79

and on the device, from the package's directory,

    ./llm generate --prompt "What is the capital of France?"

Without `--checkpoint` the package takes and prints token IDs only.
The bundle's header is enough. The weights stay in the bundle on the device,
which the package reads from `--device-bundle`. The placement and prefill
options are those of ``generate.py``. They, the target and the capacities are
fixed in the package: export again to change them.
"""

import argparse
import os
import time

from engine.runtime.cli import add_placement_arguments, add_prefill_arguments, placement_options, prefill_options
from engine.runtime.export import DRIVER, export_decoder

# The OS of each architecture's supported device, and what the SA8650's
# firmware needs (docs/hexagon_env_setup.md), unless the environment decides.
TARGETS = {
    "v79": ({"TILELANG_HEXAGON_HLOS": "android"}, {}),
    "v73": (
        {"TILELANG_HEXAGON_HLOS": "linux"},
        {"TILELANG_HEXAGON_ELF_CRC": "1", "TILELANG_HEXAGON_LEGACY_COMPUTE_RES": "1"},
    ),
}


def select_target(arch: str) -> None:
    """Build for `arch` whatever device the environment was set up for."""
    fixed, defaults = TARGETS[arch]
    os.environ.update(fixed, HEXAGON_DSP_ARCH=arch)
    for name, value in defaults.items():
        os.environ.setdefault(name, value)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle", help="the bundle or its header")
    p.add_argument("--device-bundle", required=True, help="the bundle's path on the device, which can be replaced there")
    p.add_argument("--checkpoint", help="the directory of tokenizer.json and the chat template, for text on the device")
    p.add_argument("--out", required=True, help="the package's directory")
    p.add_argument("--overwrite", action="store_true", help="replace the package in --out")
    p.add_argument("--target", choices=TARGETS, help="the DSP: v79 for a phone, v73 for the SA8650 board (default: the environment's)")
    p.add_argument("--worker-capacity", type=int, help="the DSP's worker threads (default: 6 on v79, 4 on v73)")
    p.add_argument("--tool", action="store_true", help="store tl_package, which runs single programs, in place of llm")
    p.add_argument("--verbose", action="store_true", help="show the builds")
    add_placement_arguments(p)
    add_prefill_arguments(p)
    args = p.parse_args()
    if args.target:
        select_target(args.target)
    if os.environ.get("TILELANG_HEXAGON_HLOS") == "linux" and not os.environ.get("TILELANG_HEXAGON_LINUX_RPC_LIB_DIR"):
        p.error("a board's package links the BSP's FastRPC library. Set TILELANG_HEXAGON_LINUX_RPC_LIB_DIR to the directory that holds it")
    t0 = time.time()
    try:
        export_decoder(
            args.bundle,
            args.device_bundle,
            args.out,
            checkpoint=args.checkpoint,
            worker_capacity=args.worker_capacity,
            overwrite=args.overwrite,
            executable=True if args.tool else DRIVER,
            verbose=args.verbose,
            **placement_options(args),
            **prefill_options(args),
        )
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        p.error(str(error))
    size = sum(entry.stat().st_size for entry in os.scandir(args.out))
    print(f"{args.out}: {size / 1e6:.1f} MB in {time.time() - t0:.0f} s. Copy it to the device, which needs {args.device_bundle}")


if __name__ == "__main__":
    main()
