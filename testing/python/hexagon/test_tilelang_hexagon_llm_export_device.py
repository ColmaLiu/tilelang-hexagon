"""An exported model and the live Decoder on a device, call by call.

Needs TL_HEXAGON_DEVICE_TEST=1 and
    TL_HEXAGON_LLM_PACKAGE  a package of examples/hexagon/llm/export.py --tool
    TL_HEXAGON_LLM_HEADER   the header it was exported from
    TL_HEXAGON_LLM_OPTIONS  its placement and prefill options, if any
    TL_HEXAGON_LLM_BUNDLE   the bundle on the device, if not at the path given at the export
"""

import argparse
import os
import re
import shlex
import struct

import pytest

from tilelang.hexagon.runtime import package

from llm_wire_utils import Recorder, read_calls
from test_tilelang_hexagon_client import _device
from engine.runtime.cli import add_placement_arguments, add_prefill_arguments, placement_options, prefill_options
from engine.runtime.decoder import Decoder

PACKAGE = os.environ.get("TL_HEXAGON_LLM_PACKAGE")
DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not PACKAGE, reason="select a package explicitly")


def _options(text):
    p = argparse.ArgumentParser()
    add_placement_arguments(p)
    add_prefill_arguments(p)
    args = p.parse_args(shlex.split(text))
    return {**placement_options(args), **prefill_options(args)}


def _live(d, exported):
    """The Decoder's calls in several turns, its predictions, and what it read."""
    # Lazy buffers get their ids in the package's order.
    list(d.stream([1], 1))
    d._copy_chat_conv(restore=False)
    d.reset()
    d.session._sock = recorder = Recorder(d.session._sock)
    tokens, reads = [], []

    def turn(prompt, n_new, *sampling, reuse=False):
        reply = [t for part in d.stream(prompt, n_new, *sampling, reuse=reuse) for t in part]
        tokens.extend(reply)
        reads.append(d.logits.read(d.c.vocab * 4))
        return reply

    prompt = [(7 * i + 1) % 1000 + 10 for i in range(700)]
    turn(prompt[:3], 16)
    turn(prompt, 32, 0.7, 37)
    reply = turn(prompt, 24, reuse=True)
    turn([*prompt, *reply, *prompt[:40]], 16, reuse=True)  # continues
    turn([*prompt, *prompt[:9]], 16, reuse=True)  # from the checkpoint
    d.reset()
    d._decode(prompt[:5], 0, 40, 5)  # a fixed length, without a control stage
    reads.append(d.tokens.read(41 * 4))
    if not d.staged:  # LFM2 Q4's kernel always emits its predictions
        tokens.extend(struct.unpack("<36i", reads[-1][5 * 4 :]))
    log = list(recorder.log)
    d.session._sock = recorder.sock
    return read_calls(exported, log), tokens, reads


@DEVICE
def test_the_tool_repeats_the_live_calls(tmp_path):
    """The live Decoder runs first and closes. Then tl_package makes its calls."""
    exported = package.load_package(PACKAGE)
    (weights,) = exported.manifest["files"]
    bundle = os.environ.get("TL_HEXAGON_LLM_BUNDLE", weights["path"])
    d = Decoder(os.environ["TL_HEXAGON_LLM_HEADER"], bundle, stream_q4=True, **_options(os.environ.get("TL_HEXAGON_LLM_OPTIONS", "")))
    try:
        calls, tokens, reads = _live(d, exported)
    finally:
        d.close()

    with _device() as connection:
        for entry in os.scandir(PACKAGE):
            connection.push(entry.path)
        arguments, files, outputs = ["--file", f"{weights['name']}={bundle}", "--events"], {}, []
        for call in calls:
            if call[0] == "run":
                arguments += ["--run", call[1], *(f"{k}={v}" for k, v in call[2].items())]
            elif call[0] == "write":
                _, view, offset, data = call
                if data not in files:
                    files[data] = f"write{len(files)}"
                    (tmp_path / files[data]).write_bytes(data)
                    connection.push(str(tmp_path / files[data]))
                arguments += ["--write", f"{view}={connection.workdir}/{files[data]}@{offset}"]
            elif call[0] == "read":
                assert call[2] == 0
                outputs.append(f"{connection.workdir}/read{len(outputs)}")
                arguments += ["--read", f"{call[1]}={outputs[-1]}"]
        command = f"cd {shlex.quote(connection.workdir)} && chmod 755 tl_package && ./tl_package . {shlex.join(arguments)}"
        code, output = connection.shell(command, timeout=900)
        assert code == 0, output
        assert [int(t) for t in re.findall(r"^event .* value=(-?\d+)$", output, re.M)] == tokens
        assert len(outputs) == len(reads)
        for i, (path, expected) in enumerate(zip(outputs, reads)):
            connection.pull(path, str(tmp_path / "read"))
            assert (tmp_path / "read").read_bytes()[: len(expected)] == expected, f"read {i} differs"
    print(f"{sum(call[0] == 'run' for call in calls)} runs, {len(tokens)} tokens and {len(reads)} reads agree")
