"""The native driver and the live Decoder on a device: the same tokens, and
both benchmarks.

Needs TL_HEXAGON_DEVICE_TEST=1 and
    TL_HEXAGON_LLM_DRIVER   a package of examples/hexagon/llm/export.py
and TL_HEXAGON_LLM_HEADER, TL_HEXAGON_LLM_OPTIONS and TL_HEXAGON_LLM_BUNDLE as in
test_tilelang_hexagon_llm_export_device.py.
"""

import os
import shlex
from types import SimpleNamespace

import pytest

from tilelang.hexagon.runtime import package

from llm_wire_utils import DEVICE_BUNDLE as DEVICE_BUNDLE  # adds the example to sys.path
from test_tilelang_hexagon_client import _device
from test_tilelang_hexagon_llm_export_device import _options
from engine.runtime.decoder import Decoder

PACKAGE = os.environ.get("TL_HEXAGON_LLM_DRIVER")
DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not PACKAGE, reason="select a package explicitly")
SAMPLED = (0.7, 37)
PP, TG, RUNS = [512, 1024], [128], 3


def _live(d):
    """Replies to single prompts, (prompt, n_new, sampling) -> tokens, and to the
    turns of a conversation."""

    def reply(prompt, n_new, *sampling, reuse=False):
        return [t for part in d.stream(prompt, n_new, *sampling, reuse=reuse) for t in part]

    prompt = [(7 * i + 1) % 1000 + 10 for i in range(700)]
    single = [(prompt[:1], 40), (prompt[:3], 64), (prompt, 64), (prompt, 64, *SAMPLED), (prompt[:513], 200, *SAMPLED)]
    replies = [(case, reply(*case)) for case in single]
    turns = [prompt]
    answers = [reply(prompt, 24, reuse=True)]
    # One continues, one returns to the checkpoint, one starts over.
    for following in ([*prompt, *answers[0], *prompt[:40]], [*prompt, *answers[0], *prompt[:40], 9, 9], prompt[5:300]):
        turns.append(following)
        answers.append(reply(following, 24, reuse=True))
    return replies, turns, answers


@DEVICE
def test_the_driver_generates_the_decoders_tokens(tmp_path, capsys):
    """The live Decoder runs first and closes. Then llm does the same."""
    import bench

    exported = package.load_package(PACKAGE)
    (weights,) = exported.manifest["files"]
    bundle = os.environ.get("TL_HEXAGON_LLM_BUNDLE", weights["path"])
    options = _options(os.environ.get("TL_HEXAGON_LLM_OPTIONS", ""))
    d = Decoder(os.environ["TL_HEXAGON_LLM_HEADER"], bundle, stream_q4=True, **options)
    try:
        replies, turns, answers = _live(d)
        capsys.readouterr()
        flags = {name: bool(options.get(name)) for name in ("tensor_parallel", "overlap", "streamed", "streamed_kv")}
        for events in (False, True):
            bench._run(d, SimpleNamespace(pp=PP, tg=TG, runs=RUNS, depth=0, temperature=0.0, stream_decode=events, **flags), 0)
        live_table = capsys.readouterr().out
    finally:
        d.close()

    with _device() as connection:
        for entry in os.scandir(PACKAGE):
            connection.push(entry.path)
        (tmp_path / "turns").write_text("\n".join(",".join(map(str, turn)) for turn in turns))
        connection.push(str(tmp_path / "turns"))

        def shell(command):
            code, output = connection.shell(f"cd {shlex.quote(connection.workdir)} && chmod 755 llm && {command}", timeout=900)
            return code, output

        def llm(*arguments):
            code, output = shell(f"./llm {shlex.join(map(str, arguments))} --bundle {shlex.quote(bundle)}")
            assert code == 0, output
            print(output if arguments[0] == "bench" else "\n".join(line for line in output.splitlines() if line.startswith("[")))
            return [[int(t) for t in line.split()] for line in output.splitlines() if line.replace(" ", "").isdecimal()]

        # Ctrl-C after the first token. The runs below then open the DSP again.
        long = exported.manifest["user"]["max_pos"] - 2
        code, output = shell(
            f"(./llm generate --ids 1,2,3 --max-new {long} --bundle {shlex.quote(bundle)} > cancelled & p=$!; "
            "while [ ! -s cancelled ] && kill -0 $p; do sleep 1; done; kill -INT $p; wait $p; echo status=$?; cat cancelled)"
        )
        assert code == 0 and "status=130" in output and f" {long} tokens" not in output, output

        for (prompt, n_new, *sampling), expected in replies:
            temperature, seed = sampling or (0, 0)
            found = llm("generate", "--ids", ",".join(map(str, prompt)), "--max-new", n_new, "--temperature", temperature, "--seed", seed)
            assert found == [expected], (len(prompt), n_new, sampling)
        assert llm("generate", "--turns", "turns", "--max-new", 24) == answers
        lengths = ["--pp", ",".join(map(str, PP)), "--tg", ",".join(map(str, TG)), "--repeat", RUNS]
        print("llm bench, then bench.py")
        llm("bench", *lengths)
        llm("bench", "--pp", 0, *lengths[2:], "--stream-decode")
    print(live_table)
