"""Text on a device: `llm` against generate.py, with the same prompts and chats.

Needs TL_HEXAGON_DEVICE_TEST=1 and
    TL_HEXAGON_LLM_DRIVER      a package that examples/hexagon/llm/export.py made with --checkpoint
    TL_HEXAGON_LLM_CHECKPOINT  the directory of that checkpoint
and TL_HEXAGON_LLM_HEADER, TL_HEXAGON_LLM_OPTIONS and TL_HEXAGON_LLM_BUNDLE as in
test_tilelang_hexagon_llm_export_device.py.
"""

import io
import json
import os
import re
import shlex
import sys
from pathlib import Path

import pytest

from tilelang.hexagon.runtime import package

from llm_wire_utils import DEVICE_BUNDLE as DEVICE_BUNDLE  # adds the example to sys.path
from test_tilelang_hexagon_client import _device
from engine.model.text import Text

PACKAGE = os.environ.get("TL_HEXAGON_LLM_DRIVER")
CHECKPOINT = os.environ.get("TL_HEXAGON_LLM_CHECKPOINT")
DEVICE = pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not PACKAGE or not CHECKPOINT,
    reason="select a package and its checkpoint explicitly",
)
CHAT = "My name is Ana. What is the capital of France?\nAnd of 日本? 🗾\n  \nWhat is my name, and what does cafe\u0301 mean?\nThanks!\n"
CASES = [
    ["--prompt", "What is 17 times 23?", "--prompt", "用中文写一首关于春天的短诗。🌸", "--prompt", "def fib(n):\n\t", "--max-new", "96"],
    ["--prompt", "안녕? नमस्ते", "--system", "Answer in English.", "--no-think", "--temperature", "0.7", "--seed", "37", "--max-new", "64"],
    ["--chat", "--no-think", "--max-new", "64"],
    ["--chat", "--system", "Be brief.", "--max-new", "200"],
]


def _without_times(output):
    return re.sub(r"prefill \d+ ms|at [\d.]+ t/s|[\d.]+ s in all", "", output)


@DEVICE
def test_the_text_equals_generate_py(tmp_path, monkeypatch, capsys):
    """generate.py's live path runs first and closes. Then llm does the same."""
    import generate

    (weights,) = package.load_package(PACKAGE).manifest["files"]
    bundle = os.environ.get("TL_HEXAGON_LLM_BUNDLE", weights["path"])
    options = shlex.split(os.environ.get("TL_HEXAGON_LLM_OPTIONS", ""))
    expected = []
    for case in CASES:
        reuse = ["--reuse-prefix"] if "--chat" in case else []
        command = ["generate.py", os.environ["TL_HEXAGON_LLM_HEADER"], bundle, CHECKPOINT, *case, *reuse, "--show-ids", *options]
        monkeypatch.setattr(sys, "argv", command)
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(CHAT.encode()), encoding="utf-8"))
        capsys.readouterr()
        generate.main()
        expected.append(capsys.readouterr().out)

    with _device() as connection:
        for entry in os.scandir(PACKAGE):
            connection.push(entry.path)
        (tmp_path / "chat").write_bytes(CHAT.encode())
        connection.push(str(tmp_path / "chat"))

        def shell(command):
            code, output = connection.shell(f"cd {shlex.quote(connection.workdir)} && chmod 755 llm && {command}", timeout=900)
            assert code == 0, output
            connection.pull(f"{connection.workdir}/out", str(tmp_path / "out"))
            return output, (tmp_path / "out").read_bytes().decode()

        for case, live in zip(CASES, expected, strict=True):
            _, output = shell(f"./llm generate {shlex.join(case)} --show-ids --bundle {shlex.quote(bundle)} < chat > out")
            with capsys.disabled():
                print(f"\n==== generate.py {shlex.join(case)}\n{live}\n==== llm\n{output}")
            assert _without_times(output) == _without_times(live), case

        # Ctrl-C during a reply. The chat goes on with the part that was said.
        questions = ["Write a very long story about a lighthouse.", "Summarize what you wrote in one sentence."]
        status, output = shell(
            f"rm -f out go; {{ echo {shlex.quote(questions[0])}; while [ ! -e go ]; do sleep 1; done; echo {shlex.quote(questions[1])}; }} | "
            f"./llm generate --chat --show-ids --max-new 900 --bundle {shlex.quote(bundle)} > out & p=$!; "
            "while [ ! -s out ] && kill -0 $p; do sleep 1; done; kill -INT $p; sleep 2; touch go; wait $p; echo status=$?"
        )
        with capsys.disabled():
            print(output)
        assert "status=0" in status, status
        ids = [json.loads(line.split(" ", 2)[2]) for line in re.findall(r"^(?:prompt|reply) IDs \[.*\]$", output, re.M)]
        assert len(ids) == 4 and 0 < len(ids[1]) < 900
        text = Text(str(Path(CHECKPOINT)))
        messages = [{"role": "user", "content": questions[0]}, {"role": "assistant", "content": text.decode(ids[1])}]
        assert ids[2] == text.chat([*messages, {"role": "user", "content": questions[1]}])
