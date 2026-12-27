"""The native LLM driver on the host. It runs over a scripted client
(llm_session_host.cc) and must make the calls that the Python Decoder makes
over a scripted agent (llm_wire_utils.Wire), with the same bytes."""

import hashlib
import io
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tilelang.hexagon.runtime import client
from tilelang.hexagon.runtime.package import OfflineSession, load_package

from llm_text_utils import small_checkpoint
from llm_wire_utils import PLACEMENTS, read_calls, target
from llm_wire_utils import headers as headers, no_kernels as no_kernels, wired as wired
from session_test_utils import ARCH
from test_tilelang_hexagon_client import device_kernels as device_kernels
from test_tilelang_hexagon_llm_export import EXPORTED, _export, _open_live
from engine.model.text import Text
from engine.runtime import export

HERE = Path(__file__).parent
NATIVE = Path(export.__file__).resolve().parents[2] / "native"
OK, CANCELLED, INVALID, FAILED, BUSY, BROKEN = range(6)


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    """The harness of llm.h and the command line, both on the scripted client."""
    root = tmp_path_factory.mktemp("driver")
    host = Path(client.template_dir())
    flags = ["-O1", "-g", "-Wall", "-Wextra", "-Werror", "-I", str(host), "-I", str(NATIVE), "-I", str(HERE)]
    flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
    common = [host / "json.c", HERE / "llm_session_host.cc", *(NATIVE / name for name in export.SOURCES if name != "main.cc")]
    objects = []
    for source in [*common, HERE / "llm_driver_host.cc", NATIVE / "main.cc"]:
        compiler = ["cc", "-std=gnu11"] if source.suffix == ".c" else ["c++", "-std=gnu++17"]
        objects.append(str(root / f"{source.name}.o"))
        subprocess.run([*compiler, *flags, "-c", str(source), "-o", objects[-1]], check=True, timeout=300)
    for name, main in (("harness", objects[-2]), ("llm", objects[-1])):
        subprocess.run(["c++", "-fsanitize=address,undefined", *objects[:-2], main, "-o", str(root / name)], check=True, timeout=300)
    return SimpleNamespace(harness=root / "harness", llm=root / "llm")


def _run(command, tmp_path, text="", **environment):
    log = tmp_path / "calls.log"
    log.unlink(missing_ok=True)
    done = subprocess.run(
        list(map(str, command)),
        input=text,
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "LLM_HOST_LOG": str(log), **environment},
    )
    assert "Sanitizer" not in done.stderr and "runtime error" not in done.stderr, done.stderr
    return done, log.read_text().splitlines() if log.exists() else []


def _fnv(data):
    if not any(data):  # large states
        return pow(0x100000001B3, len(data), 1 << 64) * 0xCBF29CE484222325 % (1 << 64)
    value = 0xCBF29CE484222325
    for byte in data:
        value = (value ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return value


def _lines(package, log):
    """The live requests as the scripted client logs them. The Decoder's reads
    have no counterpart: the driver takes tokens from the events."""
    out = []
    for call in read_calls(package, log):
        if call[0] == "run":
            out.append(" ".join(["run", call[1], *(f"{k}={v}" for k, v in sorted(call[2].items()))]))
        elif call[0] == "write":
            out.append(f"write {call[1]} {call[2]} {len(call[3])} {_fnv(call[3]):016x}")
        elif call[0] == "time":
            out.append("time")
    return out


def _command(prompt, n_new, temperature=0.0, seed=0, reuse=False, cancel=-1, stops=(), *, name="generate"):
    return " ".join(map(str, [name, n_new, repr(temperature), seed, int(reuse), cancel, len(stops), *stops, len(prompt), *prompt]))


class Live:
    """The Python side: makes each turn on the Decoder, and keeps the harness's
    command and expected results."""

    def __init__(self, name, headers, package, options):
        self.d, _ = _open_live(name, headers, options)
        self.package, self.wire = package, self.d.session._sock
        self.commands, self.expected = [], []
        self.positions = []
        position = self.d._chat_position
        self.d._chat_position = lambda prompt: self.positions.append(position(prompt)) or self.positions[-1]

    def turn(self, prompt, n_new, temperature=0.0, seed=0, reuse=False, cancel=-1, stop_at=None, other_stops=()):
        stops = list(other_stops)
        if stop_at is not None:
            stops.insert(len(stops) // 2, self.wire.token(self.wire.predictions + stop_at))
        self.commands.append(_command(prompt, n_new, temperature, seed, reuse, cancel, stops))
        self.wire.log.clear()
        self.positions.clear()
        timings, reply, status = [], [], OK
        stream = self.d.stream(prompt, n_new, temperature, seed, timings=timings, reuse=reuse, stop_tokens=stops)
        for part in stream:
            reply += part
            if len(reply) - 1 == cancel:
                stream.close()
                status = CANCELLED
                break
        sums = [
            sum(t[i] for t in timings if t[0] == kernel) for kernel, i in (("prefill", 1), ("decode", 1), ("prefill", 2), ("decode", 2))
        ]
        head = [status, *(self.positions or [0]), sums[0], sums[1], f"{sums[2]:.6f}", f"{sums[3]:.6f}"]
        self.expected.append((" ".join(map(str, [*head, *reply])), _lines(self.package, self.wire.log)))
        return reply

    def compare(self, harness, header, tmp_path):
        done, log = _run([harness, tmp_path / "package", header], tmp_path, "\n".join(self.commands) + "\n")
        assert done.returncode == 0, done.stderr
        results = done.stdout.splitlines()[1:]
        assert results.pop() == "close 0 "
        calls = "\n".join(log).split("--")[1:]
        assert len(results) == len(calls) == len(self.expected)
        for command, result, made, (expected, requests) in zip(self.commands, results, calls, self.expected, strict=True):
            assert made.strip().splitlines() == requests, command[:200]
            assert result.split(" | ")[0] == expected, command[:200]


def _table(live, user):
    """Prompt lengths around every boundary, and replies around the capacity."""
    d, rng = live.d, random.Random(1)
    P, C, R, V = user["max_pos"], user["max_tokens"], user["prefill_rows"] or 64, d.c.vocab
    ids = lambda n: [rng.randrange(V) for _ in range(n)]  # noqa: E731
    lengths = {
        1,
        2,
        3,
        4,
        *(k * R + i for k in (1, 2, 128, 129) for i in (-1, 0, 1, 2)),
        *(k + i for k in (512, 1024) for i in range(-1, 4)),
    }
    lengths |= {k * C + i for k in (1, 2) for i in range(-2, 3)} | {P // R * R + i for i in range(-1, 3)} | {P - R, P - 1, P}
    lengths = sorted(n for n in lengths if 1 <= n <= P)
    for n in lengths:
        room = P - n + 1
        live.turn(ids(n), 1)
        k = min(room, rng.randrange(2, 40))
        live.turn(ids(n), k, 0.7, rng.randrange(1 << 24), stop_at=rng.randrange(k + 2), other_stops=ids(rng.randrange(8)))
        live.turn(ids(n), min(room, 5), 3.3, 5, reuse=True)
    for n in rng.sample(lengths, 4) + [lengths[-1]]:
        live.turn(ids(n), P - n + 1, 1.0, 1)
    for n in (1, 2):
        for k in (1, 2):
            for i in range(-2, 3):
                if 1 <= k * C - n + i <= P - n + 1:
                    live.turn(ids(n), k * C - n + i, reuse=n == 1, stop_at=k * C - n - 1 if i == 2 else None)
    live.turn(ids(3), 0)


def _conversation(live, user, turns):
    """Random turns, most of which continue, return to or leave the last one."""
    d, rng = live.d, random.Random(2)
    P, V = user["max_pos"], d.c.vocab
    ids = lambda n: [rng.randrange(V) for _ in range(n)]  # noqa: E731
    slack = user["ring"] - user["window"]
    prompt, reply, hits = [], [], set()
    for _ in range(turns):
        kind = rng.choice(("continue", "continue", "checkpoint", "checkpoint", "same", "shorter", "diverge", "new"))
        extra = ids(rng.choice((1, 1, 2, 3, 30, 200)))
        last = prompt
        prompt = {
            "continue": [*last, *reply, *extra],
            "checkpoint": [*last, *extra],
            "same": last,
            "shorter": last[:-1],
            "diverge": [*last[:-2], *extra],
            "new": extra,
        }[kind]
        if not 1 <= len(prompt) < P - 60:
            prompt = extra
        n_new = rng.choice((1, 2, 5, 40, P))
        if slack:  # replies that just fit, or not, beside the window
            n_new = rng.choice((n_new, slack, slack + 1, slack + 2))
        n_new = min(n_new, P - len(prompt) + 1)
        cancel = rng.randrange(n_new) if rng.random() < 0.15 else -1
        stop_at = rng.randrange(n_new) if rng.random() < 0.3 else None
        reuse = rng.random() < 0.9
        reply = live.turn(prompt, n_new, rng.choice((0.0, 0.8)), rng.randrange(99), reuse, cancel, stop_at)
        if reuse:
            hits.add(bool(live.positions[-1]))
    assert hits == {True, False}


# Beside the shared capacities: windows below a prefill batch, and a context
# that ends within one.
TIGHT = {"max_pos": 1280, "max_tokens": 90}


@pytest.mark.parametrize("capacity", [None, TIGHT], ids=["", "tight"])
@pytest.mark.parametrize("name", EXPORTED)
def test_the_calls_equal_the_decoders(name, capacity, programs, wired, headers, monkeypatch, tmp_path):
    model, arch, options = PLACEMENTS[name]
    options = {**options, **(capacity or {})}
    with target(monkeypatch, arch):
        package = _export(name, headers, tmp_path / "package", **(capacity or {}))
        live = Live(name, headers, package, options)
        _table(live, package.manifest["user"])
        _conversation(live, package.manifest["user"], 80)
        live.d.close()
    live.compare(programs.harness, headers(model), tmp_path)
    print(f"{name}: {len(live.commands)} turns, {sum(len(e[1]) for e in live.expected)} calls")


# ---- what the scripted agent of the Decoder has no part in -----------------------------
KINDS = ("qwen3", "lfm3 fp16", "lfm2 q4")  # one per kind of kernels


@pytest.fixture
def exported(request, no_kernels, headers, monkeypatch, tmp_path):
    name = getattr(request, "param", "lfm3 fp16")
    with target(monkeypatch, PLACEMENTS[name][1]):
        package = _export(name, headers, tmp_path / "package")
    return SimpleNamespace(name=name, package=package, header=headers(PLACEMENTS[name][0]), path=tmp_path / "package")


def _results(programs, exported, tmp_path, commands):
    done, log = _run([programs.harness, exported.path, exported.header], tmp_path, "\n".join(commands) + "\n")
    lines = [line.split(" | ") for line in done.stdout.splitlines()[1:]]
    close = lines.pop()[0]
    calls = [made.strip().splitlines() for made in "\n".join(log).split("--")[1:]]
    return [(int(head.split()[0]), head.split()[1:], message) for head, message in lines], calls, close


PROMPT = list(range(1, 40))


@pytest.mark.parametrize("exported", KINDS, indirect=True)
def test_faults_end_the_reply_and_the_context(exported, programs, tmp_path):
    user = exported.package.manifest["user"]
    q4 = user["kernels"] == "q4"
    turn, longer = _command(PROMPT, 6, reuse=True), _command([*PROMPT, 7, 7], 6, reuse=True)
    event, result = "unexpected decode event", "inconsistent decode result"
    # The runs before a turn's decode_stream: its prefill and its checkpoint.
    before = 2 if user["conv_states"] else 1
    faults = {**dict.fromkeys(("process", "step", "stage", "tag", "value", "negative", "extra"), event)}
    faults |= {**dict.fromkeys(("short", "steps", "stopped"), result), "fail": "decode_stream: scripted failure", "cancelled": "cancelled"}
    commands = [turn, longer]
    for fault in faults:
        commands += [f"script {fault} {before}", turn, longer]
    results, calls, close = _results(programs, exported, tmp_path, commands)
    assert close == "close 0 "
    assert results[1][0] == OK and int(results[1][1][0]) == len(PROMPT) - 1  # reused
    fresh = [f"write {view}" for view in user["conv_states"]]
    for i, (fault, message) in enumerate(faults.items()):
        status, _, error = results[2 + 2 * i]
        assert status == (CANCELLED if fault == "cancelled" else FAILED) and message in error, fault
        status, head, _ = results[3 + 2 * i]
        assert (status, head[0]) == (OK, "0"), fault  # nothing reused
        assert [line[: len(f)] for line, f in zip(calls[3 + 2 * i], fresh)] == fresh
    assert q4 == ("prefill" in user["programs"] and "decode" not in user["programs"])

    results, _, close = _results(programs, exported, tmp_path, [turn, "script broken 0", turn, turn])
    assert [r[0] for r in results] == [OK, BROKEN, BROKEN] and "scripted break" in results[2][2]
    assert close == f"close {BROKEN} the DSP was not released"


@pytest.mark.parametrize("exported", KINDS, indirect=True)
def test_cancel_and_calls_from_a_callback(exported, programs, tmp_path):
    prompt = [i % 90 for i in range(2400)]  # several prefill calls
    commands = [
        "script interrupt 0",
        _command(prompt, 4, reuse=True),
        _command(PROMPT, 1),
        _command(PROMPT, 5, name="nested"),
        # In the last call of a request, there is nothing left to end.
        _command(PROMPT, 9, cancel=8),
        _command(PROMPT, 2),
    ]
    results, calls, _ = _results(programs, exported, tmp_path, commands)
    assert [r[0] for r in results] == [CANCELLED, OK, OK, CANCELLED, OK]
    assert results[0][2] == "cancelled" and sum(line.startswith("run") for line in calls[0]) == 1
    assert results[2][1][5:7] == ["inner", str(BUSY * 10 + BUSY)] and len(results[2][1]) == 7 + 5


@pytest.mark.parametrize("exported", KINDS, indirect=True)
def test_wrong_requests_change_nothing(exported, programs, tmp_path):
    user = exported.package.manifest["user"]
    P, C, V = user["max_pos"], user["max_tokens"], user["vocab"]
    ones = lambda n: " ".join(["1"] * n)  # noqa: E731
    wrong = {
        _command([], 1): "the prompt is empty",
        _command([1, V, 2], 1): f"token 1 is {V}, the vocabulary has the ids 0 to {V - 1}",
        _command([-1], 1): "token 0 is -1",
        _command([1], -1): "must not be negative",
        _command([1] * (P + 1), 1): f"prompt of {P + 1} tokens and 1 new ones exceed the context of {P}",
        _command([1] * 3, P - 1): "exceed the context",
        _command([1], 1 << 62): "exceed the context",
        _command([1], 1, seed=1 << 24): "seed",
        _command([1], 1, seed=-1): "seed",
        _command([1], 1, 1e-300): "temperature",
        _command([1], 1, stops=[1] * 9): "at most 8 stop",
        _command([1], 1, stops=[V]): "token 0 is",
        f"prefill 4 {P} {P + 4} {ones(P + 4)}": "exceeds",
        f"prefill 0 {C + 1} {C + 1} {ones(C + 1)}": "exceeds",
        f"prefill {C + 1} 1 {C + 2} {ones(C + 2)}": "exceeds",
        f"decode 0 {C} 1 0 0 0": "exceeds",
        f"decode 0 1 {V} 0 0 0": "token 0 is",
    }
    first, later = _command(PROMPT, 6, reuse=True), _command([*PROMPT, 7], 1, reuse=True)
    results, calls, _ = _results(programs, exported, tmp_path, [first, *wrong, later])
    for (status, _, error), made, (command, message) in zip(results[1:-1], calls[1:-1], wrong.items(), strict=True):
        assert (status, made) == (INVALID, []) and message in error, (command[:80], error)
    assert results[-1][0] == OK and int(results[-1][1][0]) == len(PROMPT) - 1  # the context is still there


@pytest.mark.parametrize("family", ["lfm2", "qwen3"])
def test_pooled_prefill_groups(family, programs, no_kernels, monkeypatch, tmp_path):
    """A full group and a tail share the token buffer but use consecutive batch indices."""
    from tilelang.hexagon.runtime import session
    from engine.model.tiny import tiny_lfm2_moe_decode, tiny_qwen3_moe
    from engine.weights import bundle
    from engine.weights.q4 import build_tensors

    c, w = tiny_lfm2_moe_decode() if family == "lfm2" else tiny_qwen3_moe()
    path = str(tmp_path / "model")
    header = bundle.write(path, c.to_dict(), *build_tensors(c, w, expert_records=True))
    size = sum(p["nbytes"] for p in header["records"]["pieces"].values())
    lower = session.lower_kernels

    def kernels(*args, **kwargs):
        return [(name, "tl_pool_request_scan(", params, out) for name, _, params, out in lower(*args, **kwargs)]

    monkeypatch.setattr(session, "lower_kernels", kernels)
    exported = SimpleNamespace(path=tmp_path / "package", header=path)
    with target(monkeypatch, "v79"):
        export.export_decoder(
            path,
            "model",
            exported.path,
            max_pos=768,
            max_tokens=768,
            expert_pool=c.moe.experts * size,
            processes=1,
            prefill_rows=128,
            executable=False,
        )
    results, calls, _ = _results(programs, exported, tmp_path, ["prefill 0 650 650" + " 1" * 650])
    assert results[0][0] == OK, results
    assert [line for line in calls[0] if line.startswith("run ")] == [
        "run prefill_group4 batch0=0 batch1=1 batch2=2 batch3=3 n=650 pos0=0",
        "run prefill_group2 batch0=4 batch1=5 n=650 pos0=0",
    ]


def test_a_measured_4_bit_prefill_fits_whole_batches(programs, no_kernels, headers, monkeypatch, tmp_path):
    """Rejected before the model changes."""
    P = 1088
    with target(monkeypatch, "v79"):
        package = _export("lfm2 q4 4-bit", headers, tmp_path / "package", max_pos=P, max_tokens=P)
    exported = SimpleNamespace(path=tmp_path / "package", header=headers("lfm2"))
    R = package.manifest["user"]["prefill_rows"]
    end = P // R * R  # the last whole batch
    assert 0 < end < P
    measure = lambda name, depth, n, *rest: " ".join(map(str, [name, depth, n, *rest, depth + n, *[1] * (depth + n)]))  # noqa: E731
    fitting = [measure("prefill", 0, end), measure("prefill", end - R, 1), measure("decode", end, 1, 1, 0, 0)]
    crossing = [measure("prefill", 0, end + 1), measure("prefill", end - 1, 1), measure("decode", end + 1, 1, 1, 0, 0)]
    results, calls, _ = _results(programs, exported, tmp_path, [*fitting, *crossing])
    assert [r[0] for r in results] == [OK] * 3 + [INVALID] * 3, results
    assert all(calls[:3]) and not any(calls[3:])


def test_open_errors(exported, programs, tmp_path):
    def opened(header=exported.header, **environment):
        done, log = _run([programs.harness, exported.path, header], tmp_path, **environment)
        assert not log
        return done.stdout.splitlines()[0]

    assert opened().startswith("lfm3 ")
    other = tmp_path / "other"
    data = bytearray(Path(exported.header).read_bytes())
    data[-1] ^= 1
    other.write_bytes(data)
    assert opened(other) == f"open: {other} is not the bundle that the package was exported for"
    other.write_bytes(data[:100])
    assert "is not the bundle" in opened(other)
    assert "No such file" in opened(tmp_path / "missing")
    assert opened(LLM_HOST_OPEN_ERROR="no DSP") == "open: no DSP"
    manifest = exported.path / "manifest.json"
    good = json.loads(manifest.read_text())
    for change, message in (
        ({"kind": "x"}, "holds no language model"),
        ({"version": 9}, "Export it again"),
        ({"vocab": "x"}, "no valid user.vocab"),
        ({"max_tokens": 1}, "no valid user.max_tokens"),
        ({"control": {}}, "no valid user.control.process"),
        ({"kernels": "x"}, "unknown kernels"),
    ):
        manifest.write_text(json.dumps({**good, "user": {**good["user"], **change}}))
        assert message in opened(), change
    manifest.write_text("{")
    assert "manifest.json" in opened()
    manifest.unlink()
    assert "No such file" in opened()


def test_sha256(tmp_path):
    """Around the padding's boundaries."""
    source = tmp_path / "main.cc"
    source.write_text(
        '#include "sha256.h"\n#include <cstdio>\n#include <vector>\nint main() {\n'
        "  for (size_t n = 0; n < 300; ++n) {\n    std::vector<uint8_t> data(n, uint8_t(n));\n"
        "    std::puts(llm_native::sha256_hex(data.data(), n).c_str());\n  }\n}\n"
    )
    command = ["c++", "-std=gnu++17", "-I", str(NATIVE), str(source), str(NATIVE / "sha256.cc"), "-o", str(tmp_path / "main")]
    subprocess.run(command, check=True, timeout=120)
    out = subprocess.run([str(tmp_path / "main")], check=True, capture_output=True, text=True).stdout.split()
    assert out == [hashlib.sha256(bytes([n % 256]) * n).hexdigest() for n in range(300)]


# ---- the command line ------------------------------------------------------------------
def test_generate_prints_the_decoders_tokens(programs, wired, headers, monkeypatch, tmp_path):
    name = "lfm2 q4"
    with target(monkeypatch, "v79"):
        package = _export(name, headers, tmp_path / "package")
        live = Live(name, headers, package, PLACEMENTS[name][2])
        stop = live.wire.token(4)
        turns = [PROMPT, [*PROMPT, 5, 6], [3]]
        replies = [live.turn(p, 9, 0.5, 11, reuse=True, other_stops=[stop]) for p in turns]
        live.d.close()
    # The program finds the package beside itself.
    program = shutil.copy(programs.llm, tmp_path / "package" / "llm")
    bundle = ["--bundle", headers("lfm2")]
    (tmp_path / "turns").write_text("\n".join(",".join(map(str, p)) for p in turns) + "\n\n")
    done, log = _run(
        [program, "generate", "--turns", tmp_path / "turns", "--max-new", 9, "--temperature", 0.5, "--seed", 11, "--stop", stop, *bundle],
        tmp_path,
    )
    assert done.returncode == 0 and re.fullmatch(r"\[session ready in \d+ s\]\n", done.stderr)
    assert log == [line for _, lines in live.expected for line in lines]
    lines = done.stdout.splitlines()
    assert [[int(t) for t in line.split()] for line in lines[::3]] == replies and len(replies[0]) == 5
    assert re.fullmatch(r"\[prompt 39 tokens, prefill 250 ms; 4 tokens, decode 5 steps at 20\.0 t/s; \d+\.\d\d s in all\]", lines[1])
    assert lines[2::3] == ["[0 prompt tokens reused]", "[38 prompt tokens reused]", "[0 prompt tokens reused]"]

    (tmp_path / "ids").write_text("1, 2\n3")
    for source in (["--ids", "1 2,3"], ["--ids-file", tmp_path / "ids"]):
        done, _ = _run([program, "generate", *source, "--max-new", 2, *bundle], tmp_path)
        assert done.returncode == 0 and "[prompt 3 tokens" in done.stdout and "reused" not in done.stdout
    for arguments, message in (
        ([], "expected generate or bench"),
        (["generate"], "give one of --prompt, --chat, --ids"),
        (["generate", "--ids", "1", "--ids-file", tmp_path / "ids"], "give one of --prompt, --chat, --ids"),
        (["generate", "--ids", "1", "--prompt", "x"], "give one of --prompt, --chat, --ids"),
        (["generate", "--chat", "--prompt", "x"], "give one of --prompt, --chat, --ids"),
        (["generate", "--ids", "1", "--no-think"], "--no-think needs --prompt or --chat"),
        (["generate", "--ids", "1", "--system", "x"], "--system needs --prompt or --chat"),
        (["generate", "--ids", " "], "the prompt is empty"),
        (["generate", "--ids", "1,x"], "got 'x'"),
        (["generate", "--ids"], "needs a value"),
        (["generate", "--ids-file", tmp_path / "none"], "cannot read"),
        (["generate", "--ids", "1", "--seed", 1 << 24], "--seed"),
        (["generate", "--ids", "1", "--temperature", "nan"], "--temperature"),
        (["generate", "--ids", "1", "--pp", "1"], "unknown option --pp"),
        (["generate", "--ids", "99999999", *bundle], "the vocabulary has the ids"),
        (["bench", "--pp", "0", "--tg", "0"], "give a length"),
        (["bench", "--pp", "9999", *bundle], "must fit the context of 2560"),
    ):
        done, _ = _run([program, *arguments], tmp_path)
        assert done.returncode == 2 and message in done.stderr, arguments
    for source in (["--prompt", "x"], ["--chat"]):
        done, _ = _run([program, "generate", *source, *bundle], tmp_path)
        assert done.returncode == 1 and "takes token ids only. Export it with --checkpoint" in done.stderr
    done, _ = _run([program, "generate", "--ids", "1", "--bundle", tmp_path / "ids"], tmp_path)
    assert done.returncode == 1 and "is not the bundle" in done.stderr


def test_ctrl_c(exported, programs, tmp_path):
    """The first ends the reply and closes the session, the second the program."""

    def interrupted(times, **environment):
        command = [programs.llm, "generate", "--package", exported.path, "--bundle", exported.header, "--ids", "1", "--max-new", "1000"]
        env = {**os.environ, "LLM_HOST_LOG": str(tmp_path / "log"), "LLM_HOST_DELAY_US": "20000", **environment}
        process = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE, env=env)
        try:
            out = process.stdout.read(8)  # it generates
            for _ in range(times):
                process.send_signal(signal.SIGINT)
                time.sleep(0.2)
            out += process.communicate(timeout=10)[0]
        finally:
            process.kill()
        return process.returncode, out.decode()

    status, out = interrupted(1)
    tokens = int(re.search(r"; (\d+) tokens, decode", out)[1])
    assert status == 130 and 0 < tokens < 1000 and len(out.split("\n")[0].split()) == tokens
    status, out = interrupted(2, LLM_HOST_DEAF="1")
    assert status == 130 and "[prompt" not in out


# ---- text ------------------------------------------------------------------------------
def _export_text(name, headers, monkeypatch, tmp_path, **options):
    family = "qwen3" if name.startswith("qwen3") else "lfm2"
    checkpoint = small_checkpoint(tmp_path / "checkpoint", family)
    _export(name, headers, tmp_path / "package", checkpoint=str(checkpoint), **options)
    return checkpoint


# A white space that only str.strip() knows, each kind of line end, a special
# token that no text spells out, and no newline at the end.
TURNS = "Hello, world!\r\n\n  \x1c 今天天气怎么样？\u3000\n \t \r\npython\rcafe\u0301 <think>\n\nBye".encode()


@pytest.mark.parametrize("name", ["qwen3", "moe", "lfm2 q4"])
def test_text_equals_generate_py(name, programs, wired, headers, monkeypatch, tmp_path, capsys):
    """The printed text, the ids and the requests, for single prompts and a chat."""
    import generate

    model, arch, options = PLACEMENTS[name]
    with target(monkeypatch, arch):
        checkpoint = _export_text(name, headers, monkeypatch, tmp_path)
        package = load_package(tmp_path / "package")
        cases = [
            ["--prompt", "Hello", "--prompt", "", "--prompt", "e\u0301\n\n中文 ", "--max-new", "1400", "--show-ids"],
            ["--prompt", "Hi", "--system", "Be brief.", "--no-think", "--temperature", "0.5", "--seed", "7", "--max-new", "30"],
            ["--chat", "--max-new", "150", "--show-ids"],
            ["--chat", "--system", " x\n", "--no-think", "--max-new", "60"],
        ]
        stopped = 0
        for arguments in cases:
            requests = []

            def opened(*_, requests=requests, **__):
                d, _ = _open_live(name, headers)
                close = d.close
                d.close = lambda: (requests.extend(d.session._sock.log), close())
                return d

            monkeypatch.setattr(generate, "Decoder", opened)
            monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(TURNS), encoding="utf-8"))
            command = [
                "generate.py",
                "bundle",
                "device",
                str(checkpoint),
                *arguments,
                *(["--reuse-prefix"] if "--chat" in arguments else []),
            ]
            monkeypatch.setattr(sys, "argv", [*command, "--max-pos", str(options["max_pos"])])
            capsys.readouterr()
            generate.main()
            expected = re.sub("\r\n?", "\n", capsys.readouterr().out)  # as subprocess reads the program's output
            command = [programs.llm, "generate", "--package", tmp_path / "package", "--bundle", headers(model), *arguments]
            done, log = _run(command, tmp_path, TURNS.decode())
            assert done.returncode == 0, done.stderr
            wall = re.compile(r"[\d.]+ s in all")
            assert wall.sub("", done.stdout) == wall.sub("", expected), arguments
            assert log == _lines(package, requests)
            stopped += sum(int(n) != 1400 for n in re.findall(r"; (\d+) tokens", expected)) if "1400" in arguments else 0
        assert stopped  # by the model's own stop token
        assert expected.count("[prompt") == 5

        done, log = _run([*command, "--stop", "1"], tmp_path, "x")
        assert done.returncode == 0
        # What does not fit is refused, a fixed prompt before the model opens.
        done, log = _run([*command[:5], *command[5:6], "--prompt", "a b " * 2000], tmp_path)
        assert done.returncode == 2 and "must fit the context of 2560" in done.stderr and "session" not in done.stderr and not log
        done, _ = _run([*command[:6], "--chat", "--max-new", "9"], tmp_path, "Hi\n" + "a b " * 2000)
        assert done.returncode == 2 and "must fit the context of 2560" in done.stderr and done.stdout.count("[prompt") == 1


@pytest.mark.parametrize("exported", ["qwen3"], indirect=True)
def test_ctrl_c_in_a_chat(exported, programs, headers, monkeypatch, tmp_path):
    """The first during a reply ends that reply. Between turns it ends the program."""
    with target(monkeypatch, "v79"):
        checkpoint = _export_text("qwen3", headers, monkeypatch, tmp_path / "text")
    text = Text(str(checkpoint))
    command = [programs.llm, "generate", "--package", tmp_path / "text" / "package", "--bundle", exported.header]
    command += ["--chat", "--max-new", "1000", "--show-ids", "--stop", "1408"]
    env = {**os.environ, "LLM_HOST_LOG": str(tmp_path / "log"), "LLM_HOST_DELAY_US": "10000"}
    process = subprocess.Popen(list(map(str, command)), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)

    def turn(question, wait):
        process.stdin.write(question.encode() + b"\n")
        process.stdin.flush()
        time.sleep(wait)
        process.send_signal(signal.SIGINT)
        lines = [b""]
        while not lines[-1].startswith(b"reply IDs"):
            lines.append(process.stdout.readline())
            assert lines[-1], process.stderr.read()
        return [json.loads(line.split(b" ", 2)[2]) for line in lines[-2:]]

    try:
        first, reply = turn("One?", 1.5)
        assert 0 < len(reply) < 900
        messages = [
            {"role": "user", "content": "One?"},
            {"role": "assistant", "content": text.decode(reply)},
            {"role": "user", "content": "Two?"},
        ]
        assert first == text.chat(messages[:1])
        second, reply = turn("Two?", 0.5)
        assert second == text.chat(messages) and 0 < len(reply) < 900
        time.sleep(0.3)
        assert process.poll() is None
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=10) == 130
    finally:
        process.kill()
        process.communicate()
    # The second prompt starts from an empty context.
    runs = [line for line in (tmp_path / "log").read_text().splitlines() if line.startswith("run prefill")]
    assert len(runs) == 2 and runs[1].split("n=")[1].split()[0] == str(len(second) - 1)


@pytest.mark.parametrize("depth", [0, 700])
@pytest.mark.parametrize("name", ["qwen3 overlap", "moe", "moe forced", "lfm3 fp16", "lfm2 fp16 forced", "lfm2 q4", "lfm2 q4 forced"])
def test_bench_makes_the_calls_of_bench_py(name, depth, programs, wired, headers, monkeypatch, tmp_path, capsys):
    import bench

    model, arch, options = PLACEMENTS[name]
    with target(monkeypatch, arch):
        package = _export(name, headers, tmp_path / "package")
        d, _ = _open_live(name, headers)
        args = SimpleNamespace(
            pp=[1, 1030], tg=[40], runs=2, depth=depth, temperature=0.5, stream_decode=False,
            tensor_parallel=False, overlap=False, streamed=False, streamed_kv=False,
        )  # fmt: skip
        for events in (False, True):
            args.stream_decode = events
            d.session._sock.log.clear()
            d.session._sock.predictions = 0
            capsys.readouterr()
            bench._run(d, args, 0)
            table = [line for line in capsys.readouterr().out.splitlines() if line.startswith("|")]
            expected = _lines(package, d.session._sock.log)
            command = [programs.llm, "bench", "--package", tmp_path / "package", "--bundle", headers(model), "--pp", "1,1030", "--tg", "40"]
            command += ["--repeat", 2, "--depth", depth, "--temperature", 0.5, *(["--stream-decode"] if events else [])]
            done, log = _run(command, tmp_path)
            assert done.returncode == 0, done.stderr
            assert log == expected and done.stdout.splitlines() == table
        d.close()


def test_the_driver_builds_for_the_device(device_kernels, tmp_path):
    """Cross-compiled for the environment's target, into a package of small kernels."""
    with OfflineSession.of_lowered(device_kernels, dsp_arch=ARCH) as s:
        s.write_package(tmp_path / "package", executable=export.DRIVER)
    assert os.access(tmp_path / "package" / "llm", os.X_OK)
