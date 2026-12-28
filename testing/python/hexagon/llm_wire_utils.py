"""LLM Decoders on real Sessions whose device is a script: every family and
placement, from a header alone, with the bytes of every request.

The kernels are declared but neither lowered nor built, and the script answers
every request like an agent whose calls succeed. A token stream's predictions
come from ``Wire.token``.
"""

import contextlib
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tilelang.engine.lower import extrac_params
from tilelang.hexagon.runtime import build, env, sequence, session

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.model.tiny import tiny_lfm2_moe_decode, tiny_lfm3  # noqa: E402
from engine.weights import bundle, fp16  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from engine.weights.tiny_q4 import tiny, tiny_qwen3  # noqa: E402

DEVICE_BUNDLE = "/data/local/tmp/model.bundle"

# name -> (model, architecture, Decoder options). Every family on every
# placement, with each kind of prefill.
SMALL = {"max_pos": 2560, "max_tokens": 1100}
PLACEMENTS = {
    "qwen3": ("qwen3", "v79", SMALL),
    "qwen3 split": ("qwen3", "v79", {**SMALL, "processes": 2, "prefill_rows": 256}),
    "qwen3 domains": ("qwen3", "v73", {**SMALL, "domains": [3, 4]}),
    "qwen3 streamed": ("qwen3", "v73", {**SMALL, "streamed": True}),
    "qwen3 streamed kv": ("qwen3", "v79", {**SMALL, "streamed_kv": True}),
    "qwen3 overlap": ("qwen3", "v73", {**SMALL, "overlap": True}),
    # More batches than one call runs, the last call of a single one.
    "qwen3 long overlap": ("qwen3", "v73", {"max_pos": 17152, "max_tokens": 16896, "overlap": True, "prefill_rows": 128}),
    "qwen3 pair": ("qwen3", "v73", {**SMALL, "tensor_parallel": True}),
    "qwen3 two pairs": ("qwen3", "v73", {**SMALL, "tensor_parallel": True, "processes": 4, "prefill_rows": 1024}),
    "qwen3 forced": ("qwen3", "v79", {**SMALL, "prefill_rows": None}),
    "moe": ("moe", "v79", SMALL),
    "moe split": ("moe", "v79", {**SMALL, "processes": 2}),
    "moe domains": ("moe", "v73", {**SMALL, "domains": [3, 4]}),
    "moe streamed": ("moe", "v73", {**SMALL, "streamed": True}),
    "moe pair": ("moe", "v73", {**SMALL, "tensor_parallel": True}),
    "moe two pairs": ("moe", "v73", {**SMALL, "tensor_parallel": True, "processes": 4}),
    "moe 512": ("moe", "v79", {**SMALL, "prefill_rows": 512}),
    "moe forced": ("moe", "v79", {**SMALL, "prefill_rows": None}),
    "lfm2 fp16": ("lfm2 fp16", "v79", {**SMALL, "processes": 1}),
    "lfm2 fp16 split": ("lfm2 fp16", "v79", {**SMALL, "processes": 3}),
    "lfm2 fp16 forced": ("lfm2 fp16", "v73", {**SMALL, "prefill_rows": None}),
    "lfm3 fp16": ("lfm3 fp16", "v79", {**SMALL, "processes": 1}),
    "lfm3 fp16 split": ("lfm3 fp16", "v73", {**SMALL, "processes": 2, "prefill_rows": 128}),
    "lfm2 q4": ("lfm2", "v79", {**SMALL, "stream_q4": True}),
    "lfm2 q4 512": ("lfm2", "v73", {**SMALL, "stream_q4": True, "prefill_rows": 512}),
    "lfm2 q4 4-bit": ("lfm2", "v79", {**SMALL, "stream_q4": True, "w8a8": False}),
    "lfm2 q4 forced": ("lfm2", "v79", {**SMALL, "stream_q4": True, "prefill_rows": None}),
    "lfm2 q4 plain": ("lfm2", "v79", SMALL),  # its decode kernel emits no tokens
}


def write_header(path, config: dict, tensors: dict, quant: dict) -> str:
    """The header of the bundle that ``bundle.write`` makes, without its data."""
    entries, offset = {}, 0
    for name, (_, dtype, shape, layout) in tensors.items():
        nbytes = bundle._BITS[dtype] * math.prod(shape) // 8
        entries[name] = {"dtype": dtype, "shape": list(shape), "offset": offset, "nbytes": nbytes, "layout": layout}
        offset = bundle._pad(offset + nbytes)
    raw = json.dumps({"config": config, "quant": quant, "tensors": entries}).encode()
    raw = bundle.MAGIC + struct.pack("<Q", len(raw)) + raw
    Path(path).write_bytes(raw.ljust(bundle._pad(len(raw)), b"\0"))
    return str(path)


def _model(name):
    if name == "qwen3":
        c, w, q = tiny_qwen3(vocab=1409, layers=5)
        return c, *build_tensors(c, w, q)
    if name == "moe":
        c, w = tiny_lfm2_moe_decode()
        return c, *build_tensors(c, w)
    if name == "lfm2":
        c, w, q = tiny()
        return c, *build_tensors(c, w, q)
    c, w = tiny_lfm3() if name == "lfm3 fp16" else tiny()[:2]
    return c, fp16.build_tensors(c, w), {}


@pytest.fixture(scope="session")
def headers(tmp_path_factory):
    """headers(model) -> the path of the tiny model's header."""
    root, paths = tmp_path_factory.mktemp("headers"), {}

    def path(name):
        if name not in paths:
            c, tensors, quant = _model(name)
            paths[name] = write_header(root / f"{name}.header", c.to_dict(), tensors, quant)
        return paths[name]

    return path


@contextlib.contextmanager
def target(patch, arch):
    """The environment of a phone (v79) or board (v73), without its SDK."""
    patch.setenv("HEXAGON_DSP_ARCH", arch)
    patch.setenv("TILELANG_HEXAGON_HLOS", "linux" if arch == "v73" else "android")
    patch.setenv("TILELANG_HEXAGON_DOMAIN", "3")
    yield


@pytest.fixture
def no_kernels(monkeypatch, tmp_path):
    """Sessions neither lower nor build their kernels."""

    class SDK:
        def __init__(self, dsp_arch=None):
            self.dsp_arch = dsp_arch or os.environ["HEXAGON_DSP_ARCH"]

        def validate(self):
            return self

    def built(project, iface, **kwargs):
        skel = tmp_path / f"lib{iface}_skel.so"
        skel.write_bytes(b"skel")
        return build.FastRPCArtifacts(dsp_skel=str(skel))

    monkeypatch.setattr(
        session, "lower_kernels", lambda kernels, target=None: [(f"k{i}", "", extrac_params(f), out) for i, (f, out) in enumerate(kernels)]
    )
    monkeypatch.setattr(env, "HexagonSDK", SDK)
    monkeypatch.setattr(build, "build_cmake_fastrpc", built)


class Wire:
    """A device behind a socket. ``log`` holds its requests, one per entry."""

    def __init__(self):
        self.log, self.reply, self.timeout = [], b"", session.CALL_TIMEOUT
        self.live, self.small, self.partial = set(), {}, b""
        self.predictions = 0
        self.vocab = 1 << 30
        self.frames = None  # the reply of the next pipeline

    def token(self, i: int) -> int:
        """The i-th prediction since the script was reset."""
        return (i * 7919 + 13) % self.vocab

    # ---- the socket ----
    def sendall(self, data):
        self.partial += bytes(data)
        if self.partial[0] == session._OP_WRITE and len(self.partial) < 21 + struct.unpack_from("<Q", self.partial, 13)[0]:
            return
        wire, self.partial = self.partial, b""
        if wire[0] != session._OP_CANCEL:
            self.log.append(wire)
            self.reply += self.answer(wire)

    def recv(self, count):
        assert self.reply, "the client waits for a reply that never comes"
        part, self.reply = self.reply[:count], self.reply[count:]
        return part

    def gettimeout(self):
        return self.timeout

    def settimeout(self, timeout):
        self.timeout = timeout

    def close(self):
        pass

    # ---- the agent ----
    def answer(self, wire):
        op = wire[0]
        if op in (session._OP_ALLOC, session._OP_STREAM, session._OP_IOVA_STREAM):
            free = next(i for i in range(256) if i not in self.live)
            self.live.add(free)
            return struct.pack("<i", free)
        if op in (session._OP_FREE, session._OP_FREE_STREAM):
            self.live.remove(struct.unpack_from("<i", wire, 1)[0])
            return b"\0" if op == session._OP_FREE_STREAM else b""
        if op == session._OP_LOAD:
            return struct.pack("<q", struct.unpack_from("<Q", wire, 13)[0])
        if op == session._OP_READ:
            return bytes(1 + struct.unpack_from("<Q", wire, 13)[0])
        if op == session._OP_TIMING:
            return struct.pack("<q", 250000000)
        if op == session._OP_WRITE:
            if len(wire) <= 21 + 64:
                self.small[struct.unpack_from("<iQ", wire, 1)] = wire[21:]
            return b"\0"
        if op == sequence.OP_SEQUENCE:
            return struct.pack("<IIIIIq", self.operations, 0xFFFFFFFF, 0, 0, 0, 9)
        if op in (session._OP_STAGES, session._OP_EDGES, session._OP_PIPELINE):
            reply, self.frames = self.frames, None
            return reply or b"\0"
        assert op in (session._OP_RUN, session._OP_SHUTDOWN, session._OP_CLOSE_STREAM), op
        return b"\0"

    def stream(self, process, stage, first, count, stops, *, single):
        """The frames of up to `count` predictions, from step `first` on."""
        out, stopped = b"", False
        for i in range(count):
            token = self.token(self.predictions)
            self.predictions += 1
            out += struct.pack("<BBHIIii", 1, process, 1, 0 if single else first + i, stage, 0, token)
            if token in stops:
                stopped = True
                break
        # A kernel that runs all its tokens in one step ends by itself.
        done = 1 if single else first + i + 1
        return out + struct.pack("<BBIB", 0, 0, done, int(not single and (stopped or i + 1 == count)))


def _scripted_pipeline(s, stages, steps, **options):
    """Session.pipeline with the frames of a token stream scripted before it."""
    wire, last = s._sock, stages[-1]
    if options.get("dynamic") or options.get("on_event"):
        kernel, process, args = last
        single = len(stages) == 1
        if single:  # LFM2 Q4: (..., stops, pos0, n, n_forced)
            stops, _, n, n_forced = args[-4:]
            count = n - n_forced + 1
        else:  # the control stage: (tokens, stops, step, n_forced, n_new)
            _, stops, _, n_forced, count = args
        ids = struct.unpack("<8i", wire.small[stops.id, stops.offset])
        if count:
            wire.frames = wire.stream(process, len(stages) - 1, n_forced - 1, count, ids, single=single)
        else:
            wire.frames = struct.pack("<BBIB", 0, 0, 1, 0)
    return PIPELINE(s, stages, steps, **options)


PIPELINE, SEQUENCE = session.Session.pipeline, session.Session.run_sequence


@pytest.fixture
def wired(monkeypatch, no_kernels):
    """Every Session opened is live, on a Wire of its own."""

    def connect(self, serial, ready_timeout):
        self._sock, self._conn, self._holds_device, self._closed = Wire(), SimpleNamespace(cleanup=lambda: None), False, False
        capacity = {"v73": 4, "v79": 6}[self._dsp_arch]
        self._capacities = dict.fromkeys(range(self.processes), capacity)

    def run_sequence(s, operations, **options):
        operations = list(operations)
        s._sock.operations = len(operations)
        return SEQUENCE(s, operations, **options)

    monkeypatch.setattr(session.Session, "_connect", connect)
    monkeypatch.setattr(session.Session, "pipeline", _scripted_pipeline)
    monkeypatch.setattr(session.Session, "run_sequence", run_sequence)
    monkeypatch.setattr(session, "device_worker_capacity", lambda target="hexagon": {"v73": 4, "v79": 6}[os.environ["HEXAGON_DSP_ARCH"]])


def digest(log) -> str:
    return hashlib.sha256(b"".join(struct.pack("<Q", len(wire)) + wire for wire in log)).hexdigest()[:16]


# ---- a package's calls in a live log ----------------------------------------------
class Recorder:
    """The socket of a live Session, which also keeps its requests in ``log``."""

    def __init__(self, sock):
        self.sock, self.log, self.partial = sock, [], b""

    def __getattr__(self, name):
        return getattr(self.sock, name)

    def sendall(self, data):
        self.sock.sendall(data)
        self.partial += bytes(data)
        if self.partial[0] == session._OP_WRITE and len(self.partial) < 21 + struct.unpack_from("<Q", self.partial, 13)[0]:
            return
        self.log.append(self.partial)
        self.partial = b""


def read_calls(package, log) -> list[tuple]:
    """The live requests `log` in the terms of a package's driver:
    ("run", program, parameters), ("write" or "read", view, offset, bytes or
    their count) and ("time",). Each must be, byte for byte, what the package's
    client sends."""
    views, calls = package.manifest["views"], []

    def view(bid, offset, size):
        for v in views:
            if v["buffer"] == bid and v["offset"] <= offset and offset + size <= v["offset"] + v["size"]:
                return v["name"], offset - v["offset"]
        raise AssertionError(f"no view holds {size} bytes at {offset} of buffer {bid}")

    for wire in log:
        op = wire[0]
        if op == session._OP_TIMING:
            calls.append(("time",))
        elif op in (session._OP_WRITE, session._OP_READ):
            bid, offset, size = struct.unpack_from("<iQQ", wire, 1)
            what = ("write", *view(bid, offset, size), wire[21:]) if op == session._OP_WRITE else ("read", *view(bid, offset, size), size)
            calls.append(what)
        else:
            calls.append(("run", *_read_program(package, wire)))
    return calls


def _read_program(package, wire):
    for name, program in package.programs.items():
        if len(program.request) != len(wire):
            continue
        params = {}
        for patch in program.record["patches"]:
            (params[patch["param"]],) = struct.unpack_from("<i", wire, patch["offset"])
        try:
            if program.encode(**params) == wire:
                return name, params
        except ValueError:  # out of a parameter's range: another program's
            pass
    raise AssertionError(f"no program makes the request {wire[:64].hex()}... of {len(wire)} bytes")
