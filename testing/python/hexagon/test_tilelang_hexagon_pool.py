"""Pools of file records: the slot policy, the protocol between kernels, the
agent's service and its readers on the host, and all of it on devices.

Device tests need TL_HEXAGON_DEVICE_TEST=1. The benchmark also needs
TL_HEXAGON_POOL_BENCHMARK=1.
"""

import contextlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import socket
import struct
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from tilelang.engine.param import KernelParam
from tilelang.hexagon.runtime import build, client, fastrpc, pool, session
from tilelang.hexagon.runtime.package import FileSpec, OfflineSession, load_package
from tilelang.hexagon.runtime.session import Copy, PoolError, Run, SequenceError
from test_tilelang_hexagon_sequence import native_agent as native_agent

HERE = Path(__file__).parent
SANITIZERS = {
    "": [],
    "address": ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer"],
    "thread": ["-fsanitize=thread"],
}
RANDOM, IN_ORDER, BY_WORKER, PREFETCH, NO_WAIT, TOO_MANY, WRONG_INDEX, NO_REQUEST, WRONG_RECORD, HINTS_ONLY, SAME_ID = range(11)
SCAN, SCAN_AND_HINT, SCAN_WITHOUT_RELEASES = range(11, 14)
EIO, SHORT, INTERRUPTED, SLOW, END, CACHE = 1, 2, 3, 4, 5, 100
WAIT_LIMIT_MS, CANCEL_MS = 1500, 300  # shorter than on a device


# ---- the policy ----------------------------------------------------------------
def test_slots_follow_a_model(tmp_path):
    source = (HERE / "session_pool_policy_host.c").read_text()
    text = pool.agent_source("unused", dynamic=0, recycle=0, scans=True)
    text = text[: text.index("static uint32_t* tl_pool_page(int fd)")]  # the FastRPC calls
    (tmp_path / "policy.c").write_text(source.replace("// GENERATED_POOL", text))
    command = ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O1", "-g", "-pthread", *SANITIZERS["address"]]
    subprocess.run([*command, str(tmp_path / "policy.c"), "-o", str(tmp_path / "policy")], check=True, timeout=120)
    result = subprocess.run([str(tmp_path / "policy"), "3000"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


# ---- the agent with a fake DSP ---------------------------------------------------
def _pool_params():
    return [KernelParam("int32", [32]) for _ in range(4)] + [KernelParam("int32", []) for _ in range(4)]


def _fault_params():
    return [KernelParam("int32", [32])] + [KernelParam("int32", []) for _ in range(4)]


KERNELS = [("ask", "tl_pool_wait(", _pool_params()), ("fault", "", _fault_params())]


@pytest.fixture(scope="module")
def built(native_agent, tmp_path_factory):
    """Builds the agent with the fake DSP, standalone or embedded, for kernels with or without scans."""
    root = tmp_path_factory.mktemp("pool-agent")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fastrpc, "PD_SETUP", "")
        for scans in (False, True):
            call = "tl_pool_request_scan(" if scans else ""
            contracts = [(name, source + call, fastrpc._plan(params, [])) for name, source, params in KERNELS]
            (root / f"agent-{scans}.c").write_text(session.gen_agent("pool_test", contracts))
    for name in ("AEEStdErr.h", "remote.h", "rpcmem.h", "dsp_capabilities_utils.h"):
        text = (native_agent.parent / name).read_text()
        (root / name).write_text("#pragma once\n" + text)
    interface = (native_agent.parent / "seq_test.h").read_text().replace("seq_test", "pool_test")
    (root / "pool_test.h").write_text(
        f"""#pragma once
#define __ANDROID__ 1
#define TEST_RESIDENT {session._RESIDENT}
#define TEST_DYNAMIC {session._DYNAMIC}
#define TEST_CANCEL {session._SchedulePage.CANCEL * 32}
#define TEST_POOL_FAILED {fastrpc.KERNEL_STATUS_BASE + pool.STATUS}
#ifdef __cplusplus
extern "C" {{
#endif
#include "rpcmem.h"
{interface}
#ifdef __cplusplus
}}
#endif
"""
    )
    templates = Path(client.template_dir()).parents[2]

    def build(sanitizer="", embedded=False, scans=False):
        executable = root / f"agent-{sanitizer}-{embedded}-{scans}"
        if executable.exists():
            return executable
        flags = ["-O1", "-g", "-pthread", "-Wall", "-Wextra", *SANITIZERS[sanitizer], "-I", str(root)]
        flags += ["-DTL_AGENT_EMBEDDED"] if embedded else []
        steps = [
            ["cc", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-D_DEFAULT_SOURCE", "-D__ANDROID__", *flags]
            + ["-U_FORTIFY_SOURCE", "-Dopen=test_open", "-Dpread=test_pread", f"-DTL_POOL_CANCEL_MS={CANCEL_MS}", "-DTL_POOL_STOP_MS=1000"]
            + ["-c", str(root / f"agent-{scans}.c"), "-o", f"{executable}.o"],
            ["c++", "-std=c++17", *flags, "-Wno-attributes", f"-DTL_POOL_LIMIT_MS={WAIT_LIMIT_MS}", "-I", str(templates)]
            + [str(HERE / "session_pool_host.cc"), f"{executable}.o", "-o", str(executable)],
        ]
        for command in steps:
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
            assert result.returncode == 0, result.stderr
        return executable

    return build


def _contents(start, nbytes):
    """The words of session_pool_host.cc's content()."""
    np = pytest.importorskip("numpy")
    x = np.arange(start // 8, (start + nbytes) // 8, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    return (x ^ (x >> np.uint64(29))).tobytes()


START, STRIDE, PIECES = 8192, 5 * 4096, [(128, 4096), (9000, 8192 + 128)]
RECORDS = 40


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    path = tmp_path_factory.mktemp("pool-file") / "records"
    path.write_bytes(_contents(0, START + RECORDS * STRIDE))
    return path


class Agent:
    """A Session on the fake DSP."""

    def __init__(self, executable, processes=1, *, sanitizer="", embedded=False, **variables):
        # ThreadSanitizer does not know the mappings of a kernel with more address bits to randomize.
        prefix = ["setarch", "-R"] if sanitizer == "thread" else []
        environment = dict(os.environ, **variables)
        self.proc = subprocess.Popen(
            [*prefix, str(executable), "0", str(processes)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
        )
        assert select.select([self.proc.stdout], [], [], 20)[0]
        self.port = int(re.fullmatch(rb"AGENT_READY port=(\d+)\n", self.proc.stdout.readline())[1])
        self.processes, self.embedded = processes, embedded
        self.session = self.connect()

    def connect(self):
        s = session.Session.__new__(session.Session)
        s.processes, s._domains, s._multiple_domains, s._capacities = self.processes, (3,) * self.processes, False, {}
        s._sock = socket.create_connection(("127.0.0.1", self.port), timeout=20)
        s._proc = SimpleNamespace(stdin=None, wait=lambda timeout=None: 0, poll=lambda: 0, kill=lambda: None)
        s._closed, s._holds_device, s._pools_built = False, False, True
        s._allocations, s._buffer_generations, s._pools = {}, {}, {}
        s._conn = SimpleNamespace(cleanup=lambda: None)
        s.kernels = [session.SessionKernel(s, i, name, params, []) for i, (name, _, params) in enumerate(KERNELS)]
        return s

    def pool(self, path, slots=8, process=0, pieces=PIECES, start=START, stride=STRIDE, records=RECORDS):
        p = self.session.pool(str(path), records, pieces, slots, process=process, start=start, stride=stride)
        out = self.session.buffer(128, [process])
        out.write(struct.pack("<4i", start // 4096, stride // 4096, pieces[0][0], pieces[1][0]), 32)
        return SimpleNamespace(pool=p, out=out, args=lambda *scalars: (p.control, *p.buffers, out, *scalars))

    def fault(self, p, kind, after=0, count=1 << 30, us=0):
        """Returns the number of reads so far, and how many ran at once since the last look."""
        self.session.kernels[1](p.out, kind, after, count, us)
        return struct.unpack("<2i", p.out.read(8, 8))

    def finish(self, status=0, timeout=20):
        """Hang up and wait for its exit, with any status if None."""
        with contextlib.suppress(Exception):
            self.session._sock.close()
        try:
            _, error = self.proc.communicate(timeout=timeout)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.communicate()
        error = error.decode()
        assert "Sanitizer" not in error and "runtime error:" not in error, error[:6000]
        assert status in (None, self.proc.returncode), error
        return error


@pytest.fixture(params=SANITIZERS)
def agent(built, request):
    if request.param == "thread" and not shutil.which("setarch"):
        pytest.skip("ThreadSanitizer needs setarch -R")
    opened = []

    def start(processes=1, *, embedded=False, scans=False, **variables):
        a = Agent(built(request.param, embedded, scans), processes, sanitizer=request.param, embedded=embedded, **variables)
        opened.append(a)
        return a

    yield start
    for a in opened:
        if a.proc.poll() is None:
            a.finish()


def _checked(p):
    """How many records the kernels looked at since the last time. All held the file's bytes."""
    wrong, checked = struct.unpack("<2i", p.out.read(8))
    assert wrong == 0
    p.out.write(bytes(8))
    return checked


@pytest.mark.parametrize("direct", [True, False])
def test_every_kind_of_call(agent, records, direct):
    a = agent(2, **({} if direct else {"TL_TEST_NO_DIRECT": "1"}))
    s, ask = a.session, a.session.kernels[0]
    p, q = a.pool(records), a.pool(records, slots=3, process=1)
    # /tmp may be a file system without O_DIRECT.
    assert not p.pool.direct or direct
    for seed in range(6):
        ask(*p.args(RANDOM, 8, 4, seed))
        assert _checked(p) >= 8
    s.run_sequence([Run(ask, p.args(RANDOM, 8, 3, 7)), Copy(p.out, p.out, 4, 0, 64), Run(ask, p.args(IN_ORDER, 100, 2, 8))])
    assert _checked(p) >= 108
    s.pipeline([(ask, 0, p.args(RANDOM, 5, 2, 9))], 6)
    assert _checked(p) >= 30
    s.pipeline([(ask, 0, p.args(RANDOM, 8, 4, 1)), (ask, 1, q.args(RANDOM, 3, 4, 2))], 5)
    assert _checked(p) >= 40 and _checked(q) >= 15
    got = s.pipeline([(ask, 0, p.args(BY_WORKER, 60, 4, 3)), (ask, 1, q.args(BY_WORKER, 60, 4, 4))], 4, dynamic=True)
    assert got.steps == 4 and not got.cancelled
    assert _checked(p) == 4 * 4 * 60 and _checked(q) == 4 * 4 * 60
    stats = p.pool.stats()
    assert stats.requests == 6 + 2 + 6 + 5 + 4 and stats.hits + stats.misses == 48 + 108 + 30 + 40 + 240
    assert stats.bytes_read % (9000 + 8192 + 128) == 0 and stats.wait_seconds > 0 and stats.prefetched == 0
    p.pool.clear()
    ask(*p.args(SAME_ID, 8, 4, 1))
    after = p.pool.stats()
    assert (
        after.requests == stats.requests + 1 and after.hits + after.misses == stats.hits + stats.misses + 8 and after.misses > stats.misses
    )
    p.pool.free()
    with pytest.raises(ValueError, match="no longer live"):
        p.pool.stats()
    s.pipeline([(ask, 1, q.args(RANDOM, 3, 1, 3))], 1)
    again = a.pool(records, slots=RECORDS)
    ask(*again.args(RANDOM, 200, 4, 3))
    assert _checked(again) >= 200


@pytest.mark.parametrize("slots", [1, 2, 5])
def test_lists_longer_than_the_pool(agent, records, slots):
    a = agent()
    p = a.pool(records, slots=slots)
    ask = a.session.kernels[0]
    for seed in range(8):  # releases by several workers at once can overtake each other
        ask(*p.args(IN_ORDER, 256, 1, seed))
        ask(*p.args(BY_WORKER, 256, 4, seed))
        assert _checked(p) == 5 * 256
    ask(*p.args(NO_WAIT, 256, 2, 3))  # nothing must be left of it
    ask(*p.args(RANDOM, 1, 4, 4))
    ask(*p.args(RANDOM, 0, 4, 4))
    _checked(p)


def test_hints(agent, records):
    a = agent()
    p = a.pool(records, slots=10)
    ask = a.session.kernels[0]
    for seed in range(4):
        a.session.pipeline([(ask, 0, p.args(PREFETCH, 9, 4, seed))], 10)
    assert _checked(p) >= 360
    assert p.pool.stats().prefetched > 0
    ask(*p.args(HINTS_ONLY, 200, 1, 5))
    ask(*p.args(HINTS_ONLY, 200, 1, 6))
    ask(*p.args(RANDOM, 10, 4, 6))
    assert _checked(p) >= 10


@pytest.mark.parametrize("slots", [1, 2, 5, 30])
@pytest.mark.parametrize("mode", [SCAN, SCAN_AND_HINT])
def test_scans(agent, records, mode, slots):
    """Requests that go through all records, ten at a time, by workers that share each."""
    a = agent(scans=True)
    p = a.pool(records, slots=slots)
    ask = a.session.kernels[0]
    a.fault(p, SLOW, us=300)  # slower than the kernel, as on a device

    def scan():
        before = p.pool.stats()
        a.session.pipeline([(ask, 0, p.args(mode, 10, 4, 0))], RECORDS // 10)
        assert _checked(p) == 4 * RECORDS
        after = p.pool.stats()
        assert after.hits + after.misses == before.hits + before.misses + RECORDS
        return after.hits - before.hits

    scan()
    again = scan()
    assert slots < 30 or mode == SCAN_AND_HINT or again >= slots - 10
    # Ordinary requests in between, also in the same call.
    for seed in range(4):
        ask(*p.args(IN_ORDER, 40, 1, seed))
        ask(*p.args(PREFETCH, 1, 4, seed))
        a.session.pipeline([(ask, 0, p.args(mode, 10, 4, 0)), (ask, 0, p.args(IN_ORDER, 5, 2, seed))], 4)
        ask(*p.args(NO_WAIT, 10, 2, seed))
        assert _checked(p) >= 40 + 1 + 4 * (4 * 10 + 5)
        scan()


def test_scans_fail_as_other_requests(agent, records):
    a = agent(scans=True)
    p = a.pool(records)
    ask = a.session.kernels[0]
    with pytest.raises(PoolError, match="more than the 8 slots at once and releases none"):
        ask(*p.args(SCAN_WITHOUT_RELEASES, 200, 4, 3))
    p.pool.clear()
    a.fault(p, EIO, after=6)
    with pytest.raises(PoolError, match="Input/output error"):
        ask(*p.args(SCAN, 40, 4, 0))
    a.fault(p, 0)
    p.out.write(bytes(8))
    ask(*p.args(SCAN, 40, 4, 0))
    assert _checked(p) == 160
    ask(*p.args(SCAN_WITHOUT_RELEASES, 8, 4, 3))
    assert _checked(p) >= 8


@pytest.mark.parametrize("span, parts", [(4 * pool.MIN_PART, 4), (12 * pool.MIN_PART - pool.PAGE, 12)])
def test_reads_continue_and_share_large_records(agent, tmp_path, span, parts):
    a = agent()
    path = tmp_path / "large"
    path.write_bytes(_contents(0, 6 * span))
    p = a.pool(path, slots=2, pieces=[(0, span // 2), (span // 2, span // 2)], start=0, stride=span, records=6)
    ask = a.session.kernels[0]
    a.fault(p, SLOW, us=20000)
    ask(*p.args(RANDOM, 1, 1, 1))
    # A direct pool first probes the file with a one-page read.
    assert a.fault(p, 0) == (parts + int(p.pool.direct), pool.READERS)
    a.fault(p, SHORT)
    ask(*p.args(RANDOM, 2, 4, 2))
    a.fault(p, INTERRUPTED, after=1, count=5)
    ask(*p.args(IN_ORDER, 8, 1, 3))
    a.fault(p, 0)
    assert _checked(p) >= 11


FAILURES = [
    (EIO, RANDOM, 8, r"reading record \d+ at byte \d+ of .*records failed: Input/output error"),
    (END, RANDOM, 8, r"reading record \d+ at byte \d+ of .*records failed: the file ends there"),
    (CACHE, RANDOM, 8, "cache maintenance failed"),
    (0, RANDOM, 200, "more than the 8 slots at once and releases none"),
    (0, TOO_MANY, 257, "more than 256 ids"),
    (0, WRONG_INDEX, 8, "that this call's last request does not have"),
    (0, NO_REQUEST, 8, "that this call's last request does not have"),
    (0, WRONG_RECORD, 8, f"asked for record {RECORDS}, the pool has {RECORDS}"),
]


@pytest.mark.parametrize("failure", FAILURES, ids=lambda f: f[3][:24])
def test_failures_end_the_call_with_their_cause(agent, records, failure):
    kind, mode, n, message = failure
    a = agent(2)
    s, ask = a.session, a.session.kernels[0]
    p, q = a.pool(records), a.pool(records, process=1)

    def fails(expected, call):
        p.pool.clear()
        a.fault(p, kind, after=1 if kind == CACHE else 2)
        start = time.monotonic()
        with pytest.raises(expected, match=message) as error:
            call()
        assert time.monotonic() - start < 10
        a.fault(p, 0)
        p.out.write(bytes(8))
        q.out.write(bytes(8))
        # Both go on as if nothing had happened.
        ask(*p.args(RANDOM, 8, 4, 5))
        assert _checked(p) >= 8
        return error.value

    bad = p.args(mode, n, 4, 3)
    fails(PoolError, lambda: ask(*bad))
    error = fails(SequenceError, lambda: s.run_sequence([Copy(p.out, p.out, 4, 0, 64), Run(ask, bad)]))
    assert error.failed_index == 1
    fails(PoolError, lambda: s.pipeline([(ask, 0, bad)], 3))
    fails(PoolError, lambda: s.pipeline([(ask, 0, bad), (ask, 1, q.args(NO_WAIT, 1, 1, 1))], 2))
    # A pipeline that would take minutes stops within a step.
    fails(PoolError, lambda: s.pipeline([(ask, 0, bad)], 100000, dynamic=True))


def test_a_buffer_that_is_no_pool(agent, records):
    a = agent()
    p = a.pool(records)
    ask = a.session.kernels[0]
    with pytest.raises(PoolError, match="something else than the control buffer"):
        ask(p.out, *p.pool.buffers, p.out, RANDOM, 1, 1, 1)
    ask(*p.args(RANDOM, 8, 4, 5))
    assert _checked(p) >= 8


def test_cancel(agent, records):
    a = agent()
    p = a.pool(records)
    s, ask = a.session, a.session.kernels[0]
    call = [(ask, 0, p.args(RANDOM, 8, 4, 5))]
    got = s.pipeline(call, 100000, dynamic=True, on_event=lambda e: e.step == 3)
    assert got.cancelled and got.stopped and got.steps < 1000
    assert _checked(p) >= 8 * got.steps  # a step that ran has its records
    # A step whose reads hang for longer than the grace.
    p.pool.clear()
    a.fault(p, SLOW, after=20, us=1200000)
    start = time.monotonic()
    with pytest.raises(PoolError, match="was cancelled, and a step still waited"):
        # By then some step waits for such a read.
        s.pipeline(call, 100000, dynamic=True, on_event=lambda e: time.sleep(0.3) or True)
    assert time.monotonic() - start < 8
    a.fault(p, 0)
    p.out.write(bytes(8))
    ask(*p.args(RANDOM, 8, 4, 5))
    assert _checked(p) >= 8


@pytest.mark.parametrize("delay", [0, 0.002, 0.01, 0.05, 0.2])
@pytest.mark.parametrize("dynamic", [False, True])
def test_disconnect(agent, records, dynamic, delay):
    a = agent()
    p = a.pool(records)
    s, ask = a.session, a.session.kernels[0]
    a.fault(p, SLOW, us=30000)
    timer = threading.Timer(delay, lambda: s._sock.shutdown(socket.SHUT_RDWR))
    start = time.monotonic()
    timer.start()
    steps = 100 if dynamic else 1
    with pytest.raises((RuntimeError, OSError)):
        while True:
            s.pipeline([(ask, 0, p.args(IN_ORDER, 256, 1, 5))], steps, dynamic=dynamic)
    timer.join()
    # The agent does not wait for a client that left. A dynamic call exits with
    # the status of a cut call or a clean one, depending on who saw it first.
    a.finish(status=None)
    assert time.monotonic() - start < 10


def test_a_read_that_does_not_end(agent, records):
    a = agent()
    p = a.pool(records)
    a.fault(p, SLOW, us=30000000)
    start = time.monotonic()
    with pytest.raises(PoolError, match="too long for a record, 0 of 4 ids"):
        a.session.kernels[0](*p.args(RANDOM, 4, 4, 1))
    with pytest.raises(RuntimeError, match="does not end"):
        p.pool.clear()
    assert a.session._closed
    # Its buffers stay until the process exits, which does not wait for it.
    error = a.finish(status=1)
    assert "a read of" in error and time.monotonic() - start < 20


def test_embedded_agent_serves_twice(agent, records):
    a = agent(embedded=True)
    for i in range(2):
        if i:
            a.session = a.connect()
        p, q = a.pool(records), a.pool(records, slots=2)
        for seed in range(5):
            a.session.kernels[0](*p.args(RANDOM, 8, 4, seed))
            a.session.kernels[0](*q.args(PREFETCH, 2, 4, seed))
        a.session.pipeline([(a.session.kernels[0], 0, p.args(RANDOM, 8, 4, 5))], 5, dynamic=True)
        assert _checked(p) >= 80 and _checked(q) >= 10
        if i == 0:
            a.session._sock.sendall(bytes([session._OP_CLOSE]))
            a.session._sock.close()
    a.finish()


def test_creation_errors(agent, records, tmp_path):
    a = agent(2)
    s = a.session
    good = dict(path=str(records), records=RECORDS, pieces=PIECES, slots=4, start=START, stride=STRIDE)
    small = tmp_path / "small"
    small.write_bytes(bytes(START + STRIDE))
    os.mkfifo(tmp_path / "pipe")
    for change, message in [
        (dict(path=str(tmp_path / "missing")), "cannot open .*missing on the device: No such file"),
        (dict(path=str(tmp_path)), "not a regular file"),
        (dict(path=str(tmp_path / "pipe")), "not a regular file"),
        (dict(path=str(small)), f"has {START + STRIDE} bytes, its {RECORDS} records need {START + 39 * STRIDE + 17320}"),
    ]:
        live = set(s._allocations)
        with pytest.raises(RuntimeError, match=message):
            s.pool(**{**good, **change})
        assert set(s._allocations) == live and not s._pools
    for change, message in [
        (dict(path=""), "path"),
        (dict(path="x" * 1024), "path"),
        (dict(records=0), "number of records"),
        (dict(slots=0), "number of slots"),
        (dict(slots=RECORDS + 1), "number of slots"),
        (dict(slots=2.5), "must be an integer"),
        (dict(process=2), "process"),
        (dict(start=100), "multiple of 4096"),
        (dict(stride=STRIDE + 128), "multiple of 4096"),
        (dict(stride=4096), "overlap"),
        (dict(pieces=[]), "1 to 8"),
        (dict(pieces=[(0, 100)]), "multiple of 128"),
        (dict(pieces=[(0, 128)] * 9), "1 to 8"),
        (dict(pieces=[(-1, 128)]), "offset of piece 0"),
        (dict(pieces=[5]), "pair"),
        (dict(pieces=[(0, 1 << 30)], records=8, stride=None), "less than 2 GiB"),
    ]:
        with pytest.raises(ValueError, match=message):
            s.pool(**{**good, **change})
    p = a.pool(records)
    for call in (
        lambda: p.pool.buffers[0].write(b"1"),
        lambda: p.pool.control.write(b"1"),
        lambda: p.pool.buffers[1].load(str(records), 0),
        lambda: p.pool.control.free(),
        lambda: s.run_sequence([Copy(p.out, p.pool.buffers[0], 128)]),
    ):
        with pytest.raises(ValueError, match="pool"):
            call()
    p.pool.buffers[0].read()
    p.pool.free()
    for _ in range(pool.MAX_POOLS):
        s.pool(**good)
    with pytest.raises(ValueError, match="at most 16 pools"):
        s.pool(**good)
    s._pools_built = False
    with pytest.raises(ValueError, match="no kernel of this session uses a pool"):
        s.pool(**good)
    s.close()
    with pytest.raises(ValueError, match="closed"):
        s.pool(**good)


def test_agent_refuses_malformed_pools(built, records):
    path = str(records).encode()

    def request(process=0, control=0, count=RECORDS, slots=4, pieces=1, start=0, stride=STRIDE, length=None, piece=(1, 0, 4096)):
        head = struct.pack(
            "<BiiIIIQQI", pool.OP_POOL, process, control, count, slots, pieces, start, stride, len(path) if length is None else length
        )
        return head + struct.pack("<iQQ", *piece) * pieces + path

    good = request()
    bad = [request(process=1), request(process=-1), request(control=1), request(control=7), request(count=0), request(slots=0)]
    bad += [request(slots=RECORDS + 1), request(slots=20), request(pieces=0), request(pieces=9), request(start=1), request(stride=128)]
    bad += [request(length=5000), request(piece=(0, 0, 4096)), request(piece=(1, 0, 100)), request(piece=(-1, 0, 4096)), good + good]
    bad += [struct.pack("<Bi", op, k) for op in (pool.OP_FREE, pool.OP_CLEAR, pool.OP_STATS) for k in (-1, 0, 16)]
    bad += [good + bytes([session._OP_FREE]) + struct.pack("<i", 1)]
    for wire in [good, *bad]:
        a = Agent(built("address"))
        a.session.buffer(128 * 80, [0])
        a.session.buffer(4096 * 10, [0])
        a.session._sock.sendall(wire)
        if wire.startswith(good):
            assert struct.unpack("<i", a.session._recv(12)[:4]) == (0,)
        if wire is not good:  # hangs up without another reply
            with contextlib.suppress(ConnectionResetError):
                assert a.session._sock.recv(1) == b""
        a.finish()


# ---- the kernels' side with its actual instructions ----------------------------------
@pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="set TL_HEXAGON_SIMULATOR_TEST=1 to run the simulator")
@pytest.mark.parametrize("arch, yields", [("v73", False), ("v79", False), ("v73", True)])
def test_kernel_side_on_the_simulator(arch, yields, tmp_path):
    tools = Path(os.environ["HEXAGON_TOOLS_ROOT"]) / "Tools/bin"
    root = Path(os.environ["HEXAGON_SDK_ROOT"])
    includes = [HERE.parents[2] / "src", root / "incs", root / "incs/stddef", root / f"rtos/qurt/compute{arch}/include/qurt"]
    executable = tmp_path / "pool"
    command = [tools / "hexagon-clang++", f"-m{arch}", "-O2", "-std=c++17", "-Wall", *(f"-I{path}" for path in includes)]
    if yields:
        command.append("-DTL_POOL_YIELD=1")
    result = subprocess.run(
        [*map(str, command), str(HERE / "session_pool_sim.cc"), "-o", str(executable)], capture_output=True, text=True, timeout=180
    )
    assert result.returncode == 0, result.stderr
    command = [str(tools / "hexagon-sim"), f"-m{arch}", "--simulated_returnval", str(executable)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0 and "passed" in result.stdout, result.stdout + result.stderr


# ---- sources and packages ----------------------------------------------------------
def test_sources_without_a_pool_have_no_trace_of_it():
    plans = fastrpc._plan([KernelParam("int32", [32])], [])
    for source, has in [("int k(int* a) { return tl_poolish(a); }", False), ("int k(int* a) { return tl_pool_wait(a, 0); }", True)]:
        for generate in (session.gen_agent, session.gen_dsp):
            assert ("tl_pool_" in generate("x", [("k", source, plans)]).replace(source, "")) == has


@pytest.mark.parametrize("call, scans", [("tl_pool_request", 0), ("tl_pool_request_scan", 1), ("tl_pool_prefetch_scan", 1)])
def test_only_scans_turn_on_their_policy(call, scans):
    plans = fastrpc._plan([KernelParam("int32", [32])], [])
    kernels = [("k", f"int k(int* a) {{ return {call}(a, a, 1) + tl_pool_wait(a, 0); }}", plans)]
    assert f"#define TL_POOL_SCANS {scans}\n" in session.gen_agent("x", kernels)
    assert ("tl_templates/hexagon/pool_scan.h" in session.gen_dsp("x", kernels)) == bool(scans)


def test_packaged_pool(built, tmp_path, records, monkeypatch):
    """A pool, batch and local view transfers share one agent and its latency vote."""
    skel = tmp_path / "libpool_skel.so"
    skel.write_bytes(b"skel")
    monkeypatch.setattr(build, "build_cmake_fastrpc", lambda *a, **kw: build.FastRPCArtifacts(dsp_skel=str(skel)))
    monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "android")
    sdk = SimpleNamespace(dsp_arch="v79")
    sdk.validate = lambda: sdk
    package, result = tmp_path / "package", tmp_path / "result"
    files = {"weights": FileSpec("/replaced", records.stat().st_size)}
    monkeypatch.setenv("TL_TEST_POOL_PM_QOS", "1")
    with OfflineSession.of_lowered([(*k, []) for k in KERNELS], sdk=sdk, worker_capacity=4, files=files, rpc_pm_qos=True) as s:
        with pytest.raises(ValueError, match="declare"):
            s.pool("/missing", 1, PIECES, 1)
        with pytest.raises(ValueError, match="records need"):
            s.pool("/replaced", RECORDS + 1, PIECES, 1, start=START, stride=STRIDE)
        p = s.pool("/replaced", RECORDS, PIECES, 4, start=START, stride=STRIDE)
        with pytest.raises(ValueError, match="pool"):
            s.view("bad", p.buffers[0])
        with pytest.raises(ValueError, match="offline"):
            p.stats()
        out = s.buffer(128)
        out.write(bytes(8))
        out.write(struct.pack("<4i", START // 4096, STRIDE // 4096, PIECES[0][0], PIECES[1][0]), 32)
        arguments = [p.control, *p.buffers, out, IN_ORDER, 20, 2, 9]
        items = [[(s.kernels[0], 0, arguments)]]
        s.pipeline_batch(items, call_limit_ms=5000)
        s.program("batch", lambda: s.pipeline_batch(items, call_limit_ms=5000))
        s.program("walk", lambda: s.kernels[0](*arguments))
        s.view("out", out)
        s.write_package(package)
        (tmp_path / client.WIRE_HEADER).write_text(client.gen_wire_header(s._iface, "android", "v79"))

    agent = built(embedded=True)
    host = Path(client.template_dir())
    objects = []
    for name in (*client.CLIENT_SOURCES["android"], client.TOOL_SOURCE):
        obj = tmp_path / (name + ".o")
        subprocess.run(["cc", "-std=gnu11", "-I", tmp_path, "-c", host / name, "-o", obj], check=True, timeout=60)
        objects.append(obj)
    tool = tmp_path / "client"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-pthread",
            "-I",
            agent.parent,
            "-I",
            host.parents[2],
            HERE / "session_pool_host.cc",
            f"{agent}.o",
            *objects,
            "-o",
            tool,
        ],
        check=True,
        timeout=60,
    )
    loaded = load_package(package)
    assert loaded.manifest["target"]["rpc_pm_qos"]
    assert loaded.programs["batch"].record["items"] == 1
    # A local write and read must not dispatch a pool free or clear.
    marker = tmp_path / "marker"
    marker.write_bytes(b"ok")
    args = [
        tool,
        package,
        "--file",
        f"weights={records}",
        "--run",
        "batch",
        "--reopen",
        "--write",
        f"out={marker}@16",
        "--run",
        "batch",
        "--run",
        "walk",
        "--read",
        f"out={result}",
    ]
    played = subprocess.run(args, capture_output=True, text=True, check=True, timeout=30)
    assert played.stdout.count("items=1 batch_ns=") == 2
    assert result.read_bytes()[16:18] == b"ok"
    wrong, count = struct.unpack_from("<2i", result.read_bytes())
    assert (wrong, count) == (0, 60)
    manifest = package / "manifest.json"
    data = json.loads(manifest.read_text())
    setup = next(r for r in data["setup"] if r["op"] == "pool")
    batch = next(r for r in data["setup"] if r["op"] == "batch")
    for entry, key, error in (
        (setup["pieces"][0], "offset", "differs from its request"),
        (batch, "items", "batch"),
        (data["programs"][0], "call_limit_ms", "batch"),
        (data["target"], "rpc_pm_qos", "rpc_pm_qos"),
    ):
        original = entry[key]
        entry[key] = original + 1
        manifest.write_text(json.dumps(data))
        entry[key] = original
        with pytest.raises(ValueError, match=error):
            load_package(package)
        failed = subprocess.run(args, capture_output=True, text=True, timeout=30)
        assert failed.returncode and error in failed.stderr
