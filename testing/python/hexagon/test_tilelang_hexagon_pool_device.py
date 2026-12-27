"""Kernels that load records of a file through a pool, on a device.

Offline, the kernels are built for the configured DSP. On a device, a file of
known contents is pushed first (256 MiB) and every byte of each record that a
kernel gets is compared, half of them by loads and half after a DMA to VTCM.

Device tests need TL_HEXAGON_DEVICE_TEST=1. The benchmark also needs
TL_HEXAGON_HEAVY_TEST=1. It pushes a file of 512 MiB unless
TL_HEXAGON_POOL_FILE names a file of at least that size on the device.
"""

import os
import re
import shlex
import time

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import session
from tilelang.hexagon.runtime.pool import _CONTROL_LINES, MAX_IDS
from tilelang.hexagon.runtime.session import PoolError, Run, SequenceError
from session_test_utils import HEAVY, build_offline, dma_step

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a Hexagon device")

KIB = 1024
STRIDE, RECORDS, START = 1024 * KIB, 256, 8 * KIB
# The first piece starts inside a page. Between the pieces are 192 bytes of no interest.
HEAD, BODY = (320, 64 * KIB), (320 + 64 * KIB + 192, 896 * KIB)
CHUNK, WORKERS, ROWS = 32 * KIB, 4, 8
CONTROL = 32 * _CONTROL_LINES

HELPERS = """
#ifndef POOL_TEST_HELPERS  // each kernel of a session brings them
#define POOL_TEST_HELPERS
#include <HAP_perf.h>
#include <stdint.h>
// Words that differ from the file's, whose word i is i * 0x9e3779b1.
static __attribute__((noinline, unused)) int32_t pool_test_wrong(const void *data, int32_t words, int32_t first) {
  const uint32_t *p = (const uint32_t *)data;
  uint32_t value = (uint32_t)first * 0x9e3779b1u;
  int32_t wrong = 0;
  for (int32_t i = 0; i < words; ++i, value += 0x9e3779b1u) wrong += p[i] != value;
  return wrong;
}
static __attribute__((noinline, unused)) int32_t pool_test_ask(void *control, const int32_t *ids, int32_t row, int32_t n, int32_t hint) {
  ids += (row & 7) * 256;
  if (hint) tl_pool_prefetch(control, ids, n);
  return hint < 2 ? tl_pool_request(control, ids, n) : 0;
}
// Timer ticks of n requests with one id each, or of one request with n ids.
static __attribute__((noinline, unused)) int32_t pool_test_time(void *control, const int32_t *ids, int32_t n, int32_t together, int32_t *ticks) {
  const uint64_t start = HAP_perf_get_qtimer_count();
  uint64_t before = start;
  if (together) tl_pool_request(control, ids, n);
  for (int32_t i = 0; i < n; ++i) {
    if (!together) tl_pool_request(control, ids + i, 1);
    tl_pool_wait(control, together ? i : 0);
    tl_pool_release(control, together ? i : 0);
    const uint64_t now = HAP_perf_get_qtimer_count();
    ticks[i] = (int32_t)(now - before);
    before = now;
  }
  return (int32_t)(before - start);
}
#endif
"""


def _walk(slots, group):
    """The kernel that reads row ``step`` of ``ids``. With a ``group`` it
    releases that many ids at a time, so the list can be longer than the pool."""
    pieces = [(HEAD[0], HEAD[1] // CHUNK), (BODY[0], BODY[1] // CHUNK)]

    @T.prim_func
    def walk(
        control: T.Tensor((CONTROL + 2 * slots,), "int32"),
        head: T.Tensor((slots, HEAD[1] // 4), "int32"),
        body: T.Tensor((slots, BODY[1] // 4), "int32"),
        ids: T.Tensor((ROWS, MAX_IDS), "int32"),
        out: T.Tensor((WORKERS, 32), "int32"),
        n: T.int32,
        hint: T.int32,
        step: T.int32,
    ):
        with T.Kernel(WORKERS, num_workers=WORKERS, cooperative=True) as w:
            T.import_source(HELPERS)
            tile = T.alloc_shared((CHUNK // 4,), "int32")
            if w == 0:
                T.evaluate(T.call_extern("int32", "tl_sched_emit", 1, step))
                T.evaluate(T.call_extern("int32", "pool_test_ask", control.access_ptr("rw"), ids.access_ptr("r"), step, n, hint))
            T.sync_grid()
            for i in T.serial(MAX_IDS):
                if i < n and hint < 2:
                    got = T.call_extern("int32", "tl_pool_wait", control.access_ptr("rw"), i)
                    slot = T.max(0, T.min(got, slots - 1))  # DMA needs a proof that it stays inside
                    first = START // 4 + ids[step % ROWS, i] * (STRIDE // 4)
                    for source, (offset, chunks) in zip((head, body), pieces):
                        for c in T.serial(chunks):
                            at = c * (CHUNK // 4)
                            if (c + i) % WORKERS == w:
                                T.dma_copy(source[slot, at : at + CHUNK // 4], tile)
                            T.dma_wait()
                            if (c + i) % WORKERS == w:
                                out[w, 0] += T.call_extern(
                                    "int32", "pool_test_wrong", tile.access_ptr("r"), CHUNK // 4, first + offset // 4 + at
                                )
                            if (c + i) % WORKERS == (w + 1) % WORKERS:
                                out[w, 1] += T.call_extern(
                                    "int32", "pool_test_wrong", T.address_of(source[slot, at]), CHUNK // 4, first + offset // 4 + at
                                )
                    out[w, 2] += 1
                if group and i % max(group, 1) == max(group, 1) - 1:
                    T.sync_grid()
                    if w == 0 and i < n:
                        T.evaluate(T.call_extern("int32", "tl_pool_release", control.access_ptr("rw"), i))
                    T.sync_grid()

    return walk.with_attr("global_symbol", f"walk_{slots}_{group}")


@T.prim_func
def timed(
    control: T.Tensor((CONTROL,), "int32"),
    ids: T.Tensor((MAX_IDS,), "int32"),
    ticks: T.Tensor((MAX_IDS,), "int32"),
    total: T.Tensor((32,), "int32"),
    n: T.int32,
    together: T.int32,
):
    with T.Kernel(1):
        T.import_source(HELPERS)
        total[0] = T.call_extern(
            "int32", "pool_test_time", control.access_ptr("rw"), ids.access_ptr("r"), n, together, ticks.access_ptr("w")
        )


KERNELS = [(_walk(12, 0), [4]), (_walk(12, 4), [4]), (_walk(1, 1), [4]), (dma_step, [1])]


def test_pool_kernels_offline(tmp_path):
    lowered = session.lower_kernels([*KERNELS, (timed, [2, 3])])
    walk = lowered[0][1].split("tl_sched_emit(1")[1]
    # Its accesses share the result of one call.
    assert re.findall(r".*\btl_pool_wait\(", walk) == ["          int32_t got = tl_pool_wait("], walk
    build_offline(tmp_path, lowered)


# ---- on a device -------------------------------------------------------------------
def _write_file(path, nbytes):
    words = 1 << 22
    with open(path, "wb") as f:
        for first in range(0, nbytes // 4, words):
            n = min(words, nbytes // 4 - first)
            f.write((np.arange(first, first + n, dtype=np.uint32) * np.uint32(0x9E3779B1)).tobytes())


@pytest.fixture(scope="module")
def device(tmp_path_factory):
    """A Session of two processes, and the file."""
    local = tmp_path_factory.mktemp("pool") / "records"
    _write_file(local, START + RECORDS * STRIDE)
    with session.Session(KERNELS, processes=2) as s:
        s.records = s._conn.push(str(local), "pool_records")
        local.unlink()
        try:
            yield s
        finally:
            s._conn.shell(f"rm -f {shlex.quote(s.records)}")


class _Pool:
    def __init__(self, s, process=0, slots=12, path=None, records=RECORDS):
        self.s, self.slots, self.process = s, slots, process
        self.pool = s.pool(path or s.records, records, [HEAD, BODY], slots, process=process, start=START, stride=STRIDE)
        self.ids, self.out = s.buffer(4 * ROWS * MAX_IDS, [process]), s.buffer(128 * WORKERS, [process])
        self.random = np.random.default_rng(slots + process)

    def rows(self, limit=RECORDS):
        ids = self.random.integers(0, limit, (ROWS, MAX_IDS), dtype=np.int32)
        self.ids.write(ids.tobytes())
        return ids

    def args(self, n, hint, step):
        return [self.pool.control, *self.pool.buffers, self.ids, self.out, n, hint, step]

    def check(self, ids):
        """Every byte was right, and each worker saw ``ids`` records."""
        out = np.frombuffer(self.out.read(), dtype=np.int32).reshape(WORKERS, 32)
        self.out.write(bytes(self.out.nbytes))
        np.testing.assert_array_equal(out[:, :3], [[0, 0, ids]] * WORKERS)

    def free(self):
        self.pool.free()
        self.ids.free()
        self.out.free()


@pytest.fixture
def pool_of(device):
    made = []

    def make(*args, **kwargs):
        made.append(_Pool(device, *args, **kwargs))
        return made[-1]

    yield make
    if not device._closed:
        for p in made:
            p.free()


@DEVICE
def test_every_kind_of_call_device(device, pool_of):
    s = device
    p, q = pool_of(), pool_of(process=1)
    walk, longer = s.kernels[:2]
    for round in range(4):
        p.rows(RECORDS if round % 2 else 20)
        for step in range(ROWS):
            walk(*p.args(12, 0, step))
        p.check(12 * ROWS)
    s.run_sequence([Run(walk, p.args(12, 0, 3)), Run(longer, p.args(40, 0, 4))])
    p.check(52)
    p.rows(30), q.rows(30)
    s.pipeline([(walk, 0, p.args(12, 0, s.STEP))], 24)
    p.check(12 * 24)
    s.pipeline([(walk, 0, p.args(12, 0, s.STEP)), (longer, 1, q.args(30, 0, s.STEP))], 8)
    p.check(12 * 8), q.check(30 * 8)
    got = s.pipeline([(longer, 0, p.args(30, 0, s.STEP)), (walk, 1, q.args(12, 0, s.STEP))], 8, dynamic=True)
    assert got.steps == 8
    p.check(30 * 8), q.check(12 * 8)
    print(f"reads past the page cache: {p.pool.direct}. {p.pool.stats()}")


@DEVICE
def test_long_lists_and_the_smallest_pool_device(device, pool_of):
    p, one = pool_of(), pool_of(slots=1)
    p.rows(), one.rows()
    device.kernels[1](*p.args(256, 0, 0))
    p.check(256)
    device.kernels[2](*one.args(256, 0, 1))
    one.check(256)


@DEVICE
def test_hints_device(device, pool_of):
    p = pool_of()
    p.rows()
    walk = device.kernels[0]
    for step in range(ROWS):
        walk(*p.args(12, 2, step))  # only the hint, whose reads may end after the call
        walk(*p.args(12, 1, step))
    device.pipeline([(walk, 0, p.args(12, 1, device.STEP))], 16)
    p.check(12 * (ROWS + 16))
    assert p.pool.stats().prefetched > 0


@DEVICE
def test_streamed_buffers_beside_a_pool_device(device, pool_of):
    s, p = device, pool_of()
    p.rows()
    source, out = s.buffer(4096 * 4, [0], streamed=True), s.buffer(4096 * 4, [0], streamed=True, writable=True)
    try:
        for value in (3, 5):
            source.write(np.full(4096, value, dtype=np.float32).tobytes())
            s.pipeline([(s.kernels[0], 0, p.args(12, 0, s.STEP)), (s.kernels[3], 0, [source, out])], 16)
            p.check(12 * 16)
            np.testing.assert_array_equal(np.frombuffer(out.read(), dtype=np.float32), value + 1)
    finally:
        source.free()
        out.free()


@DEVICE
def test_errors_and_cancel_device(device, pool_of):
    s = device
    walk = s.kernels[0]
    copy = s.records + "_copy"
    run = s._conn.shell
    quoted = shlex.quote(copy)
    try:
        with pytest.raises(RuntimeError, match="cannot open"):
            pool_of(path=copy + "_missing")
        size = START + 32 * STRIDE
        assert run(f"dd if={shlex.quote(s.records)} of={quoted} bs=4096 count={size // 4096}")[0] == 0
        with pytest.raises(RuntimeError, match="records need"):
            pool_of(path=copy, records=64)
        p = pool_of(path=copy, records=32)
        p.rows(32)
        # Half of the file goes away.
        assert run(f"truncate -s {size // 2} {quoted}")[0] == 0
        ids = np.arange(ROWS * MAX_IDS, dtype=np.int32) % 12 + 20
        p.ids.write(ids.tobytes())
        for call, error in [
            (lambda: walk(*p.args(12, 0, 0)), PoolError),
            (lambda: s.run_sequence([Run(walk, p.args(12, 0, 0))]), SequenceError),
            (lambda: s.pipeline([(walk, 0, p.args(12, 0, s.STEP))], 4), PoolError),
            (lambda: s.pipeline([(walk, 0, p.args(12, 0, s.STEP))], 100000, dynamic=True), PoolError),
        ]:
            start = time.monotonic()
            with pytest.raises(error, match="the file ends there"):
                call()
            assert time.monotonic() - start < 10
        p.out.write(bytes(p.out.nbytes))
        # The records that are left still load, also when the file has no name any more.
        assert run(f"rm {quoted}")[0] == 0
        p.rows(12)
        walk(*p.args(12, 0, 0))
        p.check(12)
        # More ids than slots and no release. The wait must time out.
        p.rows(15)
        ids = np.arange(ROWS * MAX_IDS, dtype=np.int32) % 14
        p.ids.write(ids.tobytes())
        with pytest.raises(PoolError, match="more than the 12 slots at once"):
            walk(*p.args(14, 0, 0))
        with pytest.raises(PoolError, match="something else than the control buffer"):
            _wrong_control(s, p)
        p.out.write(bytes(p.out.nbytes))
        p.rows(12)
        got = s.pipeline([(walk, 0, p.args(12, 0, s.STEP))], 100000, dynamic=True, on_event=lambda e: e.step == 20)
        assert got.cancelled and got.steps < 10000
        p.check(12 * got.steps)
    finally:
        run(f"rm -f {quoted}")


def _wrong_control(s, p):
    control = s.buffer(p.pool.control.nbytes, [0])
    try:
        s.kernels[0](control, *p.args(1, 0, 0)[1:])
    finally:
        control.free()


@DEVICE
@HEAVY
def test_pool_latency_device(tmp_path):
    nbytes = 512 << 20
    with session.Session([(timed, [2, 3])]) as s:
        path = os.environ.get("TL_HEXAGON_POOL_FILE")
        pushed = None
        if not path:
            _write_file(tmp_path / "large", nbytes)
            path = pushed = s._conn.push(str(tmp_path / "large"), "pool_benchmark")
            (tmp_path / "large").unlink()
        try:
            ids, ticks, total = s.buffer(1024), s.buffer(1024), s.buffer(128)
            for size in (640 * 4096, 1280 * 4096):  # 2.6 and 5.2 MB
                records = nbytes // size
                pool = s.pool(path, records, [(0, size)], 16)

                # The timing kernel has no cooperative checkpoints. Keep
                # samples on v73 within its per-dispatch polling budget.
                batch = 4 if s._dsp_arch == "v73" else 80

                def sample(chosen, together, pool=pool):
                    ids.write(np.asarray(chosen, dtype=np.int32).tobytes())
                    s.kernels[0](pool.control, ids, ticks, total, len(chosen), together)
                    each = np.frombuffer(ticks.read(4 * len(chosen)), dtype=np.int32) / 19.2
                    return each, np.frombuffer(total.read(4), dtype=np.int32)[0] / 19.2e6

                def measure(chosen, together, sample=sample, batch=batch):
                    if batch == 80:
                        return sample(chosen, together)
                    runs = [sample(chosen[i : i + batch], together) for i in range(0, len(chosen), batch)]
                    return np.concatenate([x for x, _ in runs]), sum(seconds for _, seconds in runs)

                order = np.random.default_rng(0).permutation(records)[:80]
                misses, _ = measure(order, 0)
                hits, _ = measure(np.tile(order[-8:], 32), 0)
                _, seconds = measure(np.random.default_rng(1).permutation(records)[:80], 1)
                (hit, slow_hit), (miss, slow_miss) = (np.percentile(x, [50, 95]) for x in (hits, misses))
                rate = 80 * size / seconds / 1e9
                print(
                    f"{size / 1e6:.1f} MB direct={pool.direct}: hit us median={hit:.2f} p95={slow_hit:.2f}, "
                    f"miss us median={miss:.0f} p95={slow_miss:.0f}, list of {batch} GB/s={rate:.2f}, {pool.stats()}",
                    flush=True,
                )
                pool.free()
        finally:
            if pushed:
                s._conn.shell(f"rm -f {shlex.quote(pushed)}")
