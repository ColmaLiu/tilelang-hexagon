"""LFM2-MoE's W8A8 prefill with only some experts in memory, in hexagon-sim, bit
for bit against the prefill with every expert resident: its states, its
residual and the tokens that follow.

The harness is the gang simulator's: fibers for the workers, a stand-in for HMX,
and DMA that copies as late as its wait allows, or at once. The kernels' actual
pool.h talks to an agent made for the test. It answers late and only when a
slot is free, and fills a slot with other bytes as soon as nothing may read it,
so any read outside an expert's use changes the result. Its slots, like the
DSP's part of the control buffer, stay from call to call. What this cannot
show: caches, DMA hardware, and the agent's own code and policy, which
test_tilelang_hexagon_pool.py runs.
"""

import os

import pytest
import torch

from tilelang.hexagon.runtime import session as runtime
from test_tilelang_hexagon_llm_lfm2_moe_gang_sim import ROWS, SimSession, _check_emulation
from test_tilelang_hexagon_llm_lfm2_moe_gang_sim import _prefill_run, sim_session as sim_session
from test_tilelang_hexagon_llm_lfm2_moe_stages_sim import PERF, QURT

from engine.kernels.lfm import prefill_moe_w8a8 as moe_prefill
from engine.model.tiny import tiny_lfm2_moe_decode
from engine.weights import bundle
from engine.weights.q4 import build_tensors

pytestmark = pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1" or os.environ.get("HEXAGON_DSP_ARCH") != "v73",
    reason="requires the Hexagon SDK simulator and a v73 environment",
)

AGENT = """
uint64_t sim_time();
// The harness has its own gang barrier.
#define tl_gang_barrier unused_gang_barrier
#define tl_gang_ok unused_gang_ok
#include <tl_templates/hexagon/pool_scan.h>
#undef tl_gang_barrier
#undef tl_gang_ok
#include <stdlib.h>
struct Pool {
  uint32_t *control;
  uint32_t slots, records, count;
  struct { uint8_t *at; uint64_t offset; uint32_t bytes; } pieces[8];
  uint64_t start, stride;
  const char *path;
  uint8_t *flash;
};
// What the agent keeps between calls.
struct Agent {
  uint32_t ticket, ids[TL_POOL_MAX_IDS], n, next, base, released, limit;
  uint32_t hint, hint_ids[TL_POOL_MAX_IDS], hint_n, hint_next;
  uint32_t clock, generation, random;
  int32_t slot_of[TL_POOL_MAX_IDS], record[64];
  uint32_t used[64], pins[64], generations[64];
  uint32_t requests, scans, hits, misses, hinted, hinted_scans;
};
struct Server {
  Pool pool;
  Agent s;
  uint32_t *at(unsigned line) { return pool.control + 32 * line; }
  void fill(uint32_t slot) {
    for (uint32_t k = 0; k < pool.count; ++k)
      memset(pool.pieces[k].at + slot * pool.pieces[k].bytes, 0xff, pool.pieces[k].bytes);
  }
  void open(FILE *in) {
    FILE *file = fopen(pool.path, "rb");
    pool.flash = (uint8_t *)malloc((size_t)pool.records * pool.stride);
    assert(pool.slots <= 64 && file && pool.flash && !fseek(file, pool.start, SEEK_SET));
    assert(fread(pool.flash, pool.stride, pool.records, file) == pool.records);
    fclose(file);
    if (!fread(&s, sizeof s, 1, in)) {
      memset(&s, 0, sizeof s);
      pool.control[0] = TL_POOL_MAGIC, pool.control[1] = pool.slots, pool.control[2] = pool.records, pool.control[3] = pool.count;
      for (uint32_t k = 0; k < pool.count; ++k) {
        pool.control[TL_POOL_PIECES_WORD + 2 * k] = k;
        pool.control[TL_POOL_PIECES_WORD + 2 * k + 1] = pool.pieces[k].bytes;
      }
      for (uint32_t i = 0; i < pool.slots; ++i) s.record[i] = -1, fill(i);
    }
    ++at(TL_POOL_STATE)[2];
  }
  void close(FILE *out) {
    assert(!tl_gang::load(at(TL_POOL_FAILED)));
    release(s.n);
    fwrite(&s, sizeof s, 1, out);
  }
  void release(uint32_t count) {
    assert(count <= s.n);
    for (; s.released < count; ++s.released) {
      assert(s.released < s.next); // the kernel waits for each expert
      uint32_t slot = s.slot_of[s.released];
      assert(s.pins[slot]);
      if (!--s.pins[slot] && forget) s.record[slot] = -1, fill(slot);
    }
  }
  // The slot of a record, read into one that nothing uses. -1 when all are.
  int find(uint32_t id, uint32_t limit, uint32_t hint) {
    assert(id < pool.records);
    int slot = -1;
    for (uint32_t i = 0; i < pool.slots; ++i)
      if (s.record[i] == (int32_t)id) return i;
    for (uint32_t i = 0; i < limit; ++i)
      if (!s.pins[i] && !(hint && s.used[i] > hint) && (slot < 0 || s.used[i] < s.used[slot])) slot = i;
    if (slot < 0) return -1;
    for (uint32_t k = 0; k < pool.count; ++k)
      memcpy(pool.pieces[k].at + slot * pool.pieces[k].bytes, pool.flash + id * pool.stride + pool.pieces[k].offset, pool.pieces[k].bytes);
    s.record[slot] = id, s.generations[slot] = ++s.generation;
    return slot;
  }
  void step() {
    uint32_t asked = tl_gang::load(at(TL_POOL_REQUEST));
    if (asked != s.ticket) {
      release(s.n);
      tl_gang::load(at(TL_POOL_REQUEST_COUNT)), tl_gang::load(at(TL_POOL_REQUEST_IDS));
      s.ticket = asked, s.n = at(TL_POOL_REQUEST_COUNT)[0], s.base = at(TL_POOL_REQUEST_COUNT)[1];
      s.next = s.released = 0;
      memcpy(s.ids, at(TL_POOL_REQUEST_IDS), 4 * s.n);
      bool scan = at(TL_POOL_SCAN)[asked & 1] == asked;
      s.limit = scan && scan_slots ? scan_slots : pool.slots;
      ++s.requests, s.scans += scan;
      tl_gang::publish(at(TL_POOL_STATE), asked);
      return;
    }
    int32_t done = (int32_t)(tl_gang::load(at(TL_POOL_RELEASE)) - s.base);
    if (s.n && done > 0) release(done);
    s.random = s.random * 1664525 + 1013904223;
    if (s.random >> 30) return;
    uint32_t hint = tl_gang::load(at(TL_POOL_HINT));
    if (hint != s.hint) {
      s.hint = hint, s.hint_next = 0, s.hint_n = at(TL_POOL_HINT_COUNT)[0];
      memcpy(s.hint_ids, at(TL_POOL_HINT_IDS), 4 * s.hint_n);
      s.hinted_scans += at(TL_POOL_HINT_SCAN)[hint & 1] == hint;
      tl_gang::publish(at(TL_POOL_STATE) + 1, hint);
    }
    if (s.next < s.n) {
      uint32_t generation = s.generation;
      int slot = find(s.ids[s.next], s.limit, 0);
      if (slot < 0) return;
      ++(s.generation == generation ? s.hits : s.misses);
      s.used[slot] = ++s.clock, ++s.pins[slot], s.slot_of[s.next] = slot;
      uint32_t *reply = at(TL_POOL_REPLIES) + TL_POOL_REPLY_WORDS * s.next++;
      reply[1] = slot, reply[2] = s.generations[slot];
      tl_gang::publish(reply, s.ticket);
    } else if (s.hint_next < s.hint_n) {
      uint32_t generation = s.generation;
      if (find(s.hint_ids[s.hint_next], s.limit, s.clock) < 0) return;
      ++s.hint_next, s.hinted += s.generation != generation;
    }
  }
};
static Server *serving;
static Server servers[] = {SERVERS};
static uint64_t ticks;
uint64_t sim_time() {
  fiber_yield();
  return ticks += 192;
}
uint8_t *tl_pool_address(int k) { return serving->pool.pieces[k].at; }
void tl_pool_wrong_control() { assert(!"no pool"); }
"""
COUNTS = ("requests", "scans", "hits", "misses", "hinted", "hinted_scans")


class PoolSession(SimSession):
    """The gang simulator's Session with pools. A scan may take `scan_slots`
    of their slots (0: all), and with `forget` a released slot loses its
    record. The kernels' results must depend on neither."""

    pools = ()
    agent_headers = {"HAP_perf.h": PERF, "qurt.h": QURT}
    scan_slots = 0
    forget = True

    @property
    def agent(self):
        if not self.pools:
            return ""
        servers = []
        for pool in self.pools:
            pieces = ", ".join(f"{{b{buf.id}, {offset}, {nbytes}}}" for buf, (offset, nbytes) in zip(pool.buffers, pool.pieces))
            sizes = f"{pool.slots}, {pool.records}, {len(pool.pieces)}"
            place = f'{pool.start}ull, {pool.stride}ull, "{os.path.abspath(pool.path)}", nullptr'
            servers.append(f"{{{{(uint32_t *)b{pool.control.id}, {sizes}, {{{pieces}}}, {place}}}, {{}}}}")
        options = f"static const bool forget = {int(self.forget)};\nstatic const uint32_t scan_slots = {self.scan_slots};\n"
        return options + AGENT.replace("SERVERS", ", ".join(servers))

    @property
    def agent_starts(self):
        return "for (Server &s : servers) s.open(in);\n  on_yield = [] { serving->step(); };" if self.pools else ""

    @property
    def agent_ends(self):
        return "for (Server &s : servers) s.close(out);" if self.pools else ""

    def _agent_serves(self, process):
        at = [i for i, pool in enumerate(self.pools) if pool.process == process]
        return f"serving = &servers[{at[0]}];" if at else ""

    def counts(self) -> dict:
        """The agents' counters since the Session was made, over all pools."""
        n = len(self.agent_state) // len(self.pools)
        words = [
            torch.frombuffer(bytearray(self.agent_state[i * n :][:n]), dtype=torch.int32)[-len(COUNTS) :] for i in range(len(self.pools))
        ]
        return dict(zip(COUNTS, sum(words).tolist()))


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    c, w = tiny_lfm2_moe_decode()
    path = str(tmp_path_factory.mktemp("expert_pool_prefill") / "tiny.bundle")
    header = bundle.write(path, c.to_dict(), *build_tensors(c, w, expert_records=True))
    return c, path, sum(piece["nbytes"] for piece in header["records"]["pieces"].values())


@pytest.fixture
def pool_session(sim_session, monkeypatch):
    monkeypatch.setattr(runtime, "Session", PoolSession)


BATCHES, STEPS = 2 + 1 + 2, 3 + 2


def _second(d) -> tuple:
    """Another prompt, after the decode of the first: batches of 128 and 2 rows."""
    prompt = torch.randint(0, d.c.vocab, (ROWS + 3,), generator=torch.Generator().manual_seed(10)).tolist()
    d.reset()
    d.prefill(prompt[:-1])
    state = [d.conv_states(), *(t for k, v, _ in d.kv_positions(ROWS + 2) for t in (k, v))]
    ids, logits = d.run(prompt[-1:], ROWS + 2, 2, 1)
    d.counts = d.session.counts() if d.pools else None
    return ids, [*state, logits]


@pytest.fixture(scope="module")
def resident():
    return {}


def _check(records, resident, processes, slots, monkeypatch, **options) -> dict:
    """A run with a pool of `slots` against the resident one. Returns the agents' counters."""
    c, path, size = records
    if "run" not in resident:
        seen = _prefill_run(path, _second, processes=1)
        # What _second adds is one conv state, two caches a layer and the logits.
        _check_emulation(c, path, seen[1][: -2 * len(c.attention_layers) - 2])
        resident["run"] = seen
    for name, value in options.items():
        monkeypatch.setattr(SimSession if name == "eager" else PoolSession, name, value)
    counts = {}

    def second(d):
        got = _second(d)
        assert d.prefill_rows == ROWS and d.w8a8 and sum(pool.slots for pool in d.pools) == slots
        counts.update(d.counts)
        return got

    ids, tensors = _prefill_run(path, second, device_path=path, processes=processes, expert_pool=slots * size)
    want, want_tensors = resident["run"]
    assert ids == want
    for i, (a, b) in enumerate(zip(tensors, want_tensors, strict=True)):
        assert torch.isfinite(a).all() and torch.equal(a, b), i
    L = len(c.moe_layers)
    print(f"\n{processes} process(es), {slots} slots, {options}: {counts}")
    assert counts["scans"] == BATCHES * L and counts["requests"] == (BATCHES + STEPS) * L
    return counts


@pytest.mark.parametrize(("scan_slots", "eager"), [(1, False), (0, True)], ids=["one_slot-late_dma", "all_slots-early_dma"])
def test_fewest_slots(records, resident, pool_session, monkeypatch, scan_slots, eager):
    """The slots of one token's experts, and only one of them for the prefill."""
    counts = _check(records, resident, 1, records[0].moe.top_k, monkeypatch, scan_slots=scan_slots, eager=eager)
    assert counts["hits"] == 0


@pytest.mark.parametrize(("processes", "slots"), [(1, 9), (2, 18), (2, 24)])
def test_more_slots(records, resident, pool_session, monkeypatch, processes, slots):
    """With records that stay, on one process and on two."""
    counts = _check(records, resident, processes, slots, monkeypatch, forget=False)
    assert counts["hits"] > 0 and (slots < 24 or counts["misses"] == 24)


@pytest.mark.parametrize("processes", [1, 2])
def test_prefetch(records, resident, pool_session, monkeypatch, processes):
    """With the next layer's experts named before their routes are known."""
    make = moe_prefill.make_prefill
    monkeypatch.setattr(moe_prefill, "make_prefill", lambda *args, **options: make(*args, **options, prefetch=options["slots"] is not None))
    counts = _check(records, resident, processes, 15, monkeypatch, forget=False)
    assert 0 < counts["hinted_scans"] <= BATCHES * 3 and counts["hinted"] > 0


def test_an_early_release_shows(records, resident, pool_session, monkeypatch):
    """The harness notices a slot that is given back while workers still read it."""
    from tilelang.hexagon import language as T

    from engine.kernels.common import moe_prefill as common

    wait = common.wait_expert

    @T.macro
    def wait_and_release(bf, pool):
        wait(bf, pool)
        if bf.worker == 0:
            T.evaluate(T.call_extern("int32", "tl_pool_release", pool.control.access_ptr("rw"), pool.order[0]))

    monkeypatch.setattr(common, "wait_expert", wait_and_release)
    with pytest.raises(AssertionError):
        _check(records, resident, 1, records[0].moe.top_k, monkeypatch)
