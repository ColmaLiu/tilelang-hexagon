"""LFM2-MoE's Decoder with its kernels in the SDK's instruction simulator:
the planner's stages and buffers, each stage's bound arguments and the
Decoder's pipeline calls, unchanged, against the host decode reference.

The fake Session keeps its buffers in host memory. A pipeline call runs the
stage kernels' generated code in hexagon-sim on one array per allocation,
each argument a view of its array as the binding gave it, with the harness
of test_tilelang_hexagon_llm_lfm2_moe_decode_sim.py: four standalone HVX
threads and a barrier for QuRT, and DMA copies at the first wait that
retires them.
"""

import os
import struct
import subprocess

import pytest

from tilelang.hexagon.runtime import session as runtime
from test_tilelang_hexagon_llm_lfm2_moe_decode import ROOT
from test_tilelang_hexagon_llm_lfm2_moe_decode_sim import CTYPES, DMA, VTCM, WORKERS
from test_tilelang_hexagon_llm_lfm2_moe_stages import PROMPT, STEPS, HostSession, check_device_run, moe_bundle as moe_bundle
from test_tilelang_hexagon_llm_lfm_decode_sim import _tool

from engine.runtime.decoder import Decoder

pytestmark = pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")


# What pool.h needs of the DSP's headers. A poll moves the time by 10 us and
# lets the agent's part go on. Threads share their cache here, so nothing is
# to be invalidated.
PERF = """
#pragma once
#include <stdint.h>
uint64_t sim_time();
static inline uint64_t HAP_perf_get_qtimer_count() { return sim_time(); }
"""
QURT = """
#pragma once
#include <stdint.h>
typedef uintptr_t qurt_addr_t;
typedef uint32_t qurt_size_t;
enum { QURT_EOK = 0, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE, QURT_TIMER_MIN_DURATION = 100 };
static inline void qurt_sleep(uint64_t) {}
static inline int qurt_mem_cache_clean(qurt_addr_t, qurt_size_t, int, int) { return QURT_EOK; }
"""

# The agent's part of a record pool, behind the kernels' actual pool.h. One
# poll answers one id, every other request from its last id on, so that
# workers do wait, for either of their experts. A new record replaces the least
# recently requested one.
POOL_AGENT = """
struct SimPool {
  uint32_t *control;
  uint32_t slots, records, count;
  struct { uint8_t *at; uint64_t offset; uint32_t bytes; } pieces[8];
  const char *path;
  uint64_t start, stride;
  uint8_t *flash;  // the records, read here: a worker thread cannot use stdio
  uint32_t ids[TL_POOL_MAX_IDS], n, next, ticket, generation;
  int32_t record[1024];
  uint32_t used[1024];
  uint64_t stats[6];
  uint32_t *at(unsigned line) { return control + 32 * line; }
  void open() {
    FILE *file = fopen(path, "rb");
    flash = (uint8_t *)malloc((size_t)records * stride);
    assert(slots <= 1024 && file && flash && !fseek(file, start, SEEK_SET) && fread(flash, stride, records, file) == records);
    fclose(file);
    memset(control, 0, 128 * TL_POOL_CLEAN + 8 * slots);
    control[0] = TL_POOL_MAGIC, control[1] = slots, control[2] = records, control[3] = count;
    for (uint32_t k = 0; k < count; ++k) {
      memset(pieces[k].at, 0xff, (size_t)slots * pieces[k].bytes);
      control[TL_POOL_PIECES_WORD + 2 * k] = k;
      control[TL_POOL_PIECES_WORD + 2 * k + 1] = pieces[k].bytes;
    }
    for (uint32_t s = 0; s < slots; ++s) record[s] = -1;
    at(TL_POOL_STATE)[2] = 1;
  }
  void read(uint32_t id, uint32_t slot) {
    for (uint32_t k = 0; k < count; ++k) {
      memcpy(pieces[k].at + slot * pieces[k].bytes, flash + id * stride + pieces[k].offset, pieces[k].bytes);
      stats[4] += pieces[k].bytes;
    }
  }
  void step(bool broken) {
    uint32_t asked = tl_gang::load(at(TL_POOL_REQUEST));
    if (asked != ticket) {
      assert(next == n);  // the kernels wait for each id
      ticket = asked, next = 0, n = tl_gang::load(at(TL_POOL_REQUEST_COUNT));
      tl_gang::load(at(TL_POOL_REQUEST_IDS));
      assert(n <= 32 && n <= slots);
      memcpy(ids, at(TL_POOL_REQUEST_IDS), 4 * n);
      ++stats[0];
      tl_gang::publish(at(TL_POOL_STATE), ticket);
    } else if (next < n) {
      uint32_t i = ticket % 2 ? n - 1 - next : next;
      ++next;
      assert(ids[i] < records);
      uint32_t slot = slots, oldest = ticket;
      for (uint32_t s = 0; s < slots; ++s)
        if (record[s] == (int32_t)ids[i]) slot = s;
      bool ok = true, hit = slot < slots;
      if (!hit) {
        // Keep the slots of this request, also of ids not answered yet.
        for (uint32_t s = 0; s < slots; ++s) {
          bool wanted = false;
          for (uint32_t j = 0; j < n; ++j) wanted |= record[s] == (int32_t)ids[j];
          if (!wanted && used[s] < oldest) oldest = used[s], slot = s;
        }
        assert(slot < slots);
        ok = !broken;
        if (ok) read(ids[i], slot);
        record[slot] = ok ? ids[i] : -1;
        ++generation;
      }
      ++stats[hit ? 1 : 2];
      used[slot] = ticket;
      generations[slot] = hit ? generations[slot] : generation;
      uint32_t *reply = at(TL_POOL_REPLIES) + TL_POOL_REPLY_WORDS * i;
      reply[1] = slot, reply[2] = ok ? generations[slot] : 0;
      tl_gang::publish(reply, ticket);
    }
  }
  uint32_t generations[1024];
};
"""
POOL_CLOCK = """
static uint32_t sim_busy;
static bool sim_broken;
static uint64_t sim_ticks;
uint64_t sim_time() {
  uint64_t now;
  if (__atomic_load_n(&sim_busy, __ATOMIC_RELAXED) || __atomic_exchange_n(&sim_busy, 1u, __ATOMIC_ACQUIRE)) return __atomic_load_n(&sim_ticks, __ATOMIC_RELAXED);
  for (auto &pool : sim_pools) pool.step(sim_broken);
  __atomic_store_n(&sim_ticks, now = sim_ticks + 192, __ATOMIC_RELAXED);
  // Not a store: the simulator can lose one between another thread's locked load and store.
  __atomic_exchange_n(&sim_busy, 0u, __ATOMIC_ACQ_REL);
  return now;
}
// Of the one process whose kernel runs.
static SimPool *sim_running;
uint8_t *tl_pool_address(int k) { return sim_running->pieces[k].at; }
void tl_pool_wrong_control() { assert(!"no pool"); }
"""


POOL_RESULTS = """for (auto &pool : sim_pools) {
    pool.stats[5] = pool.at(TL_POOL_WAITED)[0];
    uint64_t failed = pool.at(TL_POOL_FAILED)[0];
    fwrite(pool.stats, sizeof pool.stats, 1, out);
    fwrite(&failed, sizeof failed, 1, out);
  }"""


class SimSession(HostSession):
    """HostSession's buffers, with pipeline calls run in hexagon-sim. A pool
    starts every call empty."""

    workdir = None  # set by the test
    pools = ()
    broken = False  # whether the pools' reads fail

    def __init__(self, kernels, *, processes, domains, streamed_budget=0):
        super().__init__(kernels, processes=processes, domains=domains, streamed_budget=streamed_budget)
        self.sources = [src for _, src, _, _ in kernels]
        self.loaded = set()  # read-only: loaded from the bundle
        self.programs = {}

    def _load(self, bid, offset, nbytes, path, start):
        self.loaded.add(bid)
        return super()._load(bid, offset, nbytes, path, start)

    def _program(self, calls):
        """Build, once per binding, the executable that runs `calls` a step
        after another: argv[1] holds the steps, the first step, each call's
        pos0 and n_forced, then every allocation's bytes; argv[2] gets the
        bytes of the allocations the kernels may write."""
        key = tuple(
            (kernel.index, process, tuple((a.id, a.offset) for a in args if isinstance(a, runtime.DeviceBuffer)))
            for kernel, process, args in calls
        )
        if key in self.programs:
            return self.programs[key]
        work = self.workdir / f"program{len(self.programs)}"
        headers = work / "tl_templates/hexagon"
        headers.mkdir(parents=True)
        for name, text in (("worker", ""), ("vtcm", VTCM), ("dma", DMA), ("cooperative", WORKERS)):
            (headers / f"{name}.h").write_text(text)
        (work / "HAP_perf.h").write_text(PERF)
        (work / "qurt.h").write_text(QURT)
        pools = ["#include <tl_templates/hexagon/pool.h>", POOL_AGENT, "static SimPool sim_pools[] = {"] if self.pools else []
        for pool in self.pools:
            pieces = ", ".join(f"{{b{buf.id}, {offset}, {nbytes}}}" for buf, (offset, nbytes) in zip(pool.buffers, pool.pieces))
            place = f'"{os.path.abspath(pool.path)}", {pool.start}ull, {pool.stride}ull'
            pools.append(f"{{(uint32_t *)b{pool.control.id}, {pool.slots}, {pool.records}, {len(pool.pieces)}, {{{pieces}}}, {place}}},")
        if pools:
            pools += ["};", POOL_CLOCK]
        kernels = sorted({kernel.index for kernel, _, _ in calls})
        includes = []
        for k in kernels:
            (work / f"kernel{k}.cc").write_text(self.sources[k])
            includes.append(f'#define {self.kernels[k].name} stage{k}\n#include "kernel{k}.cc"\n#undef {self.kernels[k].name}')
        bids = sorted(self._allocations)
        decls = [f"alignas(2048) static uint8_t b{b}[{self._allocations[b].nbytes}];" for b in bids]
        reads = [f"if (!fread(b{b}, sizeof b{b}, 1, in)) return 2;" for b in bids]
        written = [b for b in bids if b not in self.loaded]
        writes = [f"fwrite(b{b}, 1, sizeof b{b}, out);" for b in written]
        body = []
        for i, (kernel, process, args) in enumerate(calls):
            for k, pool in enumerate(self.pools):
                if pool.process == process:
                    body.append(f"sim_running = &sim_pools[{k}];")
            params = []
            for param, arg in zip(kernel.params[:-3], args[:-3], strict=True):
                # Qwen3's stages take their layer count too.
                params.append(str(arg) if isinstance(arg, int) else f"({CTYPES[str(param.dtype)]}*)(b{arg.id} + {arg.offset})")
            body.append(f"if (stage{kernel.index}({', '.join(params)}, head[2 + 2 * {i}], head[3 + 2 * {i}], head[1] + s)) return 3;")
        (work / "sim.cc").write_text(f"""
#include <assert.h>
#include <hexagon_standalone.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
{chr(10).join(decls)}
{chr(10).join(pools)}
{chr(10).join(includes)}
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  int32_t head[{2 + 2 * len(calls)}];
  if (!in || !out || !fread(head, sizeof head, 1, in)) return 1;
  {chr(10).join(reads)}
  if (fgetc(in) != EOF) return 2;
  {"sim_broken = argc > 3; for (auto &pool : sim_pools) pool.open();" if self.pools else ""}
  for (int s = 0; s < head[0]; ++s) {{
    {chr(10).join(body)}
  }}
  {chr(10).join(writes)}
  {POOL_RESULTS if self.pools else ""}
  return fclose(out);
}}
""")
        flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-fno-exceptions"]
        flags += ["-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
        arch = os.environ.get("HEXAGON_DSP_ARCH", "v79")
        exe = work / "sim"
        subprocess.run(
            [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", work, "-I", ROOT / "src", work / "sim.cc", "-o", exe],
            check=True,
            timeout=900,
        )
        self.programs[key] = (work, exe, arch, written)
        return self.programs[key]

    def pipeline(self, calls, steps, *, dynamic=False, on_event=None, control=None):
        assert not dynamic and control is None
        _, groups, _ = self._pipeline_plan(calls)
        for p, local in groups.items():
            runtime._stage_schedule(p, local, steps, self.streamed_budget)
        work, exe, arch, written = self._program(calls)
        head = [steps, calls[0][2][-1].first]
        for _, _, args in calls:
            assert args[-1].first == head[1]
            head += [args[-3], args[-2]]
        with (work / "in.bin").open("wb") as f:
            f.write(struct.pack(f"<{len(head)}i", *head))
            for b in sorted(self._allocations):
                f.write(self.storage[b])
        sim = [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", work / "in.bin", work / "out.bin"]
        sim += ["broken"] if self.broken else []
        subprocess.run(sim, cwd=work, check=True, timeout=3600)
        with (work / "out.bin").open("rb") as f:
            for b in written:
                self.storage[b][:] = f.read(len(self.storage[b]))
            failed = False
            for pool in self.pools:
                counts = struct.unpack("<7Q", f.read(56))
                pool.counts = [a + b for a, b in zip(pool.counts, counts)]
                failed |= bool(counts[6])
            assert not f.read(1)
        if failed:
            raise runtime.PoolError("a simulated read failed")
        self.calls.append((head[1], steps))


@pytest.mark.parametrize(
    ("options", "parts"),
    [
        ({"processes": 1}, [range(5)]),
        ({"processes": 2}, [range(3), range(3, 5)]),
        ({"streamed": True}, [range(1), range(1, 3), range(3, 5)]),
    ],
    ids=["one", "two", "streamed"],
)
def test_decoder_in_the_simulator(moe_bundle, monkeypatch, tmp_path, options, parts):
    """Forced prompt and greedy steps in one pipeline call, then scoring:
    the reference's greedy tokens, forced log-probabilities, final logits,
    KV caches and conv states."""
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    c, path = moe_bundle
    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: os.environ.get("HEXAGON_DSP_ARCH", "v79"))
    monkeypatch.setattr(runtime, "Session", SimSession)
    monkeypatch.setattr(SimSession, "workdir", tmp_path)
    # The decode alone: the W8A8 prefill, the default since #623, needs more
    # workers than the simulated Session runs.
    d = Decoder(path, max_pos=128, max_tokens=64, prefill_rows=None, **options)
    try:
        assert [st.layers for st in d.stages] == parts
        run = {"stages": parts}
        run["ids"], run["logits"] = d.run(PROMPT, 0, STEPS, len(PROMPT))
        run["kv"] = [t for k, v, _ in d.kv_positions(STEPS) for t in (k, v)]
        run["conv"] = d.conv_states()
        run["scores"] = d.score(run["ids"])
        assert d.session.calls == [(0, STEPS), (0, STEPS)]
    finally:
        d.close()
    check_device_run(c, path, run, f"simulator, {os.environ.get('HEXAGON_DSP_ARCH', 'v79')}, Decoder({options})")
