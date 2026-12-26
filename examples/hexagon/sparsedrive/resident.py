"""Plan aligned, resident SparseDrive buffers. Both generations stay on device."""

from dataclasses import dataclass
from math import prod

import numpy as np

from tilelang.hexagon.runtime.sequence import Run

from .sampler import fused_byte_sampler, fused_sampler


def align(x, n=128):
    return (x + n - 1) // n * n


@dataclass(eq=False)
class Tensor:
    rows: int
    cols: int
    dtype: str = "f"
    pool: str = "work"
    offset: int = 0

    @property
    def size(self):
        return self.rows * self.cols * np.dtype(self.dtype).itemsize


def workspace(calls, retained):
    """Assign offsets in order of first use. Recycle after the final reader."""
    last = {x: i for i, (_, _, args) in enumerate(calls) for x in args if isinstance(x, Tensor) and x.pool == "work"}
    for x in retained:
        if x in last:
            last[x] = len(calls)
    active = {}
    size = 0
    seen = set()
    for t, (_, _, args) in enumerate(calls):
        active = {x: e for x, e in active.items() if e >= t}
        for x in args:
            if x not in last or x in seen:
                continue
            seen.add(x)
            pos = 0
            for y in sorted(active, key=lambda a: a.offset):
                if pos + x.size <= y.offset:
                    break
                pos = y.offset + align(y.size)
            x.offset = pos
            size = max(size, pos + align(x.size))
            active[x] = last[x]
    return size


class Program:
    """Bind prepared tensors without modifying weights or their layout."""

    def __init__(self, prepared, workers, *, quantization=None):
        if workers not in (4, 6):
            raise ValueError("Expected four or six workers")
        self.params = prepared["modules"] | prepared["frame_graph"]
        self.constants = {}
        self.workers = workers
        self.sampler = fused_byte_sampler if quantization is not None else fused_sampler
        self.sizes = {"old": 0, "new": 0, "input": 0, "constant": 0, "image": 0, "outputs": 0, "fixed": 0}
        self.initial = None
        self.kernels = {}
        self.state = {}
        self.exports = {}
        self.quant = None
        if quantization is not None:
            q = np.asarray(quantization)
            if (
                q.dtype != np.float32
                or q.shape != (2, 4)
                or not np.isfinite(q).all()
                or not np.all(q[0] > 0)
                or np.any(q[1] < 0)
                or np.any(q[1] > 255)
                or not np.all(q[1] == np.rint(q[1]))
            ):
                raise ValueError("Expected a byte sampler and per-level scales and zero points")
            self.quant = self.constant("pyramid_quantization", np.ascontiguousarray(q))
        self.image = self.reserve(89760, 256, "image", "B" if self.quant else "e")
        self.pose = self.reserve(1, 32, "input")
        self.camera = self.reserve(6, 16, "input")

    def reserve(self, rows, cols, pool, dtype="f"):
        x = Tensor(rows, cols, dtype, pool, self.sizes[pool])
        self.sizes[pool] += align(x.size)
        return x

    def history(self, name, rows, cols, dtype="f"):
        if name not in self.state:
            self.state[name] = tuple(self.reserve(rows, cols, p, dtype) for p in ("old", "new"))
        return self.state[name]

    def constant(self, key, value):
        if key not in self.constants:
            a = np.asarray(value)
            if a.dtype not in (np.float16, np.float32) or not a.flags.c_contiguous:
                raise ValueError(f"Invalid prepared data for {key}")
            x = self.reserve(prod(a.shape[:-1]), a.shape[-1], "constant", a.dtype.char)
            self.constants[key] = x, a
        return self.constants[key][0]

    def weight(self, module, key):
        return self.constant((module, key), self.params[module][key])

    def lower(self):
        return [(fn(*args, self.workers), [output]) for (fn, *args), output in self.kernels.items()]

    def weights(self):
        raw = np.zeros(self.sizes["constant"], "B")
        for x, a in self.constants.values():
            raw[x.offset : x.offset + x.size] = a.reshape(-1).view("B")
        return raw


class Schedule:
    def __init__(self, program):
        self.p = program
        self.calls = []
        self.ends = []
        self.results = {}
        self.tag = ""

    def call(self, key, output, *args):
        self.p.kernels[key] = output
        self.calls.append((self.tag, key, args))

    def split(self):
        """End one bounded RPC within a resident schedule."""
        self.ends.append(len(self.calls))

    def finish(self):
        self.split()
        for name, x in self.results.items():
            if x.pool != "work":
                continue
            if name not in self.p.exports:
                self.p.exports[name] = self.p.reserve(x.rows, x.cols, "outputs", x.dtype)
            x.pool = "outputs"
            x.offset = self.p.exports[name].offset
        self.work_size = workspace(self.calls, self.results.values())
        return self


class Executor:
    """Bind kernels and device buffers. Allow isolated profiling for tests."""

    def __init__(self, p, schedules, session, process=0, kernel_start=0, image=None):
        self.session = session
        self.process = process
        self.kernels = dict(zip(p.kernels, session.kernels[kernel_start:]))
        self.p = p
        work = max(g.work_size for g in schedules)
        if p.initial is not None:
            work = max(work, p.initial.work_size)
        sizes = p.sizes | {"work": work}
        if image is not None:
            del sizes["image"]
        # Put the output region between both generations so one contiguous
        # publication can cover the outputs and whichever state was written.
        state, outputs = sizes.pop("old"), sizes.pop("outputs")
        new = sizes.pop("new")
        if state != new:
            raise ValueError("Frame state sizes must match")
        self.shared = session.buffer(state + outputs + new)
        self.buffers = {name: session.buffer(size, processes=[process] if name == "work" else None) for name, size in sizes.items() if size}
        self.buffers.update(
            old=self.shared.at(0, state),
            outputs=self.shared.at(state, outputs),
            new=self.shared.at(state + outputs, new),
        )
        if image is not None:
            self.buffers["image"] = image
        self.buffers["constant"].write(p.weights())
        self.buffers["old"].write(bytes(state))
        if p.initial is not None:
            self.run(p.initial, [len(p.initial.calls)])

    def bind(self, x):
        return self.buffers[x.pool].at(x.offset, x.size) if isinstance(x, Tensor) else x

    def read(self, x):
        return np.frombuffer(self.bind(x).read(), x.dtype).reshape(x.rows, x.cols)

    def completed(self):
        new, outputs = self.buffers["new"], self.buffers["outputs"]
        return self.shared.at(min(new.offset, outputs.offset), new.nbytes + outputs.nbytes)

    def advance(self):
        b = self.buffers
        b["old"], b["new"] = b["new"], b["old"]

    def run(self, g, groups=None):
        ops = [(self.kernels[key], self.process, tuple(map(self.bind, args))) for _, key, args in g.calls]
        times = []
        if groups is None:
            if self.process:
                raise ValueError("Profile on process zero")
            for i in range(0, len(ops), 128):
                runs = [Run(fn, args) for fn, _, args in ops[i : i + 128]]
                times.extend(r.arm_call_ns / 1e6 for r in self.session.run_sequence(runs).runs)
        else:
            start = 0
            for end in groups:
                result = self.session.pipeline(ops[start:end], steps=1)
                if result.steps != 1 or result.stopped or result.cancelled:
                    raise RuntimeError("Incomplete head")
                times.append(self.session.last_run_seconds() * 1000)
                if times[-1] > 40:
                    raise RuntimeError(f"Head exceeded call budget: {times[-1]:.3f} ms")
                start = end
            if start != len(ops):
                raise ValueError("Incomplete schedule")
        if max(times) > 40:
            raise RuntimeError(f"Head exceeded call budget: {max(times):.3f} ms")
        return times


def bundle(times, limit=18):
    """Partition by single-call measurements, leaving margin for input-dependent work."""
    ends = []
    elapsed = 0
    for i, ms in enumerate(times):
        if elapsed and elapsed + ms > limit:
            ends.append(i)
            elapsed = 0
        elapsed += ms
    return ends + [len(times)]


def metadata(inputs, previous):
    item = inputs["img_metas"][0]
    t = np.asarray(inputs["timestamp"]).item()
    data = np.zeros(32, "f")
    data[17] = 0.5
    if previous:
        old, transform = previous
        data[:16] = (item["T_global_inv"] @ transform).reshape(-1)
        delta = np.float32(t - old)
        valid = abs(delta) <= 2
        data[16:20] = delta, delta if valid and delta else 0.5, valid, 1
    data[20:23] = np.asarray(inputs["gt_ego_fut_cmd"]).reshape(3)
    return data, (t, item["T_global"].copy())
