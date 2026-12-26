"""Run detection and map concurrently on a dual-domain Session."""

from tilelang.hexagon.runtime.sequence import Copy

from .device import Heads
from .resident import Tensor, bundle


def paired_groups(left, right):
    """Pair long calls on different cDSPs without reordering either head.

    The least time through two prefixes ends with a single kernel from
    either side, or with one from each costing the slower of the two.
    """
    step = [bytearray([2]) * (len(right) + 1)]
    cost = [0]
    for v in right:
        cost.append(cost[-1] + v)
    for u in left:
        row = bytearray([1])
        next_cost = [cost[0] + u]
        for j, v in enumerate(right, 1):
            both = cost[j - 1] + max(u, v)
            a, b = cost[j] + u, next_cost[-1] + v
            best = min(both, a, b)
            row.append(3 if best == both else 1 if best == a else 2)
            next_cost.append(best)
        step.append(row)
        cost = next_cost
    pairs = []
    i, j = len(left), len(right)
    while i or j:
        take = step[i][j]
        i -= take & 1
        j -= take >> 1
        pairs.append((i if take & 1 else None, j if take & 2 else None))
    pairs.reverse()
    times = [max(left[i] if i is not None else 0, right[j] if j is not None else 0) for i, j in pairs]
    return pairs, bundle(times, limit=16)


class DualHeads(Heads):
    def bind(self, session, *, index=0, encoder=None):
        if tuple(session.domains) != (3, 4) or self.program.workers != 4:
            raise ValueError("Expected the two board cDSPs")
        super().bind(session, index=index, encoder=encoder)
        self.map_workspace = session.buffer(max(g.work_size for g in self.graphs["map"]), processes=[1])
        return self

    def sync(self, *pools):
        # A CPU self-copy requests cache maintenance across all mappings.
        buffers = [self.ex.buffers[name] for name in pools]
        result = self.ex.session.run_sequence([Copy(x, x, x.nbytes) for x in buffers])
        return result.board_wall_ns * 1e-6

    def stage(self, name):
        if name not in ("det", "map"):
            return super().stage(name)
        j = int(bool(self.prev))
        a = self.graphs["det"][j]
        b = self.graphs["map"][j]
        if name == "map":
            return b.results
        ex = self.ex
        if a not in self.groups:
            # Initial measurement uses process zero, including a temporary
            # execution of the map graph. Leave no dirty lines on that domain.
            if self.prev:
                self.sync("old")
            left, right = ex.run(a), ex.run(b)
            self.groups[a] = paired_groups(left, right)
            self.sync("new", "outputs")

        def peer(x):
            if isinstance(x, Tensor) and x.pool == "work":
                return self.map_workspace.at(x.offset, x.size)
            return ex.bind(x)

        det = [(ex.kernels[key], 0, tuple(map(ex.bind, args))) for _, key, args in a.calls]
        lines = [(ex.kernels[key], 1, tuple(map(peer, args))) for _, key, args in b.calls]
        pairs, ends = self.groups[a]
        ops = [lines[v] if u is None else det[u] if v is None else [det[u], lines[v]] for u, v in pairs]
        times = []
        start = 0
        for end in ends:
            result = ex.session.pipeline(ops[start:end], steps=1)
            ms = ex.session.last_run_seconds() * 1000
            if result.steps != 1 or result.stopped or result.cancelled or ms > 40:
                raise RuntimeError(f"Dual perception failed or exceeded call budget ({ms:.3f} ms)")
            times.append(ms)
            start = end
        self.times["perception"] = times
        self.times["join"] = [self.sync("outputs")]
        return a.results
