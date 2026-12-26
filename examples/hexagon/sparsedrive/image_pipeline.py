"""One worker group per domain, camera-local calls with a join before handoff."""

from tilelang.hexagon.runtime.sequence import Copy


def bundles(operations):
    """Keep one stem, up to two residual blocks, or one FPN level per call."""
    groups = []
    previous = None
    for name, op in operations:
        if name.startswith("c"):
            key = name[:2]
            if name != key:
                block = int(name.split("_")[1])
            else:
                block = {"c2": 2, "c3": 3, "c4": 5, "c5": 2}[key]
            tag = (key, block // 2)
        elif name in ("stem", "pool"):
            tag = ("stem", 0)
        else:
            tag = ("fpn", int(name[1]))
        if tag != previous:
            groups.append((tag[0], []))
            previous = tag
        groups[-1][1].append(op)
    return groups


def pipeline_frame(encoder):
    """Six views on one DSP, or cameras 0..2 and 3..5 concurrently."""
    session = encoder.session
    dual = encoder.dual
    timings = []
    if "pool" in encoder.fn:
        raise ValueError("Use the fused stem for bounded pipelines")
    for camera in range(3 if dual else 6):
        first = bundles(encoder.camera(camera, 0))
        second = bundles(encoder.camera(camera + 3, 1)) if dual else None
        for index, (label, ops) in enumerate(first):
            if dual:
                _, peer = second[index]
                stages = [[(a.kernel, 0, a.args), (b.kernel, 1, b.args)] for a, b in zip(ops, peer, strict=True)]
            else:
                stages = [(op.kernel, 0, op.args) for op in ops]
            result = session.pipeline(stages, 1)
            elapsed = session.last_run_seconds() * 1000
            if result.steps != 1 or result.stopped or result.cancelled or elapsed >= 40:
                raise RuntimeError(f"Image pipeline {label} failed or exceeded its timing budget ({elapsed:.3f} ms)")
            timings.append((label, elapsed))
    if dual:
        # Self-copy requests writeback and invalidation on every mapping
        # before the heads read cached camera rows from either producer.
        arena = encoder.arena
        result = session.run_sequence([Copy(arena, arena, arena.nbytes)])
        timings.append(("join", result.board_wall_ns * 1e-6))
    return timings
