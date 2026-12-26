"""The post-encoder stages of the common batch-one runner."""

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch

from tilelang.hexagon.runtime.env import current_environment

from .decode import Decoding, unpack
from .motion import Motion
from .runner import Runner, check_metadata
from .perception import Perception
from .prepare import validate
from .resident import Program, Executor, Tensor, metadata


class Heads:
    """Plan both first-frame and recurrent graphs before opening a Session."""

    def __init__(self, weights, workers, *, quantization=None, intermediates=False):
        validate(weights)
        p = self.program = Program(weights, workers, quantization=quantization)
        self.graphs = {
            name: [Perception(p).build(name, warm, intermediates=intermediates) for warm in (False, True)] for name in ("det", "map")
        }
        self.graphs.update(joint=[Motion(p).build()], decoded=[Decoding(p).build()])

        # The row split uses the same weights, kernels and result offsets.
        self.joint_parts = [Motion(p).build(0, 448), Motion(p).build(448, 901)] if workers == 4 else []

    def bind(self, session, *, index=0, encoder=None):
        p = self.program
        self.dual = tuple(session.domains) == (3, 4)
        if len(session.domains) != 1 and not (self.dual and p.workers == 4):
            raise ValueError("Expected one process or both board cDSPs with four workers each")
        self.encoder = encoder
        self.control = None
        image = None
        if encoder is not None:
            if encoder.session is not session or encoder.dual != self.dual:
                raise ValueError("Expected a packed encoder on the same processes")
            image = encoder.arena
            quant = p.constants["pyramid_quantization"][1] if p.quant else None
            if image.nbytes != p.image.size or not np.array_equal(encoder.quantization, quant):
                raise ValueError("Image and heads must agree on the pyramid format and scales")
            if self.dual:
                self.control = session.buffer(session.control_bytes(max(map(len, self.image_groups()))))
        graphs = sum(self.graphs.values(), [])
        if self.dual:
            graphs.extend(self.joint_parts)
        self.ex = Executor(p, graphs, session, kernel_start=index, image=image)
        if self.dual:
            self.peer_workspace = session.buffer(max(g.work_size for g in self.graphs["map"] + [self.joint_parts[1]]), processes=[1])
        self.reset()
        return self

    def reset(self):
        self.prev = None
        self.length = 0
        self.rollback()

    def begin(self):
        self.times = {}
        self.device_ms = None
        self.pending = None

    def rollback(self):
        self.pending = None

    def commit(self):
        self.ex.advance()
        self.prev = self.pending
        self.length = min(self.length + 1, 4)
        self.pending = None

    def encode(self, images):
        if self.encoder is None:
            raise ValueError("Provide the shared pyramid or attach the image stage")
        self.encoder.write_images(images)
        return self.encoder.arena

    def pack(self, image):
        if self.encoder is not None:
            if image is not self.encoder.arena:
                raise ValueError("Supply normalized images when the encoder is attached")
        else:
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.dtype(self.program.image.dtype)
                or image.shape != (89760, 256)
                or not image.flags.c_contiguous
            ):
                raise ValueError("Expected the configured packed feature dtype and shape")
            self.ex.bind(self.program.image).write(image)
        return self.program.image

    def graph(self, name):
        return self.graphs[name][-1 if self.prev else 0]

    def calls(self, graph, process):
        def bind(x):
            if process and isinstance(x, Tensor) and x.pool == "work":
                return self.peer_workspace.at(x.offset, x.size)
            return self.ex.bind(x)

        return [(self.ex.kernels[key], process, tuple(map(bind, args))) for _, key, args in graph.calls]

    def groups(self, name):
        graph = self.graph(name)
        calls = self.calls(graph, int(self.dual and name == "map"))
        start = 0
        for end in graph.ends:
            yield calls[start:end]
            start = end

    def image_groups(self):
        cameras = range(3 if self.dual else 6)
        # The third view finishes all three pyramids in this group.
        yield [op for camera in cameras for _, op in self.encoder.stages(camera)]

    def paired_rounds(self, name):
        groups = self.groups(name)
        for first, second in zip(groups, groups, strict=True):
            yield first + second

    def tripled_rounds(self, name):
        groups = self.groups(name)
        for first, second, third in zip(groups, groups, groups, strict=True):
            yield first + second + third

    def joint_decoded(self):
        return [op for name in ("joint", "decoded") for group in self.groups(name) for op in group]

    def items(self):
        """Both cDSPs see the same input and own disjoint output lines."""
        session = self.ex.session
        phone = not self.dual and self.program.workers == 6 and current_environment().get("HEXAGON_DSP_ARCH") == "v79"
        if phone and self.encoder is not None and self.program.quant:
            # Joining the two middle triples exceeds 40 ms with two visible cameras per point.
            (image,) = self.image_groups()
            # Move one refinement off the image call to leave headroom there too.
            early_det, middle_det, late_det = self.paired_rounds("det")
            early_map, late_map = self.tripled_rounds("map")
            yield "image_det", image + early_det
            yield "det", middle_det + late_det
            yield "map", early_map
            yield "map_joint_decoded", late_map + self.joint_decoded()
            return

        if self.encoder is not None:
            for group in self.image_groups():
                yield "image", group
        if not self.dual:
            rounds = self.tripled_rounds if phone else self.paired_rounds
            for name in ("det", "map"):
                for group in rounds(name):
                    yield name, group
            yield "joint_decoded", self.joint_decoded()
            return

        for left, right in zip(self.paired_rounds("det"), self.paired_rounds("map"), strict=True):
            yield "perception", session.Independent(left, right)
        yield "join", session.Publish(self.ex.buffers["outputs"])
        # Row-local motion layers use one private workspace per domain.
        # Publish the new history before the next frame can match IDs.
        left, right = (self.calls(g, rank) for rank, g in enumerate(self.joint_parts))
        yield "joint", session.Independent(left, right)
        yield "publish", session.Publish(self.ex.completed())
        for group in self.groups("decoded"):
            yield "decoded", group

    def submit(self, steps):
        labels, items = zip(*steps)
        result = self.ex.session.pipeline_batch(items, call_limit_ms=40, control=self.control)
        self.device_ms = result.board_wall_ns * 1e-6
        for label, ns in zip(labels, result.item_ns, strict=True):
            self.times.setdefault(label, []).append(ns * 1e-6)

    def stage(self, name):
        """Run one downstream stage on fixed inputs for golden comparisons."""
        self.submit((name, group) for group in self.groups(name))
        return self.graph(name).results

    def prepare(self, meta):
        p = self.program
        check_metadata(meta)
        pose, self.pending = metadata(meta, self.prev)
        camera = np.asarray(meta["projection_mat"])
        if camera.dtype != np.float32 or camera.shape != (1, 6, 4, 4):
            raise ValueError("Expected six camera matrices")
        self.ex.bind(p.pose).write(pose)
        self.ex.bind(p.camera).write(np.ascontiguousarray(camera))

    def run_batch(self, packed):
        if packed is not self.program.image:
            raise ValueError("Unexpected image buffer")
        self.submit(self.items())
        stages = {name: self.graph(name).results for name in self.graphs}
        stages["decoded"] = self.unpack(stages["decoded"])
        return stages

    def unpack(self, result):
        return unpack({k: self.ex.read(v) for k, v in result.items()}, min(self.length + 1, 4))

    def state(self):
        """Read the pending frame during a check, or the committed frame after the swap."""
        if self.pending is None and self.prev is None:
            return {}
        index = 1 if self.pending is not None else 0
        return {key: self.ex.read(pair[index]) for key, pair in self.program.state.items()}


@contextmanager
def open_runner(prepared, export):
    """Open one stream using the fitted pixel encoder on SA8650P or SM8750."""
    from tilelang.hexagon.runtime.session import Session
    from .image import quant_range
    from .image_packed import PackedEncoder, packed_kernels

    arch = current_environment().get("HEXAGON_DSP_ARCH")
    if arch not in ("v73", "v79"):
        raise ValueError("Expected v73 (SA8650P) or v79 (SM8750)")
    dual = arch == "v73"
    options = dict(processes=2, domains=[3, 4]) if dual else dict(rpc_pm_qos=True)
    weights = torch.load(prepared, map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
    ranges = json.loads((Path(export) / "byte_ranges.json").read_text())
    q = np.array([quant_range(*ranges[f"p{i}"]) for i in range(2, 6)], "f").T.copy()
    heads = Heads(weights, 4 if dual else 6, quantization=q)
    image = packed_kernels()
    with Session(image + heads.program.lower(), **options) as session:
        encoder = PackedEncoder(session, export, ranges, dual=dual)
        yield Runner(heads.bind(session, index=len(image), encoder=encoder))
