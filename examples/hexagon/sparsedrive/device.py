"""The post-encoder stages of the common batch-one runner."""

import numpy as np

from .decode import Decoding, unpack
from .motion import Motion
from .perception import Perception
from .resident import Program, Executor, bundle, metadata


class Heads:
    """Plan both first-frame and recurrent graphs before opening a Session."""

    def __init__(
        self, weights, workers, *, optimized=False, sampler=None, fused=False, quantization=None, sampler_logits=False, intermediates=False
    ):
        if workers not in (4, 6):
            raise ValueError("Expected four or six workers")
        p = self.program = Program(
            weights, workers, optimized=optimized, sampler=sampler, fused=fused, quantization=quantization, sampler_logits=sampler_logits
        )
        self.graphs = {
            name: [Perception(p).build(name, warm, intermediates=intermediates) for warm in (False, True)] for name in ("det", "map")
        }
        self.graphs.update(joint=[Motion(p).build()], decoded=[Decoding(p).build()])

    def bind(self, session, *, index=0, encoder=None):
        self.encoder = encoder
        self.ex = Executor(self.program, sum(self.graphs.values(), []), session, kernel_start=index)
        self.groups = {}
        self.reset()
        return self

    def reset(self):
        self.prev = None
        self.length = 0
        self.rollback()

    def begin(self):
        self.times = {}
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
        return self.encoder(images)

    def pack(self, image):
        if isinstance(image, np.ndarray):
            if image.dtype != np.dtype(self.program.image.dtype) or image.shape != (89760, 256) or not image.flags.c_contiguous:
                raise ValueError("Expected the configured packed feature dtype and shape")
            self.ex.bind(self.program.image).write(image)
        elif self.encoder is not None and image.nbytes == self.program.image.size:
            self.ex.buffers["image"] = image
        else:
            raise ValueError("Invalid arena")
        return self.program.image

    def stage(self, name):
        graphs = self.graphs[name]
        g = graphs[-1 if self.prev else 0]
        if g not in self.groups:
            profile = self.ex.run(g)
            self.groups[g] = bundle(profile)
        self.times[name] = self.ex.run(g, self.groups[g])
        return g.results

    def detect(self, packed, meta):
        p = self.program
        pose, self.pending = metadata(meta, self.prev)
        camera = np.asarray(meta["projection_mat"])
        if camera.dtype != np.float32 or camera.shape != (1, 6, 4, 4):
            raise ValueError("Expected six camera matrices")
        self.ex.bind(p.pose).write(pose)
        self.ex.bind(p.camera).write(np.ascontiguousarray(camera))
        return self.stage("det")

    def map_lines(self, packed, meta):
        return self.stage("map")

    def predict(self, packed, meta, det, lines):
        return self.stage("joint")

    def decode(self, meta, det, lines, joint):
        result = self.stage("decoded")
        return unpack({k: self.ex.read(v) for k, v in result.items()}, min(self.length + 1, 4))

    def state(self):
        return {key: self.ex.read(pair[1]) for key, pair in self.program.state.items()}
