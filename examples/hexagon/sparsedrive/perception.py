"""Detection and map refinement schedules for the prepared stage-2 checkpoint."""

import numpy as np

from .heads import attention, query_sampler
from .projection import linear, rows_kernel
from .resident import Schedule, Tensor, align

OPS = [
    "Norm",
    "Add",
    "Cat",
    "Split",
    "Join",
    "Camera",
    "Points",
    "Probability",
    "Refine",
    "Warp",
    "Select",
    "Insert",
    "Keep",
    "Ids",
    "Embed",
]


def stripes(n, limit):
    for i in range(0, n, limit):
        yield i, min(n - i, limit)


class Layers(Schedule):
    def row(self, name, y, *inputs, n=None, k=0, rows=None, count=None, start=0):
        args = inputs + (inputs[0],) * (5 - len(inputs))
        self.call((rows_kernel,), 0, y, *args, OPS.index(name), rows or y.rows, y.cols if n is None else n, k, start, count or y.rows)
        return y

    def fc(self, module, x, name="", width=None, relu=False, skip=None, offset=0, depth=None, rows=None, bias=None):
        prefix = name + "_" if name else ""
        w = self.p.weight(module, prefix + "weight")
        b = bias or self.p.weight(module, prefix + "bias")
        m = rows or x.rows
        n = width or w.rows
        d = depth or x.cols
        if not (offset + d <= x.cols and d <= w.cols and align(n, 64) == w.rows == b.cols and m <= x.rows and w.dtype == "e"):
            raise ValueError((module, name, x, w, m, n, d, b))
        flags = int(relu) + 2 * int(skip is not None)
        if module == "head.det_head.anchor_encoder.pos_fc.0":
            if (x.cols, offset, d) != (11, 0, 3) or skip is not None:
                raise ValueError("Expected a box center")
            flags |= 4
        y = Tensor(m, n)
        blocks = align(m, 64) // 64 * (w.rows // 64)
        for first, count in stripes(blocks, 512 * 256 // w.cols):
            self.call((linear, w.cols), 4, x, w, b, skip or x, y, m, x.cols, offset, d, n, flags, first, count)
        return y

    def norm(self, module, x, name=""):
        prefix = name + "_" if name else ""
        g = self.p.weight(module, prefix + "gamma")
        b = self.p.weight(module, prefix + "beta")
        if not (g.cols == b.cols == x.cols <= 512 and x.cols % 32 == 0):
            raise ValueError("Invalid affine")
        return self.row("Norm", Tensor(x.rows, x.cols), x, g, b)

    def add(self, x, y, cat=False, rows=None):
        return self.row("Cat" if cat else "Add", Tensor(rows or x.rows, x.cols + int(cat) * y.cols), x, y, k=x.cols)

    def ffn(self, module, x):
        norm = self.norm(module, x, "norm")
        skip = self.fc(module, norm, "identity")
        return self.fc(module, self.fc(module, norm, "hidden", relu=True), "output", skip=skip)

    def encode(self, a):
        det = a.cols == 11
        branches = [("pos", 0, 3, 128), ("size", 3, 3, 32), ("yaw", 6, 2, 32), ("vel", 8, 3, 64)] if det else [("pos", 0, 40, 256)]
        out = []
        for branch, start, d, n in branches:
            prefix = f"head.{'det' if det else 'map'}_head.anchor_encoder.{branch}_fc."
            z = a
            for i in range(4 if det else 2):
                z = self.fc(prefix + str(3 * i), z, width=n, relu=True, offset=start if i == 0 else 0, depth=d if i == 0 else n)
                z = self.norm(prefix + str(3 * i + 2), z)
            out.append(z)
        return self.row("Embed", Tensor(a.rows, 256), *out) if det else out[0]

    def attend(self, module, x, pos, key=None, key_pos=None, *, cold=False):
        decouple = "after_weight" in self.p.params[module]
        q = self.add(x, pos, decouple)
        m = q.rows
        d = q.cols // 8
        n = key.rows if key else m
        k = self.add(key, key_pos, decouple, rows=n) if key else q
        v = key or x
        if decouple:
            v = q if cold else self.fc(module, v, "value_pre")

        def split(z, name):
            projected = self.fc(module, z, name)
            size = align(z.rows, 64)
            return self.row("Split", Tensor(8 * size, d, "e"), projected, k=size, rows=z.rows, count=size)

        qh, kh, vh = split(q, "q"), split(k, "k"), split(v, "v")
        mask = self.p.constant(("mask", n), np.where(np.arange(align(n, 64)) < n, 0, -1.0e30).astype("f"))
        yh = Tensor(qh.rows, d)
        self.call((attention, m, n, d, 8), 4, qh, kh, vh, mask, yh, 0, qh.rows // 64)
        merged = self.row("Join", Tensor(m, q.cols), yh, n=d, k=align(m, 64))
        out = self.fc(module, merged, "output", skip=q if decouple else x)
        return self.fc(module, out, "after") if decouple else out

    def branch(self, module, name, x, n, depth=1, norm=True):
        for i in range(2):
            for j in range(depth):
                x = self.fc(module, x, f"{name}_linear{i * depth + j}", relu=True)
            if norm:
                x = self.norm(module, x, f"{name}_norm{i}")
        return self.fc(module, x, f"{name}_linear{2 * depth}", width=n)


class Perception(Layers):
    def deform(self, module, x, anchor, pos):
        r = x.rows
        p = 13 if r == 900 else 300
        off = self.fc(module, x, "offset", 18 if p == 13 else 600)
        points = self.row("Points", Tensor(r, p * 3), anchor, off, self.p.weight(module, "prior"), k=p)
        cam = self.p.camera
        for i in range(2):
            cam = self.fc(module, cam, f"camera{i}", relu=True, depth=12 if i == 0 else 256)
            cam = self.norm(module, cam, f"norm{i}")
        base = self.row("Camera", Tensor(6 * r, 256), self.add(x, pos), cam)
        logits = self.fc(module, base, "logits", 32 * p)
        prob = Tensor(r, 192 * p)
        for start, count in stripes(r, 300 if p == 13 else 24):
            self.row("Probability", prob, logits, k=p, start=start, count=count)
        aggregate = Tensor(r, 256)
        for start, count in stripes(r, 300 if p == 13 else (18 if self.p.workers == 6 else 16)):
            self.call((query_sampler, r), 4, self.p.image, points, prob, self.p.camera, aggregate, start, count, 8, 0)
        if self.debug:
            self.results.update({self.tag + "." + key: v for key, v in (("points", points), ("aggregate", aggregate))})
        return self.add(self.fc(module, aggregate, "output"), x, True)

    def build(self, name, warm, debug=False):
        if name not in ("det", "map"):
            raise ValueError(name)
        self.debug = debug
        det = name == "det"
        n, k, d, classes = (900, 600, 11, 10) if det else (100, 33, 40, 3)
        self.tag = name + ".initial"
        old_feat, new_feat = self.p.history(name + ".feature", k, 256)
        old_anchor, new_anchor = self.p.history(name + ".anchor", k, d)
        old_scores, new_scores = self.p.history(name + ".scores", 1, 2 * k + 1 if det else k)
        pose = self.p.pose
        x = self.p.weight(name, "feature")
        a = self.p.weight(name, "anchor")
        pos = self.encode(a)
        if warm:
            warped = self.row("Warp", Tensor(k, d), old_anchor, pose)
            temp_pos = self.encode(warped)
        index = 0

        def layer(op):
            nonlocal index
            self.tag = f"{name}.{index:02}.{op}"
            module = f"head.{name}_head.layers.{index}"
            index += 1
            return module

        for i in range(6):
            if i:
                mod = layer("temp_gnn")
                x = self.attend(mod, x, pos, old_feat, temp_pos) if warm else self.attend(mod, x, pos, cold=True)
            if i or not det:
                x = self.attend(layer("gnn"), x, pos)
                x = self.norm(layer("norm"), x)
            x = self.deform(layer("deformable"), x, a, pos)
            x = self.ffn(layer("ffn"), x)
            x = self.norm(layer("norm"), x)
            mod = layer("refine")
            z = self.add(x, pos)
            delta = self.branch(mod, "regression", z, d, 2)
            a = self.row("Refine", Tensor(n, d), a, delta, self.p.weight(mod, "regression_scale"), pose)
            cls = self.branch(mod, "classification", x, classes)
            self.results[f"{name}.prediction.{i}"] = a
            self.results[f"{name}.classification.{i}"] = cls
            if det:
                self.results[f"{name}.quality.{i}"] = self.branch(mod, "quality", z, 2)
            if not i and warm:
                rank = self.row("Select", Tensor(1, n - k, "i"), cls, rows=n, n=classes, k=n - k)
                x = self.row("Insert", Tensor(n, 256), x, old_feat, rank, pose, k=k)
                a = self.row("Insert", Tensor(n, d), a, warped, rank, pose, k=k)
            pos = self.encode(a)
            if i:
                temp_pos = pos
        self.tag = name + ".cache"
        self.results[name + ".instance_feature"] = x
        self.results[name + ".anchor_embed"] = pos
        rank = self.row("Select", Tensor(1, n + k), cls, old_scores, pose, n=classes, k=k, rows=n, start=1)
        self.row("Keep", new_feat, x, x, rank)
        self.row("Keep", new_anchor, a, a, rank)
        if det:
            ids = self.row("Ids", Tensor(1, n + 1, "i"), old_scores, pose, rows=n, k=k)
            self.results[name + ".instance_id"] = ids
        self.row("Keep", new_scores, ids if det else cls, cls, rank, n=0, k=k, rows=k, count=k)
        return self.finish()
