"""Detection and map refinement schedules for the prepared stage-2 checkpoint."""

import numpy as np

from .attention_io import project_heads, merge_heads, merge_tiles, normalized_merge
from .attention_rows import attention_rows, attention_tiles
from .refinement import predict_branch, box_branches
from .dense import dense, feed_forward, tiles, anchor_branch, anchor_part
from .line_attention import line_attention
from .geometry import embed_rows, point_projection
from .camera import distribution, factors, shared_distribution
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
    direct_embeddings = False

    def row(self, name, y, *inputs, n=None, k=0, rows=None, count=None, start=0):
        args = inputs + (inputs[0],) * (5 - len(inputs))
        self.call((rows_kernel,), 0, y, *args, OPS.index(name), rows or y.rows, y.cols if n is None else n, k, start, count or y.rows)
        return y

    def packed_weight(self, module, name, n):
        key = (module, name, "tiles", n)
        if key in self.p.constants:
            return self.p.constants[key][0]
        return self.p.constant(key, tiles(np.asarray(self.p.params[module][name])[:n]))

    def fc(self, module, x, name="", width=None, relu=False, skip=None, offset=0, depth=None, rows=None, bias=None):
        prefix = name + "_" if name else ""
        param = self.p.params[module][prefix + "weight"]
        out, k = param.shape
        use_tiles = (
            self.p.optimized
            and k == x.cols
            and k in (128, 256, 512, 1024)
            and (width or out) in (128, 256, 416, 512, 1024, 9600)
            and (width or out) <= out
            and not offset
            and (depth is None or depth == k)
        )
        if use_tiles:
            n = width or out
            y = Tensor(rows or x.rows, n)
            w = self.packed_weight(module, prefix + "weight", n)
            b = self.p.weight(module, prefix + "bias")
            self.call((dense, k, n, False), 4, x, w, b, skip or x, y, y.rows, int(relu) + 2 * int(skip is not None), self.p.clock)
            return y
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

    def fused(self, module, post, x, res=None):
        k, h = (512, 1024) if res else (256, 512)
        out = Tensor(x.rows, 256)
        params = [self.p.weight(module, "norm_" + key) for key in ("gamma", "beta")]
        for branch, n in (("hidden", h), ("output", 256), ("identity", 256)):
            params.extend([self.packed_weight(module, branch + "_weight", n), self.p.weight(module, branch + "_bias")])
        params.extend(self.p.weight(post, key) for key in ("gamma", "beta"))
        self.call((feed_forward, k), 0, out, x, res or x, *params, x.rows)
        return out

    def ffn(self, module, x):
        norm = self.norm(module, x, "norm")
        skip = self.fc(module, norm, "identity")
        return self.fc(module, self.fc(module, norm, "hidden", relu=True), "output", skip=skip)

    def embedding(self, x, module=None):
        if module is None:
            prefix = "head.map_head.anchor_encoder.pos_fc."
            modules = [(prefix + str(i), "", prefix + str(i + 2), "") for i in (0, 3)]
        else:
            modules = [(module, f"camera{i}_", module, f"norm{i}_") for i in range(2)]
        weights = []
        params = []
        for name, affine, norm, suffix in modules:
            weights.append(self.packed_weight(name, affine + "weight", 256))
            params.extend(
                (
                    np.asarray(self.p.params[name][affine + "bias"]),
                    np.asarray(self.p.params[norm][suffix + "gamma"]),
                    np.asarray(self.p.params[norm][suffix + "beta"]),
                )
            )
        vec = self.p.constant(("embedding", module), np.stack(params))
        out = Tensor(x.rows, 256)
        self.call((embed_rows, x.cols), 0, out, x, *weights, vec, x.rows)
        return out

    def encode(self, a):
        det = a.cols == 11
        combined = Tensor(a.rows, 256) if self.p.fused and self.direct_embeddings else None
        if combined and not det:
            return self.embedding(a)
        branches = [("pos", 0, 3, 128), ("size", 3, 3, 32), ("yaw", 6, 2, 32), ("vel", 8, 3, 64)] if det else [("pos", 0, 40, 256)]
        out = []
        for branch, start, d, n in branches:
            prefix = f"head.{'det' if det else 'map'}_head.anchor_encoder.{branch}_fc."
            if det and self.p.optimized:
                key = ("chain", prefix)
                if key not in self.p.constants:
                    panels = []
                    affine = []
                    for index in range(4):
                        mod = self.p.params[prefix + str(index * 3)]
                        norm = self.p.params[prefix + str(index * 3 + 2)]
                        panels.append(tiles(np.asarray(mod["weight"])[:n, :n]))
                        affine.extend([np.asarray(mod["bias"])[:n], np.asarray(norm["gamma"]), np.asarray(norm["beta"])])
                    self.p.constant(key, np.concatenate(panels))
                    self.p.constant(("params", prefix), np.stack(affine))
                z = combined or Tensor(a.rows, n)
                kernel = (anchor_part, n, {0: 0, 3: 128, 6: 160, 8: 192}[start]) if combined else (anchor_branch, n)
                self.call(kernel, 0, z, a, self.p.constants[key][0], self.p.constants["params", prefix][0], a.rows, start, d)
                out.append(z)
                continue
            z = a
            for i in range(4 if det else 2):
                z = self.fc(prefix + str(3 * i), z, width=n, relu=True, offset=start if i == 0 else 0, depth=d if i == 0 else n)
                z = self.norm(prefix + str(3 * i + 2), z)
            out.append(z)
        if combined:
            return combined
        return self.row("Embed", Tensor(a.rows, 256), *out) if det else out[0]

    def decoupled(self, module, x, pos, key, key_pos, cold, post=None):
        m, n = x.rows, key.rows
        if n > m or key_pos.rows < n:
            raise ValueError("Invalid decoupled attention")

        def params(name, width=512):
            return (self.packed_weight(module, name + "_weight", width), self.p.weight(module, name + "_bias"))

        q, k, v = [Tensor(8 * align(rows, 64), 64, "e") for rows in (m, n, n)]
        self.call(
            (project_heads,),
            0,
            q,
            k,
            v,
            x,
            pos,
            key,
            key_pos,
            *params("q"),
            *params("k"),
            *params("v"),
            *params("value_pre"),
            m,
            n,
            int(cold),
        )
        mask = self.p.constant(("mask", n), np.where(np.arange(align(n, 64)) < n, 0, -1.0e30).astype("f"))
        packed = self.direct_embeddings
        y = Tensor(q.rows, 64, "e" if packed else "f")
        self.call((attention_tiles if packed else attention_rows, m, n), 4, q, k, v, mask, y)
        out = Tensor(m, 256)
        if post is None:
            self.call((merge_tiles if packed else merge_heads,), 0, out, y, x, pos, *params("output"), *params("after", 256), m)
        else:
            weight, _ = params("after", 256)
            affine = self.p.constant(
                (module, "merge"),
                np.stack(
                    [
                        np.asarray(self.p.params[module]["after_bias"]),
                        np.asarray(self.p.params[post]["gamma"]),
                        np.asarray(self.p.params[post]["beta"]),
                    ]
                ),
            )
            self.call((normalized_merge,), 0, out, y, x, pos, *params("output"), weight, affine, m)

        return out

    def attend(self, module, x, pos, key=None, key_pos=None, *, cold=False):
        decouple = "after_weight" in self.p.params[module]
        if decouple and self.p.fused:
            return self.decoupled(module, x, pos, key or x, key_pos or pos, cold)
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

    def prediction(self, module, name, x, n, depth, norm):
        key = (module, name, "hidden")
        if key not in self.p.constants:
            weights = []
            params = np.zeros((2 * depth, 3, 256), "f")
            data = self.p.params[module]
            for i in range(2 * depth):
                layer = f"{name}_linear{i}"
                weights.append(tiles(np.asarray(data[layer + "_weight"])))
                params[i, 0] = np.asarray(data[layer + "_bias"])
                if norm and (i + 1) % depth == 0:
                    group = f"{name}_norm{i // depth}"
                    params[i, 1] = np.asarray(data[group + "_gamma"])
                    params[i, 2] = np.asarray(data[group + "_beta"])
            self.p.constant(key, np.concatenate(weights))
            self.p.constant((module, name, "affine"), params)
        last = f"{name}_linear{2 * depth}"
        head = self.packed_weight(module, last + "_weight", 64)
        out = Tensor(x.rows, n)
        self.call(
            (predict_branch, depth, norm),
            0,
            out,
            x,
            self.p.constants[key][0],
            self.p.constants[module, name, "affine"][0],
            head,
            self.p.weight(module, last + "_bias"),
            x.rows,
            n,
        )
        return out

    def branch(self, module, name, x, n, depth=1, norm=True):
        if self.p.fused:
            return self.prediction(module, name, x, n, depth, norm)
        for i in range(2):
            for j in range(depth):
                x = self.fc(module, x, f"{name}_linear{i * depth + j}", relu=True)
            if norm:
                x = self.norm(module, x, f"{name}_norm{i}")
        return self.fc(module, x, f"{name}_linear{2 * depth}", width=n)


class Perception(Layers):
    direct_embeddings = True

    def attend(self, module, x, pos, key=None, key_pos=None, *, cold=False):
        if x.rows != 100 or not self.p.fused:
            return super().attend(module, x, pos, key, key_pos, cold=cold)
        data = self.p.params[module]
        parts = ("q", "k", "v", "output")
        if (module, "panels") not in self.p.constants:
            self.p.constant((module, "panels"), np.concatenate([tiles(np.asarray(data[k + "_weight"])) for k in parts]))
            self.p.constant((module, "bias"), np.stack([np.asarray(data[k + "_bias"]) for k in parts]))
        n = key.rows if key else x.rows
        mask = self.p.constant(("line_mask", n), np.where(np.arange(128) < n, 0, -1.0e30).astype("f"))
        out = Tensor(x.rows, 256)
        self.call(
            (line_attention,),
            0,
            out,
            x,
            pos,
            key or x,
            key_pos or pos,
            self.p.constants[module, "panels"][0],
            self.p.constants[module, "bias"][0],
            mask,
            n,
        )
        return out

    def boxes(self, module, x, pos, anchor, branches):
        keys = [(module, "boxes", branches, key) for key in ("weights", "parameters", "heads", "bias")]
        if keys[0] not in self.p.constants:
            data = self.p.params[module]
            weights, heads, biases = [], [], []
            params = np.zeros((2 + branches * 2, 3, 256), "f")
            for name, depth in [("regression", 2), ("classification", 1), ("quality", 1)][:branches]:
                for j in range(2 * depth):
                    i = len(weights)
                    prefix = f"{name}_linear{j}_"
                    weights.append(tiles(np.asarray(data[prefix + "weight"])))
                    params[i, 0] = np.asarray(data[prefix + "bias"])
                    if (j + 1) % depth == 0:
                        norm = f"{name}_norm{j // depth}_"
                        params[i, 1] = np.asarray(data[norm + "gamma"])
                        params[i, 2] = np.asarray(data[norm + "beta"])
                prefix = f"{name}_linear{2 * depth}_"
                heads.append(tiles(np.asarray(data[prefix + "weight"])[:64]))
                biases.append(np.asarray(data[prefix + "bias"])[:64])
            for key, value in zip(keys, [np.concatenate(weights), params, np.concatenate(heads), np.stack(biases)]):
                self.p.constant(key, value)
        out, cls, quality = (Tensor(900, n) for n in (11, 10, 2))
        self.call(
            (box_branches, branches),
            0,
            out,
            cls,
            quality,
            x,
            pos,
            anchor,
            *(self.p.constants[k][0] for k in keys),
            self.p.weight(module, "regression_scale"),
            self.p.pose,
        )
        return out, cls, quality

    def sample(self, points, prob, bias=None):
        """The injected sampler accepts a complete query range and no tuning arguments."""
        r = points.rows
        aggregate = Tensor(r, 256)
        if self.p.sampler is not None:
            extra = (self.p.quant,) if self.p.quant else ()
            if bias is not None:
                extra = (bias,) + extra
            self.call((self.p.sampler, r), 4, self.p.image, points, prob, self.p.camera, aggregate, 0, r, *extra)
        else:
            for start, count in stripes(r, 300 if r == 900 else (18 if self.p.workers == 6 else 16)):
                self.call((query_sampler, r), 4, self.p.image, points, prob, self.p.camera, aggregate, start, count, 8, 0)
        return aggregate

    def deform(self, module, x, anchor, pos):
        r = x.rows
        p = 13 if r == 900 else 300
        if self.p.fused:
            points = Tensor(r, p * 3)
            w = self.packed_weight(module, "offset_weight", 64 if p == 13 else 640)
            self.call((point_projection, r), 0, points, x, w, self.p.weight(module, "offset_bias"), anchor, self.p.weight(module, "prior"))
            cam = self.embedding(self.p.camera, module)
        else:
            off = self.fc(module, x, "offset", 18 if p == 13 else 600)
            points = self.row("Points", Tensor(r, p * 3), anchor, off, self.p.weight(module, "prior"), k=p)
            cam = self.p.camera
            for i in range(2):
                cam = self.fc(module, cam, f"camera{i}", relu=True, depth=12 if i == 0 else 256)
                cam = self.norm(module, cam, f"norm{i}")
        camera_bias = None
        if self.p.optimized:
            base = Tensor(r + 6, 256)
            self.call((factors, r), 0, base, x, pos, cam)
            logits = self.fc(module, base, "logits", 32 * p)
            bias = self.p.weight(module, "logits_bias")
            if self.p.sampler_logits:
                camera_bias = bias
                prob = logits
            else:
                prob = Tensor(r, 192 * p)
                method = shared_distribution if self.p.fused else distribution
                for start, count in stripes(r, r if self.p.fused else (300 if p == 13 else 24)):
                    self.call((method, r), 0, prob, logits, bias, start, count)
        else:
            base = self.row("Camera", Tensor(6 * r, 256), self.add(x, pos), cam)
            logits = self.fc(module, base, "logits", 32 * p)
            prob = Tensor(r, 192 * p)
            for start, count in stripes(r, 300 if p == 13 else 24):
                self.row("Probability", prob, logits, k=p, start=start, count=count)
        aggregate = self.sample(points, prob, camera_bias)
        if self.debug:
            self.results.update({self.tag + "." + key: v for key, v in (("points", points), ("aggregate", aggregate))})
        out = self.fc(module, aggregate, "output")
        return out if self.p.optimized else self.add(out, x, True)

    def build(self, name, warm, debug=False, *, intermediates=True):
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
                if det and self.p.fused:
                    x = self.decoupled(layer("gnn"), x, pos, x, pos, False, post=layer("norm"))
                else:
                    x = self.attend(layer("gnn"), x, pos)
                    x = self.norm(layer("norm"), x)
            res = x
            x = self.deform(layer("deformable"), x, a, pos)
            if self.p.optimized:
                x = self.fused(layer("ffn"), layer("norm"), x, res)
            else:
                x = self.ffn(layer("ffn"), x)
                x = self.norm(layer("norm"), x)
            mod = layer("refine")
            if det and self.p.fused:
                # Scores select fresh queries after the first refinement.
                # Only the final refinement contributes to decoded scores.
                branches = 3 if intermediates or i == 5 else (2 if i == 0 else 1)
                a, cls, quality = self.boxes(mod, x, pos, a, branches)
            else:
                z = self.add(x, pos)
                delta = self.branch(mod, "regression", z, d, 2)
                a = self.row("Refine", Tensor(n, d), a, delta, self.p.weight(mod, "regression_scale"), pose)
                if intermediates or i in (0, 5):
                    cls = self.branch(mod, "classification", x, classes)
                if det:
                    quality = self.branch(mod, "quality", z, 2)
            if intermediates or i == 5:
                self.results[f"{name}.prediction.{i}"] = a
                self.results[f"{name}.classification.{i}"] = cls
                if det:
                    self.results[f"{name}.quality.{i}"] = quality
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
