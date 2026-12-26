"""Four-slot object and ego history, motion modes and command-conditioned paths."""

from pathlib import Path

import numpy as np
from .motion_history import update_queue, prepare_slots, encode_past, attend_history, INDEX, PADDED
from .motion_attention import small_attention
from .motion_modes import mode_weights, predict_modes
from .motion_ego import ego_kernel, ego_weights
from .front import front_p5
from .perception import Layers, stripes
from .projection import rows_kernel
from .resident import Tensor

JOINT = ["Window", "Pool", "Ego", "Tracks", "History", "Append", "Save", "Short", "Modes", "Expand", "Last", "Widen"]


def motion_rows(workers):
    return rows_kernel(workers, ("sd_joint", Path(__file__).with_name("motion.h").read_text()))


class Motion(Layers):
    def op(self, name, out, *inputs, k=0, limit=10000):
        args = inputs + (inputs[0],) * (5 - len(inputs))
        for start, count in stripes(out.rows, limit):
            self.call((motion_rows,), 0, out, *args, JOINT.index(name), out.rows, out.cols, k, start, count)
        return out

    def ego(self, status):
        x = self.p.image
        if self.p.sampler:
            x = Tensor(176, 256, "e")
            self.call((front_p5, self.p.quant is not None), 0, x, self.p.image, self.p.quant or self.p.pose)
        if self.p.fused:
            params = []
            for i in range(2):
                name = f"ego_conv_{i}"
                data = self.p.params[name]
                params.append(self.p.constant((name, "tiles"), ego_weights(data["weight"])))
                params.append(self.p.constant((name, "float_bias"), np.asarray(data["bias"], "f")))
            out = Tensor(1, 256)
            self.call((ego_kernel,), 0, out, x, *params, 0 if self.p.sampler else 14784)
            x = out
        else:
            for i, m in enumerate((176, 44)):
                module = f"ego_conv_{i}"
                windows = self.op("Window", Tensor(m, 2304), x, k=0 if i == 0 and self.p.sampler else i + 1)
                b = self.op("Widen", Tensor(1, 256), self.p.weight(module, "bias"))
                x = self.fc(module, windows, bias=b, relu=bool(i))
            x = self.op("Pool", Tensor(1, 256), x)
        a = self.op("Ego", Tensor(1, 11), self.p.weight("motion_priors", "ego"), status, self.p.pose)
        return x, a

    def append(self, x, ego):
        return self.op("Append", Tensor(x.rows + 1, x.cols), x, ego)

    def selected(self, name, k):
        cls = self.p.exports[name + ".classification.5"]
        order = self.row("Select", Tensor(1, k, "i"), cls, n=cls.cols, rows=cls.rows, k=k)
        return [
            self.row("Keep", Tensor(k, 256), self.p.exports[name + "." + key], cls, order) for key in ("instance_feature", "anchor_embed")
        ]

    def compact(self, x, boxes, pos):
        p = self.p
        index = Tensor(1, INDEX, "i")
        past = Tensor(2703, 11)
        old_tracks, tracks = p.state["tracks"]
        old_hist, new_hist = p.state["features"]
        old_box, history_box = p.state["boxes"]
        self.call(
            (update_queue,),
            0,
            tracks,
            index,
            new_hist,
            history_box,
            past,
            p.exports["det.classification.5"],
            p.exports["det.instance_id"],
            old_tracks,
            x,
            boxes,
            old_hist,
            old_box,
            p.pose,
        )
        pose = Tensor(2703, 256)
        for part, start, d, width, column in (
            ("pos", 0, 3, 128, 0),
            ("size", 3, 3, 32, 128),
            ("yaw", 6, 2, 32, 160),
            ("vel", 8, 3, 64, 192),
        ):
            prefix = f"head.det_head.anchor_encoder.{part}_fc."
            self.call(
                (encode_past, width),
                0,
                pose,
                past,
                p.constants["chain", prefix][0],
                p.constants["params", prefix][0],
                index,
                start,
                d,
                column,
            )
        first = "head.motion_plan_head.layers.0"
        for layer in (7, 14):
            other = f"head.motion_plan_head.layers.{layer}"
            for k in ("value_pre_weight", "value_pre_bias"):
                if not np.array_equal(p.params[first][k], p.params[other][k]):
                    raise ValueError("Expected a shared temporal value projection")
        values = Tensor(PADDED * 4, 512, "e")
        keys = Tensor(PADDED * 4, 512, "e")
        self.call(
            (prepare_slots,),
            0,
            values,
            keys,
            new_hist,
            pos,
            pose,
            index,
            self.packed_weight(first, "value_pre_weight", 512),
            p.weight(first, "value_pre_bias"),
        )
        return values, keys, index

    def temporal(self, module, x, pos, hist, hpos, stats):
        if self.p.fused:
            out = Tensor(901, 256)
            params = []
            for key in ("q", "k", "v", "output", "after"):
                params.extend(
                    [self.packed_weight(module, key + "_weight", 256 if key == "after" else 512), self.p.weight(module, key + "_bias")]
                )
            self.call((attend_history,), 0, out, x, pos, hist, hpos, stats, *params)
            return out
        query = self.add(x, pos, True)
        q = self.fc(module, query, "q")
        k = self.fc(module, self.add(hist, hpos, True), "k")
        v = self.fc(module, self.fc(module, hist, "value_pre"), "v")
        # One to four valid keys per row. The short inner products stay FP32.
        values = self.op("Short", Tensor(901, 512), q, k, v, stats)
        return self.fc(module, self.fc(module, values, "output", skip=query), "after")

    def cross(self, module, norm, x, pos, key, key_pos):
        if not self.p.fused:
            return self.norm(norm, self.attend(module, x, pos, key, key_pos))
        objects = key.rows == 51
        n = 512 if objects else 256
        out = Tensor(901, 256)
        params = []
        for name in ("q", "k", "v", "output", "value_pre", "after"):
            if not objects and name in ("value_pre", "after"):
                # Map attention has no up/down projection.
                params.extend(params[:2])
            else:
                params.extend(
                    [self.packed_weight(module, name + "_weight", 256 if name == "after" else n), self.p.weight(module, name + "_bias")]
                )
        self.call(
            (small_attention, objects), 0, out, x, pos, key, key_pos, *params, self.p.weight(norm, "gamma"), self.p.weight(norm, "beta")
        )
        return out

    def trajectories(self, module, name, features, width):
        if not self.p.fused:
            mode = self.modes(name == "plan", features)
            return self.branch(module, name + "_cls", mode, 1), self.branch(module, name + "_reg", mode, width, norm=False)
        rows = 18 if name == "plan" else 5400
        logits = Tensor(rows, 1)
        paths = Tensor(rows, width)
        inv = np.reciprocal(np.asarray(self.p.params["motion_priors"]["wavelength"]).ravel()[::2])
        weights, affine = mode_weights(self.p.params, module, name)
        outputs = []
        for branch in ("cls", "reg"):
            layer = f"{name}_{branch}_linear2"
            outputs.extend([self.packed_weight(module, layer + "_weight", 64), self.p.weight(module, layer + "_bias")])
        self.call(
            (predict_modes,),
            0,
            logits,
            paths,
            features,
            self.p.weight("motion_priors", name),
            self.p.constant("inverse_wavelength", inv),
            self.p.exports["det.classification.5"],
            self.p.exports["det.prediction.5"],
            self.p.constant((module, name, "tiles"), weights),
            self.p.constant((module, name, "affine"), affine),
            *outputs,
            rows,
            width,
        )
        return logits, paths

    def modes(self, ego, features):
        name = "plan" if ego else "motion"
        count = 18 if ego else 5400
        prior = self.p.weight("motion_priors", name)
        wave = self.p.weight("motion_priors", "wavelength")
        enc = "head.motion_plan_head." + name + "_anchor_encoder."
        x = self.op(
            "Modes",
            Tensor(count, 256),
            prior,
            wave,
            self.p.exports["det.classification.5"],
            self.p.exports["det.prediction.5"],
            limit=432,
        )
        x = self.norm(enc + "2", self.fc(enc + "0", x, relu=True))
        return self.op("Expand", Tensor(count, 256), self.fc(enc + "3", x), features)

    def build(self):
        self.tag = "history"
        t = self.p.exports
        old_status, new_status = self.p.history("status", 1, 10)
        old_tracks, tracks = self.p.history("tracks", 901, 4)
        old_hist, new_hist = self.p.history("features", 3604, 256)
        old_box, history_box = self.p.history("boxes", 3604, 11)
        ego, ego_box = self.ego(old_status)
        ego_pos = self.encode(ego_box)
        x = self.append(t["det.instance_feature"], ego)
        pos = self.append(t["det.anchor_embed"], ego_pos)
        boxes = self.append(t["det.prediction.5"], ego_box)
        if self.p.fused:
            hist, hpos, tracks = self.compact(x, boxes, pos)
        else:
            self.op("Tracks", tracks, t["det.classification.5"], t["det.instance_id"], old_tracks, self.p.pose)
            hist = self.op("History", Tensor(3604, 256), x, old_hist, tracks, self.p.pose)
            self.op("History", history_box, boxes, old_box, tracks, self.p.pose)
            hpos = self.encode(history_box)
        det_key, det_pos = self.selected("det", 50)
        det_key, det_pos = self.append(det_key, ego), self.append(det_pos, ego_pos)
        map_key, map_pos = self.selected("map", 10)
        for i in range(3):
            self.tag = f"motion.{i}"

            def layer(j, index=i):
                return f"head.motion_plan_head.layers.{index * 7 + j}"

            x = self.temporal(layer(0), x, pos, hist, hpos, tracks)
            x = self.cross(layer(1), layer(2), x, pos, det_key, det_pos)
            x = self.cross(layer(3), layer(4), x, pos, map_key, map_pos)
            x = self.fused(layer(5), layer(6), x) if self.p.optimized else self.norm(layer(6), self.ffn(layer(5), x))
        self.tag = "modes"
        if self.p.fused:
            # Only the post-attention ego feature replaces the queued observation.
            self.call((motion_rows,), 0, new_hist, new_hist, x, x, x, x, JOINT.index("Save"), 3604, 256, 0, 3603, 1)
        else:
            self.op("Save", new_hist, hist, x)
        both = self.add(x, pos)
        mod = "head.motion_plan_head.layers.21"
        for i, name in enumerate(("motion", "plan")):
            logits, paths = self.trajectories(mod, name, both, 12 if i else 24)
            self.results[f"joint.{i}.classification.0"] = logits
            self.results[f"joint.{i}.prediction.0"] = paths
        status = self.branch(mod, "plan_status", self.op("Last", Tensor(1, 256), both), 10, norm=False)
        self.op("Append", new_status, status, status)
        self.results["joint.1.status.0"] = status
        return self.finish()
