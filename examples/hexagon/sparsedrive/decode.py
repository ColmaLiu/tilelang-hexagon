"""Device ranking, trajectory integration and official collision rescoring."""

from pathlib import Path

import numpy as np

from .projection import rows_kernel
from .resident import Schedule, Tensor

DECODE = ["Rank", "Objects", "Trajectories", "Lines", "Paths", "EgoBoxes", "Collision", "Choose"]


def decoding_rows(workers):
    src = "".join(Path(__file__).with_name(name + ".h").read_text() for name in ("motion", "decode"))
    return rows_kernel(workers, ("sd_decode", src))


class Decoding(Schedule):
    def op(self, name, rows, cols, *inputs, serial=False):
        args = inputs + (inputs[0],) * (5 - len(inputs))
        y = Tensor(rows, cols)
        self.call((decoding_rows,), 0, y, *args, DECODE.index(name), 1 if serial else rows, cols, 0, 0, rows)
        return y

    def build(self):
        self.tag = "decoded"
        x = self.p.exports
        boxes = x["det.prediction.5"]
        motion = x["joint.0.prediction.0"]
        score = x["joint.0.classification.0"]
        tracks = self.p.state["tracks"][1]
        history = self.p.state["boxes"][1]
        rank = self.op("Rank", 300, 5, x["det.classification.5"], x["det.quality.5"], x["det.instance_id"], serial=True)
        objs = self.op("Objects", 301, 51, rank, boxes, history, tracks)
        traj = self.op("Trajectories", 300, 150, rank, boxes, motion, score)
        lines = self.op("Lines", 100, 42, x["map.classification.5"], x["map.prediction.5"], serial=True)
        paths = self.op("Paths", 18, 12, x["joint.1.prediction.0"])
        ego = self.op("EgoBoxes", 6, 30, paths, self.p.pose)
        flags = self.op("Collision", 900, 6, ego, boxes, score, motion, tracks)
        chosen = self.op("Choose", 1, 30, x["joint.1.classification.0"], paths, flags, self.p.pose)
        self.results = dict(rank=rank, objects=objs, traj=traj, lines=lines, paths=paths, chosen=chosen)
        return self.finish()


def unpack(values, length):
    """Restore the public shapes, including the growing queue axis."""
    if not 1 <= length <= 4:
        raise ValueError("Invalid queue length")
    rank = values["rank"]
    boxes = values["objects"]
    traj = values["traj"]
    lines = values["lines"]
    chosen = values["chosen"].ravel()
    history = boxes[:, 11:].reshape(301, 4, 10)[:, -length:]
    return dict(
        boxes_3d=boxes[:300, :10],
        scores_3d=rank[:, 1],
        labels_3d=rank[:, 2].astype(np.int64),
        cls_scores=rank[:, 4],
        instance_ids=rank[:, 3].view(np.int32).astype(np.int64),
        vectors=lines[:, :40].reshape(100, 20, 2),
        scores=lines[:, 40],
        labels=lines[:, 41].astype(np.int64),
        trajs_3d=traj[:, :144].reshape(300, 6, 12, 2),
        trajs_score=traj[:, 144:],
        planning=values["paths"].reshape(3, 6, 6, 2),
        planning_score=chosen[:18].reshape(3, 6),
        final_planning=chosen[18:].reshape(6, 2),
        anchor_queue=history[:300],
        period=boxes[:300, 10].astype(np.int64),
        ego_anchor_queue=history[300:],
        ego_period=boxes[300:, 10].astype(np.int64),
    )
