"""Build the calibration views and ordered runner inputs from nuScenes mini."""

import argparse
import json
from pathlib import Path

import numpy as np

from .image import CAMERAS, RGB_MEAN, RGB_STD, configuration

# nuScenes devkit mini_train and mini_val, without the scene- prefix.
TRAIN = ("0061", "0553", "0655", "0757", "0796", "1077", "1094", "1100")
VAL = ("0103", "0916")


def load_frame(path):
    with np.load(path, allow_pickle=False) as f:
        meta = {key: f["input.img_metas.0." + key] for key in ("T_global", "T_global_inv", "timestamp")}
        keys = ("img", "timestamp", "projection_mat", "image_wh", "gt_ego_fut_cmd")
        return dict(img_metas=[meta], **{key: f["input." + key] for key in keys})


def geometry(config):
    aug = config["data_aug_conf"]
    h, w = aug["H"], aug["W"]
    height, width = aug["final_dim"]
    resize = max(height / h, width / w)
    size = int(w * resize), int(h * resize)
    x = (size[0] - width) // 2
    y = int((1 - np.mean(aug["bot_pct_lim"])) * size[1]) - height
    transform = np.diag([resize, resize, 1.0, 1.0])
    transform[:2, 2] = -x, -y
    return size, (x, y, x + width, y + height), transform


def command(lateral):
    direction = 0 if lateral >= 2 else 1 if lateral <= -2 else 2
    return np.eye(3, dtype=np.float32)[[direction]]


def generate(root, output, config):
    import cv2
    from PIL import Image
    from pyquaternion import Quaternion

    cv2.setNumThreads(1)
    size, crop, transform = geometry(config)
    norm = config["img_norm_cfg"]
    if (
        (size, crop) != ((704, 396), (0, 140, 704, 396))
        or not norm["to_rgb"]
        or not (np.array_equal(np.float32(norm["mean"]), RGB_MEAN) and np.array_equal(np.float32(norm["std"]), RGB_STD))
    ):
        raise ValueError("Expected the small stage 2 test pipeline")

    def table(name):
        return json.loads((root / "v1.0-mini" / (name + ".json")).read_bytes())

    scenes = {row["name"]: row for row in table("scene")}
    samples = {row["token"]: row for row in table("sample")}
    cameras = ["CAM_" + cam.upper() for cam in CAMERAS]
    sensors = {}
    for row in table("sample_data"):
        channel = Path(row["filename"]).parent.name
        if row["is_key_frame"] and (channel in cameras or channel == "LIDAR_TOP"):
            sensors[row["sample_token"], channel] = row

    def sequence(scene):
        token = scenes["scene-" + scene]["first_sample_token"]
        while token:
            yield token
            token = samples[token]["next"]

    def image(token, channel):
        path = root / sensors[token, channel]["filename"]
        bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.shape != (900, 1600, 3):
            raise ValueError(f"Expected a 900x1600 camera image at {path}")
        resized = np.array(Image.fromarray(bgr).resize(size).crop(crop), dtype=np.float32)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        cv2.subtract(rgb, RGB_MEAN[None].astype(np.float64), rgb)
        cv2.multiply(rgb, 1 / RGB_STD[None].astype(np.float64), rgb)
        return rgb

    for scene in TRAIN:
        tokens = list(sequence(scene))
        for fraction in (4, 1, 3, 7):
            token = tokens[len(tokens) * fraction // 8]
            folder = output / "cal" / ("" if fraction == 4 else str(fraction))
            folder.mkdir(parents=True, exist_ok=True)
            for i, channel in enumerate(cameras):
                image(token, channel).astype("<f4", copy=False).tofile(folder / f"cal_{scene}_{i}.raw")

    calibration = {row["token"]: row for row in table("calibrated_sensor")}
    poses = {row["token"]: row for row in table("ego_pose")}

    def pose(row):
        matrix = Quaternion(row["rotation"]).transformation_matrix
        matrix[:3, 3] = row["translation"]
        return matrix

    def world(token, channel="LIDAR_TOP"):
        record = sensors[token, channel]
        return pose(poses[record["ego_pose_token"]]) @ pose(calibration[record["calibrated_sensor_token"]])

    frames = output / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    validation = [t for scene in VAL for t in sequence(scene)]
    for i, token in enumerate(sorted(validation, key=lambda t: samples[t]["timestamp"])):
        lidar = world(token)
        inverse = np.linalg.inv(lidar)
        future = token
        for _ in range(config["ego_fut_ts"]):
            future = samples[future]["next"] or future
        lateral = (inverse @ world(future))[0, 3]
        projections, views = [], []
        for channel in cameras:
            camera = calibration[sensors[token, channel]["calibrated_sensor_token"]]
            intrinsic = np.eye(4)
            intrinsic[:3, :3] = camera["camera_intrinsic"]
            projections.append(transform @ intrinsic @ np.linalg.inv(world(token, channel)) @ lidar)
            views.append(image(token, channel))
        time = samples[token]["timestamp"] / 1e6
        inputs = {
            "input.token": token,
            "input.img": np.stack(views).transpose(0, 3, 1, 2)[None],
            "input.timestamp": np.array([time]),
            "input.img_metas.0.timestamp": time,
            "input.img_metas.0.T_global": lidar,
            "input.img_metas.0.T_global_inv": inverse,
            "input.projection_mat": np.array([projections], dtype=np.float32),
            "input.image_wh": np.tile(np.array([704, 256], dtype=np.float32), (1, 6, 1)),
            "input.gt_ego_fut_cmd": command(lateral),
        }
        np.savez(frames / f"{i:03}.npz", **inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.root, args.output, configuration(args.upstream))
