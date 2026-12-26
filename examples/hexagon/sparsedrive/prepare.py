"""Prepare the public SparseDrive small stage 2 checkpoint for batch-one inference."""

import argparse
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F

from .image import configuration, image_graph


# The schedule and prepared names follow the upstream operation order.
ROUND = ("temp_gnn", "gnn", "norm", "deformable", "ffn", "norm", "refine")
ORDERS = {
    "det_head": ROUND[3:] + ROUND * 5,
    "map_head": ROUND[1:] + ROUND * 5,
    "motion_plan_head": ("temp_gnn", "gnn", "norm", "cross_gnn", "norm", "ffn", "norm") * 3 + ("refine",),
}


def pack(state=None, config=None):
    """Use shape-only tensors to derive the loader contract from the same layout."""

    def read(key, *shape):
        if state is None:
            return torch.empty(shape, dtype=torch.float32, device="meta")
        x = state.get(key)
        if not isinstance(x, torch.Tensor) or tuple(x.shape) != shape or x.dtype != torch.float32:
            raise ValueError(f"Expected FP32 {key} with shape {shape}")
        return x

    def conv(key, bn, n, c, k):
        w = read(key + ".weight", n, c, k, k)
        if bn:
            scale = read(bn + ".weight", n) * torch.rsqrt(read(bn + ".running_var", n) + 1e-5)
            w = w * scale[:, None, None, None]
            bias = read(bn + ".bias", n) - read(bn + ".running_mean", n) * scale
        else:
            bias = read(key + ".bias", n)
        w = w.flatten(1).half()
        return F.pad(w, (0, -w.size(1) % 128)), bias.half()

    def linear(key, n, k, *, bias=True):
        w = read(key + ".weight", n, k)
        b = read(key + ".bias", n) if bias else w.new_zeros(n)
        return dict(weight=F.pad(w.half(), (0, -k % 128, 0, -n % 64)), bias=F.pad(b, (0, -n % 64)))

    def norm(key, n=256):
        return dict(gamma=read(key + ".weight", n), beta=read(key + ".bias", n))

    def branch(key, name, n, *, regression=False, normalized=True):
        # Box and line regression have two pairs of hidden layers. Other
        # branches have two hidden layers with either one norm each or none.
        if regression:
            layers, norms = (0, 2, 5, 7, 10), (4, 9)
        elif normalized:
            layers, norms = (0, 3, 6), (2, 5)
        else:
            layers, norms = (0, 2, 4), ()
        for j, i in enumerate(layers):
            add(f"{name}_linear{j}", linear(f"{key}.{i}", n if i == layers[-1] else 256, 256))
        for j, i in enumerate(norms):
            add(f"{name}_norm{j}", norm(f"{key}.{i}"))

    backbone, fpn, modules, frame = {}, {}, {}, {}
    for layer in image_graph():
        pair = conv(layer.key, layer.norm, layer.outputs, layer.channels, layer.size)
        if layer.norm:
            name = layer.key.removeprefix("img_backbone.")
            if name == "conv1":
                name = "stem.conv1"
            else:
                stage, block, op = name.split(".")[:3]
                name = f"{stage}.block{block}.{op}"
            backbone[name] = pair
        else:
            fpn[layer.key + ".weight"], fpn[layer.key + ".bias"] = pair

    if state is not None:
        heads = config["model"]["head"]
        for name, order in ORDERS.items():
            if tuple(heads[name]["operation_order"]) != order:
                raise ValueError(f"Unexpected stage 2 operation order for {name}")
        points = heads["map_head"]["deformable_model"]["kps_generator"]
        heights = torch.tensor(points["fix_height"], dtype=torch.float32) + points["ground_height"]
    else:
        heights = torch.empty(5, device="meta", dtype=torch.float32)

    def add(prefix, tensors):
        out.update({prefix + "_" + k: v for k, v in tensors.items()})

    for name, order in ORDERS.items():
        root = "head." + name
        det, joint = name == "det_head", name == "motion_plan_head"
        for i, op in enumerate(order):
            key = f"{root}.layers.{i}"
            out = modules[key] = {}
            if op == "norm":
                out.update(norm(key))
            elif op == "ffn":
                width = 256 if joint else 512
                add("norm", norm(key + ".pre_norm", width))
                add("hidden", linear(key + ".layers.0.0", 2 * width, width))
                add("output", linear(key + ".layers.1", 256, 2 * width))
                add("identity", linear(key + ".identity_fc", 256, width))
            elif op == "deformable":
                gen = key + ".kps_generator"
                out["prior"] = read(gen + ".fix_scale", 7, 3) if det else heights
                add("camera0", linear(key + ".camera_encoder.0", 256, 12))
                add("camera1", linear(key + ".camera_encoder.3", 256, 256))
                add("norm0", norm(key + ".camera_encoder.2"))
                add("norm1", norm(key + ".camera_encoder.5"))
                add("logits", linear(key + ".weights_fc", 416 if det else 9600, 256))
                add("output", linear(key + ".output_proj", 256, 256))
                add("offset", linear(gen + ".learnable_fc", 18 if det else 600, 256))
            elif op == "refine":
                if joint:
                    for field, n in (("motion_cls", 1), ("motion_reg", 24), ("plan_cls", 1), ("plan_reg", 12), ("plan_status", 10)):
                        branch(f"{key}.{field}_branch", field, n, normalized=field.endswith("_cls"))
                else:
                    width = 11 if det else 40
                    out["regression_scale"] = read(key + ".layers.11.scale", width)
                    branch(key + ".layers", "regression", width, regression=True)
                    branch(key + ".cls_layers", "classification", 10 if det else 3)
                    if det:
                        branch(key + ".quality_layers", "quality", 2)
            else:
                width = 512 if det or (joint and op != "cross_gnn") else 256
                qkv = read(key + ".attn.in_proj_weight", 3 * width, width)
                bias = read(key + ".attn.in_proj_bias", 3 * width)
                for field, w, b in zip("qkv", qkv.chunk(3), bias.chunk(3), strict=True):
                    add(field, dict(weight=w.half(), bias=b))
                add("output", linear(key + ".attn.out_proj", width, width))
                if width == 512:
                    add("value_pre", linear(root + ".fc_before", width, 256, bias=False))
                    add("after", linear(root + ".fc_after", 256, width, bias=False))

    for name, n, d in (("det", 900, 11), ("map", 100, 40)):
        key = f"head.{name}_head.instance_bank."
        frame[name] = dict(feature=read(key + "instance_feature", n, 256)[None], anchor=read(key + "anchor", n, d)[None])

    def encoder(root, width, channels, blocks, *, last_norm=True):
        for i in range(blocks):
            frame[f"{root}.{3 * i}"] = linear(f"{root}.{3 * i}", width, channels if i == 0 else width)
            if last_norm or i + 1 < blocks:
                frame[f"{root}.{3 * i + 2}"] = norm(f"{root}.{3 * i + 2}", width)

    for field, width, channels in (("pos", 128, 3), ("size", 32, 3), ("yaw", 32, 2), ("vel", 64, 3)):
        encoder(f"head.det_head.anchor_encoder.{field}_fc", width, channels, 4)
    encoder("head.map_head.anchor_encoder.pos_fc", 256, 40, 2)
    motion = "head.motion_plan_head."
    for field in ("plan", "motion"):
        encoder(motion + field + "_anchor_encoder", 256, 256, 2, last_norm=False)
    queue = motion + "instance_queue."
    index = torch.arange(128, dtype=torch.float32)
    frame["motion_priors"] = dict(
        ego=read(queue + "ego_anchor", 1, 11).flatten(),
        motion=read(motion + "motion_anchor", 10, 6, 12, 2)[..., -1, :].contiguous(),
        plan=read(motion + "plan_anchor", 3, 6, 6, 2)[..., -1, :].reshape(18, 2).contiguous(),
        wavelength=10000 ** (2 * (index // 2) / 128),
    )
    for i in range(2):
        key = queue + "ego_feature_encoder."
        w, b = conv(key + str(2 * i), key + str(2 * i + 1), 256, 256, 3)
        frame[f"ego_conv_{i}"] = dict(weight=w, bias=b)
    return dict(image_backbone=backbone, fpn=fpn, modules=modules, frame_graph=frame)


@cache
def layout():
    return pack()


def validate(weights):
    """Check every name, shape and storage type before exposing pointers to kernels."""

    def check(value, expected, path):
        if isinstance(expected, dict):
            if not isinstance(value, dict) or value.keys() != expected.keys():
                raise ValueError(f"Unexpected keys in {path}")
            for k, item in expected.items():
                check(value[k], item, path + "." + k)
        elif isinstance(expected, tuple):
            if not isinstance(value, tuple) or len(value) != len(expected):
                raise ValueError(f"Expected weight and bias in {path}")
            for i, item in enumerate(expected):
                check(value[i], item, f"{path}.{i}")
        elif (
            not isinstance(value, torch.Tensor)
            or value.dtype != expected.dtype
            or value.shape != expected.shape
            or value.device.type != "cpu"
            or not value.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous CPU {expected.dtype} {tuple(expected.shape)} for {path}")

    check(weights, layout(), "tilelang_weights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.resolve() == args.checkpoint.resolve():
        parser.error("Use a separate destination for the prepared weights")
    torch.set_num_threads(1)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = pack(source["state_dict"], configuration(args.upstream))
    validate(weights)
    torch.save({"tilelang_weights": weights}, args.destination)
