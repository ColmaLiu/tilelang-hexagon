"""Pack a checkpoint into an RTN bundle while its shards come and go.

A checkpoint can be larger than the disk. ``pack_shards`` packs what the
shards present in the directory allow, straight to its place in the bundle,
and says which shards it no longer needs. Call it again whenever a shard has
arrived. The result is the bundle that ``bundle.write`` makes of the whole
checkpoint, byte for byte. A Qwen3-MoE's experts lie in records there, whose
pieces are written as they come.

    OUT.partial    the bundle, a sparse file until every entry is written
    OUT.progress   JSON: what has been written, and for which checkpoint

The progress names an entry only after the bundle's data has reached the
disk, so a run that was interrupted repeats some entries and loses none.
Neither file depends on the shards afterwards.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import torch

from ..model.config import Config
from ..model.reference import LazyWeights, _weight_name
from . import bundle
from .q4 import build_tensors, pack_entry, projections, stack_entry, stacks
from .q4_layout import GROUP, Q4Layout
from .rtn import rtn

INDEX = "model.safetensors.index.json"
SYNC_BYTES = 256 << 20  # written between two updates of the progress


class PresentWeights(LazyWeights):
    """The tensors of the shards that are in the directory now."""

    def __init__(self, path: str, shards: set):
        from safetensors import SafetensorError, safe_open

        self.dtype = torch.float32
        self.files, self.shards, self.unreadable = {}, set(), []
        for name in sorted(shards):
            file = Path(path) / name
            if not file.exists():
                continue
            try:
                with safe_open(file, "pt") as f:
                    keys = list(f.keys())
            except SafetensorError:  # still being copied
                self.unreadable.append(name)
                continue
            self.shards.add(name)
            self.files |= {_weight_name(key): (file, key) for key in keys}


class Piece(NamedTuple):
    """What is written at once, from the checkpoint tensors `keys`: entry
    `entry` of tensor `name`, with its scales if it is quantized."""

    name: str
    entry: int
    keys: list
    write: object  # (weights) -> an iterator of (tensor, byte offset in it, data)


def _pieces(c: Config, tensors: dict, quant: dict) -> Iterator[Piece]:
    def projection(p, e, layout):
        def write(weights):
            codes, scales = pack_entry(p, layout, [rtn(weights[k].float(), 4, GROUP) for k in p.keys[e]])
            if not bundle.scales_are_normal(scales):
                quant[p.name]["normal_scales"] = False
            yield p.name, e * codes.nbytes, codes
            yield p.name + ".scale", e * scales.nbytes, scales

        return write

    def stack(st, e):
        def write(weights):
            t = stack_entry(st, weights[st.keys[e]])
            yield st.name, e * t.nbytes, t

        return write

    def rows(name):
        """The head or the embedding, a span of rows at a time."""

        def write(_):
            at = 0
            for chunk in tensors[name][0]():
                yield name, at, chunk
                at += chunk.nbytes
            yield name + ".scale", 0, tensors[name + ".scale"][0]

        return write

    for p in projections(c):
        layout = Q4Layout.projection(len(p.keys), p.rows, p.cols, p.width)
        for e, keys in enumerate(p.keys):
            yield Piece(p.name, e, keys, projection(p, e, layout))
    yield Piece("head", 0, ["lm_head.weight"], rows("head"))
    yield Piece("embed", 0, ["model.embed_tokens.weight"], rows("embed"))
    for st in stacks(c):
        for e, key in enumerate(st.keys):
            yield Piece(st.name, e, [key], stack(st, e))
    key = "model.embedding_norm.weight"
    yield Piece("final_norm", 0, [key], lambda weights: iter([("final_norm", 0, weights[key])]))


def _shard_of(model: str) -> dict:
    """The shard of each of the checkpoint's tensors, by the reference's names."""
    index = Path(model) / INDEX
    if not index.exists():
        raise ValueError(f"packing shard by shard needs the checkpoint's {INDEX} in {model}")
    return {_weight_name(key): shard for key, shard in json.loads(index.read_text())["weight_map"].items()}


def _replace(path: str, text: str) -> None:
    with open(path + ".new", "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".new", path)


def pack_shards(model: str, out: str, report=print) -> bool:
    """Pack the entries of the bundle `out` whose tensors are in the shards
    present in `model`, and report what to delete and what is still needed.
    Returns whether the bundle is complete."""
    out = str(out)
    partial, progress = out + ".partial", out + ".progress"
    c = Config.from_hf(model)
    if c.tied or not c.is_qwen3:
        raise ValueError(f"packing shard by shard supports untied Qwen3 and Qwen3-MoE, not this {c.model_type} checkpoint")
    shard_of = _shard_of(model)
    weights = PresentWeights(model, set(shard_of.values()))
    tensors, quant = build_tensors(c, weights)
    # The pieces clear this where a scale is not normal. The header reserves
    # the longer false.
    header, reserved, size = bundle.declare(c.to_dict(), tensors, quant)
    start = bundle.data_offset(reserved)
    pieces = list(_pieces(c, tensors, quant))
    needed = {key for piece in pieces for key in piece.keys}
    if needed != shard_of.keys():
        missing, unknown = sorted(needed - shard_of.keys()), sorted(shard_of.keys() - needed)
        raise ValueError(f"{INDEX} does not match the config: it lacks {missing[:3]} and adds {unknown[:3]}")

    identity = json.loads(json.dumps({"config": c.to_dict(), "tensors": header["tensors"], "shards": shard_of}))
    done, irregular = set(), set()
    if os.path.exists(progress):
        state = json.loads(Path(progress).read_text())
        if state["identity"] != identity:
            raise ValueError(f"{progress} belongs to another checkpoint or bundle layout. Delete it and {partial} to start again")
        if not os.path.exists(partial):
            if not os.path.exists(out):
                raise ValueError(f"{progress} has no {partial}. Delete it to start again")
            os.unlink(progress)  # The last run stopped just after it renamed the bundle.
            report(f"{out} is complete")
            return True
        done = {(name, e) for name, entries in state["done"].items() for e in entries}
        irregular = set(state["irregular"])
    elif os.path.exists(partial):
        raise ValueError(f"{partial} has no {progress}. Delete it to start again")

    for name in quant:
        quant[name]["normal_scales"] = name not in irregular
    with open(partial, "r+b" if os.path.exists(partial) else "w+b") as f:
        f.truncate(size)

        def sync():
            f.flush()
            os.fsync(f.fileno())
            entries = {}
            for name, e in sorted(done):
                entries.setdefault(name, []).append(e)
            irregular = [name for name, q in quant.items() if not q["normal_scales"]]
            _replace(progress, json.dumps({"identity": identity, "done": entries, "irregular": irregular}))

        sync()  # An interrupted first run leaves both files.
        unsaved = 0
        for piece in pieces:
            if (piece.name, piece.entry) in done or not all(key in weights for key in piece.keys):
                continue
            written = {}
            for name, at, data in piece.write(weights):
                bundle.write_part(f, start, header["tensors"][name], at, data)
                written[name] = written.get(name, 0) + data.nbytes
            for name, n in written.items():
                t = header["tensors"][name]
                # Only the stacks have entries of their own.
                count = 1 if name.startswith(("head", "embed", "final_norm")) else t["shape"][0]
                if n * count != t["nbytes"]:
                    raise ValueError(f"entry {piece.entry} of {name} has {n} bytes, expected {t['nbytes'] // count}")
                unsaved += n
            done.add((piece.name, piece.entry))
            if unsaved >= SYNC_BYTES:
                sync()
                unsaved = 0
        complete = len(done) == len(pieces)
        if complete:
            bundle.write_header(f, header, reserved)
        sync()
    if complete:
        os.replace(partial, out)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(progress)
    _report(report, out, pieces, done, shard_of, weights)
    return complete


def _report(report, out, pieces, done, shard_of, weights):
    """Which shards can go, and for each that must stay, what it waits for."""
    waits = {}  # shard -> the shards that the pieces it still serves are read from
    for piece in pieces:
        if (piece.name, piece.entry) not in done:
            shards = {shard_of[key] for key in piece.keys}
            for shard in shards:
                waits.setdefault(shard, set()).update(shards - weights.shards)
    for name in weights.unreadable:
        report(f"skipped, incomplete: {name}")
    for name in sorted(weights.shards):
        if name not in waits:
            report(f"can be deleted: {name}")
        else:
            report(f"keep: {name}, until {', '.join(sorted(waits[name]))} is here too")
    for name in sorted(waits.keys() - weights.shards):
        report(f"still needed: {name}")
    report(f"{out}: {len(done)} of {len(pieces)} entries packed" + ("" if waits else ", complete"))
