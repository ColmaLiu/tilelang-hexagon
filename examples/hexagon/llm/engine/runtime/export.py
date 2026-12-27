"""Export a Decoder's calls as a package that runs without Python.

The Decoder is built as for a device, on a Session that records its setup
(tilelang.hexagon.runtime.package). Its calls become programs, built by the
functions that make the live calls:

    decode         steps of the staged decode, up to CALL_STEPS a call. The forced
                   part of a prompt, and fixed-length generation.
    decode_stream  a token window, an event per prediction. LFM2 Q4's kernel runs
                   every step in one call, so it has no `decode`.
    prefill        batches of a prompt, up to CALL_STEPS a call. LFM2 Q4's kernel
                   takes the whole prompt. An adaptive kernel picks its batch from
                   the prompt's length: one program serves both.
    prefill_step   with overlapped prefill, a call of one batch, which takes strict
                   turns.
    prefill_groupN N batches through each layer of a pooled prefill.
    chat_save      the conv states to their checkpoint
    chat_restore   and back. Qwen3 has none.

The manifest's `user` object (``config``) tells a driver how to use them. With a
checkpoint, the package also holds its tokenizer (export_text.py).
"""

import hashlib
from bisect import bisect_right
from pathlib import Path

from tilelang.hexagon.runtime.client import Executable
from tilelang.hexagon.runtime.package import SETUP, FileSpec, Param, offline

from ..kernels.common import kv
from ..kernels.common.control import MAX_STOPS
from ..model.config import Config
from ..weights import bundle
from . import lfm_q4, stages
from .decoder import Decoder

BUNDLE = "bundle"
VERSION = 1
# Host writes beside the RoPE tables: layer kinds and zeroed conv states.
SMALL_WRITES = 4 << 20

NATIVE = Path(__file__).resolve().parents[2] / "native"
SOURCES = ("main.cc", "llm.cc", "decoder.cc", "text.cc", "tokenizer.cc", "manifest.cc", "sha256.cc")
# The program that generates from the package on the device.
DRIVER = Executable("llm", [NATIVE / name for name in SOURCES], [NATIVE])


def bundle_size(header: dict) -> int:
    """The size of the bundle that bundle.write makes with this header."""
    return header["data_offset"] + bundle.data_size(header)


def header_sha256(path: str, header: dict) -> str:
    """The digest of the bundle's bytes before its tensors, from the bundle or its header."""
    with open(path, "rb") as f:
        raw = f.read(header["data_offset"])
    if len(raw) != header["data_offset"]:
        raise ValueError(f"{path} holds {len(raw)} bytes of a {header['data_offset']}-byte header. Copy the bundle's first bytes again")
    return hashlib.sha256(raw).hexdigest()


def add_programs(d: Decoder) -> dict:
    """Add every program and view of `d`. Returns the names of the programs and
    of the conv states' views, which a driver zeroes to forget the context."""
    s, P = d.session, Param
    programs = []

    def add(name, call, **options):
        s.program(name, call, **options)
        programs.append(name)

    if d.staged:

        def steps(first, args, count=None, ring=False):
            count = P("steps") if count is None else count
            return lambda: stages.run_steps(s, d.stages, first, args, P("first"), count, ring=ring)

        add("decode", steps(0, d._staged_decode_args(P("pos0"), P("n_forced"))), max_steps=d.CALL_STEPS)
        add("decode_stream", lambda: d._staged_stream_call(P("pos0"), P("n_forced"), P("n_new"), P("steps")), max_steps=d.max_tokens - 1)
        if d.prefill_rows:
            ring = d.stages[0].prefill_control is not None
            args = d._staged_prefill_args(P("pos0"), P("n"))
            add("prefill", steps(d.prefill_first, args, ring=ring), max_steps=d.CALL_STEPS)
            for count in range(2, len(d._layer_slots) + 1):
                slots = d._layer_slots[:count]
                indices = [P(f"batch{i}") for i in range(count)]
                add(
                    f"prefill_group{count}",
                    lambda slots=slots, indices=indices: stages.run_layer_batches(s, d.stages, d.prefill_first, args, slots, indices),
                )
            if ring:
                add("prefill_step", steps(d.prefill_first, args, 1))
    else:
        add("decode_stream", lambda: lfm_q4.stream_call(s, d._q4_stream_buffers, P("pos0"), P("steps"), P("n_forced"), lambda event: None))
        if d.prefill_rows:
            add("prefill", lambda: d._q4_prefill_call(P("pos0"), P("n")))
    states = d._conv_buffers()
    if states:
        add("chat_save", lambda: d._copy_chat_conv(restore=False))
        add("chat_restore", lambda: d._copy_chat_conv(restore=True))

    for name in ("tokens", "sampling", "stops", "logits", "scores"):
        s.view(name, getattr(d, name))
    conv = [f"conv_state{i}" for i in range(len(states))]
    for name, state in zip(conv, states, strict=True):
        s.view(name, state)
    return {"programs": programs, "conv_states": conv}


def config(d: Decoder, path: str, exported: dict) -> dict:
    """What a driver must know to make the Decoder's calls."""
    c = d.c
    process, stage = d._control_stage() if d.staged else (0, 0)
    sliding = d.fp16 and c.window
    return {
        "kind": "llm",
        "version": VERSION,
        "family": c.model_type,
        # How the Decoder splits prompts depends on its kernels.
        "kernels": "q4" if not d.staged else "fp16" if d.fp16 else "stages",
        "vocab": c.vocab,
        "bos": -1 if c.bos is None else c.bos,
        "max_pos": d.max_pos,
        "max_tokens": d.max_tokens,
        "prefill_rows": d.prefill_rows or 0,
        "adaptive_prefill": bool(d.adaptive_prefill),
        "w8a8": bool(d.w8a8),
        # The positions that a sliding-window layer sees and that its cache
        # keeps, 0 without one. A chat checkpoint is valid while the turn
        # after it fits the difference.
        "window": c.window if sliding else 0,
        "ring": kv.ring(c) if sliding else 0,
        "call_steps": d.CALL_STEPS,
        "max_stops": MAX_STOPS,
        # Where the events of decode_stream come from.
        "control": {"process": process, "stage": stage, "tag": 0},
        "bundle": {"file": BUNDLE, "header_size": d.header["data_offset"], "header_sha256": header_sha256(path, d.header)},
        **exported,
    }


def check_weights(d: Decoder) -> None:
    """Every tensor comes from a bundle load or pool, never a copy in setup.bin."""
    loads = [record for record in d.session.setup if record["op"] == "load"]
    spans = [(r["start"], r["start"] + r["expect"]) for r in loads if r["file"] == BUNDLE]
    for r in d.session.setup:
        if r["op"] == "pool" and r["file"] == BUNDLE:
            for i in range(r["records"]):
                for piece in r["pieces"]:
                    at = r["start"] + i * r["stride"] + piece["offset"]
                    spans.append((at, at + piece["size"]))
    loaded = []  # disjoint [first, end) in order
    for first, end in sorted(spans):
        if loaded and first <= loaded[-1][1]:
            loaded[-1][1] = max(loaded[-1][1], end)
        else:
            loaded.append([first, end])
    for name, t in d.header["tensors"].items():
        for at, nbytes in bundle.spans(t, 0, t["nbytes"]):
            at += d.header["data_offset"]
            i = bisect_right(loaded, at, key=lambda span: span[0]) - 1
            if i < 0 or loaded[i][1] < at + nbytes:
                raise RuntimeError(f"the setup does not load all of {name} from the bundle")
    writes = {r["start"]: r for r in loads if r["file"] == SETUP}.values()
    tables = 2 * d.max_pos * d.c.head_dim * 4  # cos and sin, at most fp32 of all dimensions
    total = sum(r["size"] for r in writes)
    if total > tables + SMALL_WRITES:
        worst = max(writes, key=lambda r: r["size"])
        raise RuntimeError(
            f"{SETUP} would hold {total} bytes, {worst['size']} of them written to buffer {worst['id']}: a weight is not loaded"
        )


def export_decoder(
    header_path: str,
    device_bundle: str,
    out,
    *,
    checkpoint: str | None = None,
    worker_capacity: int | None = None,
    overwrite: bool = False,
    executable=DRIVER,
    verbose: bool = False,
    **options,
) -> None:
    """Write the package `out` of a Decoder with these `options`, for the
    environment's target. `header_path` is the bundle or its header. The device
    loads the weights from `device_bundle`. `checkpoint`, a directory with the
    tokenizer's files, adds text to the token ids that every package takes.
    `executable` is as for write_package."""
    if options.get("profile_prefill") or options.get("profile_decode"):
        raise ValueError("a package has no profiling. Use bench.py")
    header = bundle.read_header(header_path)
    extra, text = {}, {}
    if checkpoint is not None:  # refused before the long part
        from . import export_text  # needs tokenizers and jinja2

        c = Config.from_dict(header["config"])
        tables, text["text"] = export_text.export_text(checkpoint, c.model_type, c.vocab, c.bos, MAX_STOPS)
        extra[export_text.TOKENIZER] = tables
    files = {BUNDLE: FileSpec(device_bundle, bundle_size(header))}
    with offline(worker_capacity=worker_capacity, files=files):
        d = Decoder(header_path, device_bundle, stream_q4=True, **options)
        try:
            exported = add_programs(d)
            check_weights(d)
            user = {**config(d, header_path, exported), **text}
            d.session.write_package(out, user=user, extra=extra, overwrite=overwrite, executable=executable, verbose=verbose)
        finally:
            d.close()
