"""Packages of the LLM Decoder: its requests, and their templates."""

import hashlib
import os
import struct
import sys
from pathlib import Path

import pytest

from tilelang.hexagon.runtime import session
from tilelang.hexagon.runtime.package import load_package

from llm_wire_utils import DEVICE_BUNDLE, PLACEMENTS, digest, read_calls, target
from llm_wire_utils import headers as headers, no_kernels as no_kernels, wired as wired
from engine.runtime import export
from engine.runtime.decoder import Decoder
from engine.weights import bundle


def _ids(n, vocab, k=1):
    return [(7 * i + k) % vocab for i in range(n)]


def _exercise(d):
    """Every kind of call the Decoder makes. Returns the log of its setup and
    the log of the calls."""
    wire, vocab = d.session._sock, d.c.vocab
    wire.vocab = vocab
    # The tables' values depend on the host's libm.
    setup, wire.log = [w[:21] if w[0] == session._OP_WRITE else w for w in wire.log], []
    prompt = _ids(700, vocab)

    def stream(tokens, n_new, *args, **options):
        return [t for part in d.stream(tokens, n_new, *args, **options) for t in part]

    d.run(_ids(5, vocab), 3, 300, 5, 0.7, 9)
    d.generate(_ids(3, vocab), 4)
    stream(_ids(1300, vocab), 20, 0.5, 77)
    stream(_ids(2, vocab), 1)
    reply = stream(prompt, 30, reuse=True, stop_tokens=[wire.token(wire.predictions + 7)])
    # The plain LFM2 Q4 kernel is not scripted: it "decodes" zeros.
    assert len(reply) == (8 if d.staged or d._q4_stream_buffers else 30)
    stream([*prompt, *reply, *_ids(40, vocab, 3)], 10, reuse=True)
    stream(prompt, 6, reuse=True)  # shorter than the context
    stream([*prompt, *_ids(9, vocab, 5)], 6, reuse=True)  # from the checkpoint
    stream(_ids(2400, vocab, 2), 1, chunk=4)
    if d.prefill_rows or d.qwen3 or d.moe:
        d.prefill(_ids(1040, vocab), 64)
    if d.max_tokens > 128 * 129:
        d.prefill(_ids(128 * 129, vocab))
    d.score(_ids(150, vocab))
    return setup, wire.log


# Recorded before the Decoder's calls moved into functions that the export
# shares. A deliberate change of its requests must update them.
GOLDEN = {
    "qwen3": ("661d0e8c1f4c617c", "e781d41758820a31"),
    "qwen3 split": ("83f645f14ab0a97c", "506c453ec3cc4ca1"),
    "qwen3 domains": ("6b776ac6bbfba052", "4bd95968517d56a7"),
    "qwen3 streamed": ("3d052a786b18fd24", "e831713843651fad"),
    "qwen3 streamed kv": ("7f8c18d9c41d3a0a", "603b9c99d9598465"),
    "qwen3 overlap": ("737ede6280ac2b39", "46b862c667229ea4"),
    "qwen3 long overlap": ("899ee2d238db43fb", "5df8b4da27647b80"),
    "qwen3 pair": ("f9498db8bf9fc3f1", "dee71cfd320e33c9"),
    "qwen3 two pairs": ("a24b5f97009e48a9", "219ab7bdad7c8288"),
    "qwen3 forced": ("16666e480d965593", "3f7d7ece9de5b467"),
    "moe": ("641e6bae833ac71a", "e8069079bfb2d86b"),
    "moe split": ("a1b42827c73a112d", "2d7577d62fc1647c"),
    "moe domains": ("a1b42827c73a112d", "c312d15f1ef145ab"),
    "moe streamed": ("5a22894f575e19e7", "391c71423fc1eb79"),
    "moe pair": ("048f81d806242ee6", "3862837bb7e01faa"),
    "moe two pairs": ("6c032ad3c297e62b", "7d767679febd9b52"),
    "moe 512": ("ac42c3c7b4482b3e", "ed3035c69b9dffc9"),
    "moe forced": ("de6e623231777544", "f3f8d2731fc071c1"),
    "lfm2 fp16": ("f44f0dbdb02068b0", "8f497bd05c8f507f"),
    "lfm2 fp16 split": ("8c51154a7cac1718", "07387eda5d1f40ce"),
    "lfm2 fp16 forced": ("8135caefa523c1d3", "460c45133abc6391"),
    "lfm3 fp16": ("f26c295e3f0c53bf", "ac35fb523cf58475"),
    "lfm3 fp16 split": ("938abe8bffcaef7b", "9046b87987e77715"),
    "lfm2 q4": ("4b6b769c477932fa", "39e1d497080fa67b"),
    "lfm2 q4 512": ("caf2676446d80c14", "39e1d497080fa67b"),
    "lfm2 q4 4-bit": ("2f9837d211bde5bf", "6e0a7627960a770b"),
    "lfm2 q4 forced": ("2f9837d211bde5bf", "9073dfdb415dc16e"),
    "lfm2 q4 plain": ("51ba2d4d123b3d4a", "865692aa0e84c904"),
}


@pytest.mark.parametrize("name", PLACEMENTS)
def test_live_requests_are_unchanged(name, wired, headers, monkeypatch):
    model, arch, options = PLACEMENTS[name]
    with target(monkeypatch, arch):
        d = Decoder(headers(model), DEVICE_BUNDLE, **options)
        found = tuple(map(digest, _exercise(d)))
        d.close()
    print(f'    "{name}": {found},')
    assert found == GOLDEN[name]


# ---- packages -----------------------------------------------------------------------
EXPORTED = [name for name in PLACEMENTS if name != "lfm2 q4 plain"]


def _export(name, headers, out, **options):
    model, _, placement = PLACEMENTS[name]
    options = {k: v for k, v in {**placement, **options}.items() if k != "stream_q4"}
    export.export_decoder(headers(model), DEVICE_BUNDLE, out, executable=False, **options)
    return load_package(out)


def _open_live(name, headers, options=None):
    """A Decoder that has allocated its lazy buffers in the package's order."""
    model, _, placement = PLACEMENTS[name]
    options = options or placement
    d = Decoder(headers(model), DEVICE_BUNDLE, **options)
    setup = list(d.session._sock.log)
    d.session._sock.vocab = d.c.vocab
    list(d.stream([1], 1))  # the schedule page of dynamic calls
    d._copy_chat_conv(restore=False)  # the chat checkpoint
    d.reset()
    d.session._sock.log.clear()
    d.session._sock.predictions = 0
    return d, setup


@pytest.mark.parametrize("arch, family, rows", [("v73", "lfm2", 128), ("v79", "lfm2", 128), ("v79", "qwen3", None), ("v73", "qwen3", 128)])
def test_pool_export(arch, family, rows, no_kernels, tmp_path, monkeypatch):
    from engine.model.tiny import tiny_lfm2_moe_decode, tiny_qwen3_moe
    from engine.weights.q4 import build_tensors

    c, w = tiny_lfm2_moe_decode() if family == "lfm2" else tiny_qwen3_moe()
    slots = 3 * c.moe.top_k
    path = str(tmp_path / "model")
    header = bundle.write(path, c.to_dict(), *build_tensors(c, w, expert_records=True))
    # The stand-in for lowering has no kernel bodies. Keep the pool marker.
    lower = session.lower_kernels

    def kernels(*args, **kwargs):
        return [(name, "tl_pool_request(", params, out) for name, _, params, out in lower(*args, **kwargs)]

    monkeypatch.setattr(session, "lower_kernels", kernels)
    with target(monkeypatch, arch):
        export.export_decoder(
            path,
            DEVICE_BUNDLE,
            tmp_path / "package",
            max_pos=256,
            max_tokens=256,
            expert_pool=slots * header["records"]["stride"],
            processes=2,
            prefill_rows=rows,
            executable=False,
        )
    package = load_package(tmp_path / "package")
    pools = sorted((r for r in package.manifest["setup"] if r["op"] == "pool"), key=lambda r: r["start"])
    assert len(pools) == 2 and {r["process"] for r in pools} == {0, 1}
    record = header["records"]
    at = header["data_offset"] + record["offset"]
    for r in pools:
        assert r["file"] == "bundle" and r["start"] == at and r["stride"] == record["stride"]
        assert [(p["offset"], p["size"]) for p in r["pieces"]] == [(p["offset"], p["nbytes"]) for p in record["pieces"].values()]
        at += r["records"] * r["stride"]
    assert sum(r["records"] for r in pools) == record["count"]
    assert sum(r["slots"] for r in pools) == slots
    assert {"decode", "decode_stream"} <= package.programs.keys()
    assert ("prefill" in package.programs) == (rows is not None)


@pytest.mark.parametrize("name", EXPORTED)
def test_a_package_holds_the_live_setup_and_calls(name, wired, headers, monkeypatch, tmp_path):
    """Its setup leaves the buffers as the Decoder's, and its programs make
    every request that the Decoder makes."""
    model, arch, options = PLACEMENTS[name]
    with target(monkeypatch, arch):
        p = _export(name, headers, tmp_path / "package")
        d, setup = _open_live(name, headers)
    user, header = p.manifest["user"], bundle.read_header(headers(model))

    # A host write became a load of the same bytes from setup.bin.
    data = (tmp_path / "package" / "setup.bin").read_bytes()
    recorded = []
    for record in p.manifest["setup"]:
        wire = p.request(record)
        if record["op"] == "load":
            path = b"" if record["file"] == "setup.bin" else DEVICE_BUNDLE.encode()
            wire += struct.pack("<I", len(path)) + path
            if not path:
                at, size = record["start"], record["size"]
                wire = struct.pack("<BiQQ", session._OP_WRITE, record["id"], record["offset"], size) + data[at : at + size]
        recorded.append(wire)
    late = recorded[len(setup) :]
    assert recorded[: len(setup)] == setup
    assert len(late) == (2 if user["conv_states"] else 1) and all(wire[0] == session._OP_ALLOC for wire in late)

    setup, log = _exercise(d)
    used = {call[1] for call in read_calls(p, log) if call[0] == "run"}
    assert used == set(user["programs"]) == set(p.programs)
    d.close()

    c = d.c
    assert (user["vocab"], user["max_pos"], user["max_tokens"]) == (c.vocab, options["max_pos"], options["max_tokens"])
    assert user["bundle"]["header_sha256"] == hashlib.sha256(Path(headers(model)).read_bytes()).hexdigest()
    assert p.manifest["files"] == [{"name": "bundle", "path": DEVICE_BUNDLE, "size": export.bundle_size(header)}]
    assert len(data) < options["max_pos"] * 1024 + (1 << 20)  # the RoPE tables
    stream = p.programs["decode_stream"].record
    assert stream["reply"] == "dynamic" and user["control"]["stage"] == stream["stages"] - 1
    assert user["control"]["stage"] in next(q["stages"] for q in stream["processes"] if q["process"] == user["control"]["process"])
    assert (user["ring"] > user["window"] > 0) == (model == "lfm3 fp16")


def test_programs_by_family(wired, headers, monkeypatch, tmp_path):
    chat = ["chat_save", "chat_restore"]
    expected = {
        "qwen3": ["decode", "decode_stream", "prefill"],
        "qwen3 overlap": ["decode", "decode_stream", "prefill", "prefill_step"],
        "moe forced": ["decode", "decode_stream", *chat],
        "lfm3 fp16": ["decode", "decode_stream", "prefill", *chat],
        "lfm2 q4": ["decode_stream", "prefill", *chat],
        "lfm2 q4 forced": ["decode_stream", *chat],
    }
    for name, programs in expected.items():
        with target(monkeypatch, PLACEMENTS[name][1]):
            assert _export(name, headers, tmp_path / name).manifest["user"]["programs"] == programs


def test_a_weight_in_the_setup_is_an_error(wired, headers, monkeypatch, tmp_path):
    load = bundle.load_bytes

    def written(buf, path, header, name, start, nbytes, device_path=None):
        if name == "ffn.w2":
            buf.write(os.urandom(nbytes))
        else:
            load(buf, path, header, name, start, nbytes, device_path)

    monkeypatch.setattr(bundle, "load_bytes", written)
    with target(monkeypatch, "v79"), pytest.raises(RuntimeError, match="does not load all of ffn.w2 from the bundle"):
        _export("qwen3", headers, tmp_path / "package")

    def twice(buf, path, header, name, start, nbytes, device_path=None):
        load(buf, path, header, name, start, nbytes, device_path)
        if name == "ffn.w13":
            buf.write(os.urandom(nbytes))

    monkeypatch.setattr(bundle, "load_bytes", twice)
    with target(monkeypatch, "v79"), pytest.raises(RuntimeError, match=r"setup.bin would hold \d+ bytes, \d+ of them written to buffer"):
        _export("qwen3", headers, tmp_path / "package")
    assert not (tmp_path / "package").exists()


def test_export_rejects(wired, headers, monkeypatch, tmp_path):
    with target(monkeypatch, "v79"):
        for option in ("profile_prefill", "profile_decode"):
            with pytest.raises(ValueError, match="no profiling"):
                _export("qwen3", headers, tmp_path / "package", **{option: True})
        with pytest.raises(ValueError, match="workers"):
            _export("qwen3", headers, tmp_path / "package", worker_capacity=4)
        short = tmp_path / "short.header"
        raw = Path(headers("qwen3")).read_bytes()
        end = 16 + struct.unpack_from("<Q", raw, 8)[0]
        short.write_bytes(raw[:end])
        with pytest.raises(ValueError, match="Copy the bundle's first bytes again"):
            export.export_decoder(str(short), DEVICE_BUNDLE, tmp_path / "package", executable=False, max_pos=256, max_tokens=256)


def test_a_checkpoint_adds_its_text(wired, headers, monkeypatch, tmp_path):
    from llm_text_utils import small_checkpoint

    checkpoint = small_checkpoint(tmp_path / "checkpoint", "lfm2")
    with target(monkeypatch, "v79"):
        p = _export("moe", headers, tmp_path / "package", checkpoint=str(checkpoint))
        text = p.manifest["user"]["text"]
        data = (tmp_path / "package" / text["file"]).read_bytes()
        assert text.pop("sha256") == hashlib.sha256(data).hexdigest()
        assert text == {"file": "tokenizer.bin", "format": "lfm2", "bos": 1, "start": 2, "end": 3, "stops": [3]}
        with pytest.raises(ValueError, match="text is not supported for lfm3 models"):
            _export("lfm3 fp16", headers, tmp_path / "other", checkpoint=str(checkpoint))
        assert not (tmp_path / "other").exists()
        assert "text" not in _export("moe", headers, tmp_path / "ids").manifest["user"]


# ---- the command line ----------------------------------------------------------------
EXAMPLES = Path(export.__file__).resolve().parents[2]


def test_command_line(headers, monkeypatch, tmp_path, capsys):
    sys.path.insert(0, str(EXAMPLES))
    module = __import__("export")
    calls = []

    def exported(path, device, out, **options):
        calls.append((path, device, out, options, {k: os.environ.get(k) for k in ("HEXAGON_DSP_ARCH", "TILELANG_HEXAGON_HLOS")}))
        os.mkdir(out)

    monkeypatch.setattr(module, "export_decoder", exported)
    for name in ("HEXAGON_DSP_ARCH", "TILELANG_HEXAGON_HLOS", "TILELANG_HEXAGON_ELF_CRC", "TILELANG_HEXAGON_LEGACY_COMPUTE_RES"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["export.py", "h", "--device-bundle", "/d", *arguments])
        module.main()

    run("--out", str(tmp_path / "a"), "--target", "v79", "--processes", "2", "--max-pos", "1024", "--no-w8a8")
    shared = {"checkpoint": None, "worker_capacity": None, "overwrite": False, "executable": module.DRIVER, "verbose": False}
    placement = {"max_pos": 1024, "max_tokens": 1024, "processes": 2, "w8a8": False, "prefill_workers": None, "prefill_rows": "auto"}
    android, linux = (dict(zip(("HEXAGON_DSP_ARCH", "TILELANG_HEXAGON_HLOS"), v)) for v in (("v79", "android"), ("v73", "linux")))
    assert calls == [("h", "/d", str(tmp_path / "a"), {**shared, **placement}, android)]
    monkeypatch.delenv("TILELANG_HEXAGON_LINUX_RPC_LIB_DIR", raising=False)
    with pytest.raises(SystemExit):
        run("--out", str(tmp_path / "b"), "--target", "v73")
    assert "LINUX_RPC_LIB_DIR" in capsys.readouterr().err
    monkeypatch.setenv("TILELANG_HEXAGON_LINUX_RPC_LIB_DIR", "/bsp")
    monkeypatch.setenv("TILELANG_HEXAGON_ELF_CRC", "0")
    run(
        "--out",
        str(tmp_path / "b"),
        "--target",
        "v73",
        "--tensor-parallel",
        "--worker-capacity",
        "4",
        "--overwrite",
        "--tool",
        "--checkpoint",
        "/c",
    )
    assert (
        calls[1][4] == linux
        and calls[1][3]["tensor_parallel"]
        and calls[1][3]["worker_capacity"] == 4
        and calls[1][3]["executable"] is True
        and calls[1][3]["overwrite"]
        and calls[1][3]["checkpoint"] == "/c"
    )
    assert os.environ["TILELANG_HEXAGON_ELF_CRC"] == "0" and os.environ["TILELANG_HEXAGON_LEGACY_COMPUTE_RES"] == "1"
    with pytest.raises(SystemExit):
        run("--out", "c", "--profile-prefill")
