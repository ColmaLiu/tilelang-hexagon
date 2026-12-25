"""MoE experts as records of the bundle."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.model.tiny import tiny_lfm2_moe_decode, tiny_qwen3_moe  # noqa: E402
from engine.weights import bundle  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402

EXPERTS = ["moe.w13", "moe.w13.scale", "moe.w2", "moe.w2.scale"]
TINY = {"lfm2": tiny_lfm2_moe_decode, "qwen3": lambda: tiny_qwen3_moe(3)}


@pytest.fixture(scope="module", params=TINY)
def packed(request, tmp_path_factory):
    """A tiny model of each family, with its experts in records."""
    c, w = TINY[request.param]()
    path = str(tmp_path_factory.mktemp("expert_pool") / "tiny.bundle")
    return c, w, path, bundle.write(path, c.to_dict(), *build_tensors(c, w, expert_records=True))


def _stacked(tensors: dict) -> dict:
    return {name: t[:4] for name, t in tensors.items()}


def _bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint8).numpy().tobytes()


# ---- the file ---------------------------------------------------------------


def test_records_hold_each_expert_once(packed, tmp_path):
    c, w, path, header = packed
    E, r = c.moe.experts, header["records"]
    assert header == bundle.read_header(path)
    assert r["tensors"] == EXPERTS and r["count"] == len(c.moe_layers) * E
    assert r["stride"] % 4096 == 0 and (header["data_offset"] + r["offset"]) % 4096 == 0
    end = 0
    for name in EXPERTS:
        piece = r["pieces"][name]
        assert piece["offset"] == end and piece["offset"] % 128 == piece["nbytes"] % 128 == 0
        end += piece["nbytes"]
    assert end <= r["stride"] < end + 4096

    # The same tensors as in the stacked layout, whose header has no trace of records.
    tensors, quant = build_tensors(c, w, expert_records=True)
    stacked = str(tmp_path / "stacked.bundle")
    old = bundle.write(stacked, c.to_dict(), _stacked(tensors), quant)
    assert "records" not in old and all("stride" not in t for t in old["tensors"].values())
    for name in header["tensors"]:
        want = _bytes(bundle.read_tensor(stacked, old, name))
        assert _bytes(bundle.read_tensor(path, header, name)) == want, name
        assert _bytes(bundle.map_tensor(path, header, name)) == want, name
    raw = Path(path).read_bytes()
    assert len(raw) == header["data_offset"] + bundle.data_size(header)
    for e in (0, E + 1, r["count"] - 1):
        for name in EXPERTS:
            size = old["tensors"][name]["nbytes"] // r["count"]
            entry = bundle._read_bytes(stacked, old, name, e * size, size)
            at = header["data_offset"] + r["offset"] + e * r["stride"] + r["pieces"][name]["offset"]
            assert raw[at : at + size] == entry
    assert bundle.has_normal_scales(path, header) == bundle.has_normal_scales(stacked, old)
    ids = torch.tensor([11, 23, 19])
    assert BundleModel(path).generate(ids, 3) == BundleModel(stacked).generate(ids, 3)


def test_only_qwen3_moe_has_records_by_default():
    c, w = tiny_lfm2_moe_decode()
    assert "records" not in bundle.declare(c.to_dict(), *build_tensors(c, w))[0]
    c, w = tiny_qwen3_moe()
    assert "records" in bundle.declare(c.to_dict(), *build_tensors(c, w))[0]


def test_padded_pieces(tmp_path):
    """Entries of 100, 8 and 4100 bytes: pieces are padded to cache lines and records to pages."""
    torch.manual_seed(0)
    data = {name: torch.randint(-128, 128, (5, n), dtype=torch.int8) for name, n in (("a", 100), ("b", 8), ("c", 4100), ("d", 7))}
    tensors = {name: (t, "int8", tuple(t.shape), "row_major", *([True] if name != "d" else [])) for name, t in data.items()}
    path = str(tmp_path / "x.bundle")
    header = bundle.write(path, {}, tensors, {})
    r = header["records"]
    assert r["pieces"] == {"a": {"offset": 0, "nbytes": 128}, "b": {"offset": 128, "nbytes": 128}, "c": {"offset": 256, "nbytes": 4224}}
    assert r["stride"] == 8192 and header["tensors"]["d"]["offset"] == 5 * 8192
    for name, t in data.items():
        assert torch.equal(bundle.read_tensor(path, header, name), t) and torch.equal(bundle.map_tensor(path, header, name), t)
    with pytest.raises(ValueError, match="different numbers of entries"):
        bundle.declare({}, {**tensors, "e": (None, "int8", (4, 8), "row_major", True)}, {})


class _File:
    """A buffer whose loads read a local file."""

    def __init__(self, nbytes):
        self.data, self.offset, self.nbytes, self.requests = bytearray(nbytes), 0, nbytes, []

    def at(self, offset, nbytes):
        view = _File(0)
        view.data, view.offset, view.nbytes, view.requests = self.data, self.offset + offset, nbytes, self.requests
        return view

    def write(self, raw):
        self.data[self.offset : self.offset + len(raw)] = raw

    def load(self, path, start, piece=None, stride=None):
        self.requests.append((start, piece, stride))
        piece, stride = piece or self.nbytes, stride or 0
        raw = Path(path).read_bytes()
        got = b"".join(raw[start + i * stride :][:piece] for i in range(self.nbytes // piece))
        self.write(got)
        return len(got)


def test_loads_of_any_part(packed):
    """From the host and on the device, parts of a tensor in records are those of the stack."""
    _, _, path, header = packed
    t = header["tensors"]["moe.w13.scale"]
    entry, count = t["nbytes"] // t["shape"][0], t["shape"][0]
    want = _bytes(bundle.read_tensor(path, header, "moe.w13.scale"))
    for start, nbytes, requests in (
        (0, count * entry, 1),
        (3 * entry, 2 * entry, 1),
        (entry, entry, 1),
        (entry + 128, 256, 1),
        (entry - 128, 256, 2),
        (128, 3 * entry, 3),
    ):
        for device in (None, path):
            buf = _File(nbytes)
            bundle.load_bytes(buf, path, header, "moe.w13.scale", start, nbytes, device)
            assert buf.data == want[start : start + nbytes]
        assert len(buf.requests) == requests
