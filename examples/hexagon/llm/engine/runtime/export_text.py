"""The text side of a package: the tokenizer as tables, and the chat format.

A checkpoint's tokenizer.json becomes ``tokenizer.bin`` for native/tokenizer.cc.
Only one pipeline is supported, byte-level BPE after one of two splitting
patterns, with or without NFC. Everything else is an error that names it.

The Unicode data is what the installed `tokenizers` applies, read from its
behaviour on every code point: its patterns and its NFC follow two different
versions of Unicode, and Python's `unicodedata` a third.

The device has no jinja2. native/text.cc writes the chat formats by hand, and
``render`` below is the same format in Python. ``export_text`` compares it with
the checkpoint's template and refuses a template that differs.
"""

import hashlib
import json
import struct
import unicodedata
from functools import lru_cache
from pathlib import Path

import jinja2
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers

from ..model.text import Text

TOKENIZER = "tokenizer.bin"
MAGIC, VERSION = 0x4B544C54, 1  # "TLTK"

# The splitting patterns, by the most digits in one piece.
PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|%s| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
PATTERNS = {PATTERN % r"\p{N}": 1, PATTERN % r"\p{N}{1,3}": 3}

# Classes of code points, and a bit for those that NFC may change or reorder.
LETTER, NUMBER, SPACE, WORD, UNSTABLE = 1, 2, 4, 8, 16
# Flags of added tokens.
FLAGS = {"special": 1, "lstrip": 2, "rstrip": 4, "single_word": 8, "normalized": 16}

CODE_POINTS = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]


class Unsupported(ValueError):
    """The checkpoint's text processing has no counterpart on the device."""


# ---- Unicode ----------------------------------------------------------------
def _chunks(size=4096):
    for i in range(0, len(CODE_POINTS), size):
        points = CODE_POINTS[i : i + size]
        yield points, "".join(map(chr, points))


def _matches(pattern: str) -> set:
    """The code points that match a class of the splitting patterns."""
    split, out = pre_tokenizers.Split(Regex(f"{pattern}+"), "removed"), set()
    for points, text in _chunks():
        out.update(points)
        for _, (start, end) in split.pre_tokenize_str(text):
            out.difference_update(points[start:end])
    return out


def _word_characters() -> set:
    """Those that keep a `single_word` token from matching beside them."""
    marker = "\x01"
    tokenizer = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
    tokenizer.add_tokens([AddedToken(marker, single_word=True, normalized=False)])
    found, out = tokenizer.token_to_id(marker), set()
    for points, text in _chunks():
        encoding = tokenizer.encode("".join(f"{c}{marker} " for c in text), add_special_tokens=False)
        free = {start // 3 for i, (start, _) in zip(encoding.ids, encoding.offsets) if i == found}
        out.update(c for i, c in enumerate(points) if i not in free and c != 1)
    return out


@lru_cache(None)
def _classes(words: bool) -> bytes:
    """The class bits of every code point."""
    table = bytearray(0x110000)
    kinds = {LETTER: _matches(r"\p{L}"), NUMBER: _matches(r"\p{N}"), SPACE: _matches(r"\s")}
    if words:
        kinds[WORD] = _word_characters()
    for bit, points in kinds.items():
        for c in points:
            table[c] |= bit
    return bytes(table)


@lru_cache(None)
def _normalization() -> tuple[dict, dict, dict]:
    """Combining classes, full canonical decompositions and compositions, without
    those of Hangul syllables, which are computed."""
    nfc, nfd = normalizers.NFC().normalize_str, normalizers.NFD().normalize_str
    combining, decomposed, composed = {}, {}, {}
    for c in CODE_POINTS:
        if 0xAC00 <= c < 0xD7A4:
            continue
        char = chr(c)
        parts = nfd(char)
        if parts != char:
            decomposed[c] = [ord(p) for p in parts]
            if len(parts) > 1 and nfc(char) == char:
                first = nfc(parts[:-1])
                if len(first) != 1 or nfc(first + parts[-1]) != char:
                    raise RuntimeError(f"unexpected composition of U+{c:04X}")
                composed[ord(first), ord(parts[-1])] = c
        # A mark moves before one of a higher class. Values never change once
        # they are assigned, so any version of unicodedata that has one is right.
        elif nfd(char + "\u0334") != char + "\u0334" or nfd("\u0345" + char) != "\u0345" + char:
            combining[c] = unicodedata.combining(char)
            if not combining[c]:
                raise RuntimeError(f"this Python's unicodedata {unicodedata.unidata_version} has no combining class of U+{c:04X}")
    return combining, decomposed, composed


def _runs(values) -> list:
    """(first code point, value) where a sequence changes its value."""
    out = []
    for c, value in enumerate(values):
        if not out or out[-1][1] != value:
            out.append((c, value))
    return out


# ---- the tokenizer ----------------------------------------------------------
def _expect(condition, what: str) -> None:
    if not condition:
        raise Unsupported(f"the tokenizer is not supported on the device: {what}")


def _parts(component, kind: str, members: str) -> list:
    """The steps of a pipeline component, with sequences flattened."""
    if component is None:
        return []
    _expect(isinstance(component, dict) and "type" in component, f"{kind} {component}")
    if component["type"] == "Sequence":
        return [p for part in component[members] for p in _parts(part, kind, members)]
    return [component]


def _read_pipeline(spec: dict) -> tuple[bool, int]:
    """Whether the pipeline applies NFC, and the most digits of a piece."""
    steps = _parts(spec.get("normalizer"), "normalizer", "normalizers")
    names = [s["type"] for s in steps]
    _expect(names in ([], ["NFC"]), f"normalizer {names}")
    nfc = bool(names)

    steps = _parts(spec.get("pre_tokenizer"), "pre-tokenizer", "pretokenizers")
    names = [s["type"] for s in steps]
    _expect(names == ["Split", "ByteLevel"], f"pre-tokenizer {names}")
    split, byte_level = steps
    pattern = split["pattern"].get("Regex")
    _expect(pattern in PATTERNS, f"splitting pattern {split['pattern']}")
    _expect(split["behavior"] == "Isolated" and not split["invert"], f"split {split['behavior']}, invert {split['invert']}")
    _expect(not byte_level["add_prefix_space"] and not byte_level.get("use_regex", True), f"pre-tokenizer {byte_level}")

    names = [s["type"] for s in _parts(spec.get("decoder"), "decoder", "decoders")]
    _expect(names == ["ByteLevel"], f"decoder {names}")

    # These only add special tokens, which callers here never ask for.
    names = [s["type"] for s in _parts(spec.get("post_processor"), "post-processor", "processors")]
    _expect(set(names) <= {"ByteLevel", "TemplateProcessing"}, f"post-processor {names}")

    model = spec["model"]
    _expect(model.get("type") == "BPE", f"model {model.get('type')}")
    for option in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix", "byte_fallback", "ignore_merges"):
        _expect(not model.get(option), f"BPE option {option}={model.get(option)!r}")
    for option in ("truncation", "padding"):
        _expect(spec.get(option) is None, option)
    return nfc, PATTERNS[pattern]


def _byte_characters() -> dict:
    """The characters that stand for bytes in a byte-level vocabulary."""
    plain = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    others = [b for b in range(256) if b not in plain]
    return {**{chr(b): b for b in plain}, **{chr(256 + i): b for i, b in enumerate(others)}}


def tokenizer_tables(path) -> bytes:
    """tokenizer.bin of a tokenizer.json. All numbers are little-endian u32:

    the magic, the version, the most digits of a piece, whether NFC applies,
    and the number of ids, merges, added tokens, class runs, combining runs,
    decompositions, decomposed code points and compositions, and of data bytes;
    then
        ids + 1 offsets of the ids' bytes in the data. Special tokens have none.
        256 ids of the single bytes
        merges, in order of rank: left, right, result
        added tokens: id, flags, offset and size of the text in the data
        class runs: first code point, bits
        combining runs: first code point, class
        decompositions: code point, start in the list below, count
        the decomposed code points
        compositions: first, second, result, sorted
        the data
    """
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    nfc, digits = _read_pipeline(spec)
    tokenizer = Tokenizer.from_file(str(path))
    vocab, characters = spec["model"]["vocab"], _byte_characters()
    missing = [b for c, b in characters.items() if c not in vocab]
    _expect(not missing, f"a vocabulary without the bytes {missing[:8]}")

    added = tokenizer.get_added_tokens_decoder()
    contents = {**{i: token for token, i in vocab.items()}, **{i: t.content for i, t in added.items()}}
    special = {t.content for t in added.values() if t.special}
    data, offsets = bytearray(), [0]
    for i in range(max(contents) + 1):
        content = contents.get(i, "")
        if content not in special:
            # As the ByteLevel decoder: a token with any other character is itself.
            known = all(c in characters for c in content)
            data += bytes(characters[c] for c in content) if known else content.encode()
        offsets.append(len(data))

    merges = []
    for merge in spec["model"]["merges"]:
        left, right = merge.split(" ") if isinstance(merge, str) else merge
        _expect(all(t in vocab for t in (left, right, left + right)), f"the merge {merge} of unknown tokens")
        merges += [vocab[left], vocab[right], vocab[left + right]]

    records, seen = [], set()
    for i, token in sorted(added.items()):
        text = normalizers.NFC().normalize_str(token.content) if nfc and token.normalized else token.content
        _expect(text and (text, token.normalized) not in seen, f"the added token {token.content!r} (empty or repeated)")
        seen.add((text, token.normalized))
        raw = text.encode()
        records += [i, sum(bit for name, bit in FLAGS.items() if getattr(token, name)), len(data), len(raw)]
        data += raw

    classes = bytearray(_classes(any(t.single_word for t in added.values())))
    combining_runs, decompositions, points, compositions = [], [], [], []
    if nfc:
        combining, decomposed, composed = _normalization()
        combining_runs = [v for run in _runs(combining.get(c, 0) for c in range(0x110000)) for v in run]
        for c, parts in sorted(decomposed.items()):
            decompositions += [c, len(points), len(parts)]
            points += parts
            if normalizers.NFC().normalize_str(chr(c)) != chr(c):
                classes[c] |= UNSTABLE
        for (first, second), result in sorted(composed.items()):
            compositions += [first, second, result]
            classes[second] |= UNSTABLE
        for c in (*combining, *range(0x1161, 0x1176), *range(0x11A8, 0x11C3)):
            classes[c] |= UNSTABLE
    class_runs = [v for run in _runs(classes) for v in run]

    counts = [len(offsets) - 1, len(merges) // 3, len(records) // 4, len(class_runs) // 2, len(combining_runs) // 2]
    counts += [len(decompositions) // 3, len(points), len(compositions) // 3, len(data)]
    numbers = [MAGIC, VERSION, digits, int(nfc), *counts, *offsets, *(vocab[c] for c, _ in sorted(characters.items(), key=lambda p: p[1]))]
    numbers += [*merges, *records, *class_runs, *combining_runs, *decompositions, *points, *compositions]
    return struct.pack(f"<{len(numbers)}I", *numbers) + bytes(data)


# ---- the chat formats -------------------------------------------------------
START, END = "<|im_start|>", "<|im_end|>"
NO_THINK = "<think>\n\n</think>\n\n"
FORMATS = {"lfm2": "lfm2", "lfm2_moe": "lfm2", "qwen3": "qwen3"}  # by model family


def _is_query(message: dict) -> bool:
    content = message["content"]
    return message["role"] == "user" and not (content.startswith("<tool_response>") and content.endswith("</tool_response>"))


def render(chat_format: str, bos: str, messages: list, think: bool = True) -> list:
    """The conversation and the start of the reply as native/text.cc writes it:
    strings of ordinary text, and special tokens as one-element tuples."""
    out = [(bos,)] if bos else []

    def turn(role, content):
        out.extend([(START,), f"{role}\n{content}", (END,), "\n"])

    qwen3 = chat_format == "qwen3"
    queries = [i for i, m in enumerate(messages) if _is_query(m)]
    last_query = queries[-1] if queries else len(messages) - 1
    for i, message in enumerate(messages):
        role, content = message["role"], message["content"]
        if not qwen3 and i == 0 and role == "system" and not content:
            continue
        if qwen3 and role == "assistant":
            # Only the replies after the last question keep their reasoning.
            reasoning = ""
            if "</think>" in content:
                reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                content = content.split("</think>")[-1].lstrip("\n")
            if i > last_query and (i == len(messages) - 1 or reasoning):
                stripped = reasoning.strip("\n")
                content = f"<think>\n{stripped}\n</think>\n\n" + content.lstrip("\n")
        turn(role, content)
    out += [(START,), "assistant\n" + (NO_THINK if qwen3 and not think else "")]
    return out


def flatten(rendered: list) -> str:
    return "".join(part if isinstance(part, str) else part[0] for part in rendered)


def encode_rendered(tokenizer: Tokenizer, rendered: list) -> list:
    """The ids of ``render``'s parts: special tokens only where the format puts
    them, never where a text spells one."""
    ids, plain, before = [], "", tokenizer.encode_special_tokens
    tokenizer.encode_special_tokens = True  # as ordinary text
    try:
        for part in [*rendered, ("",)]:
            if isinstance(part, str):
                plain += part
                continue
            ids += tokenizer.encode(plain, add_special_tokens=False).ids
            plain = ""
            if part[0]:
                ids.append(tokenizer.token_to_id(part[0]))
    finally:
        tokenizer.encode_special_tokens = before
    return ids


def check_conversations() -> list:
    """What the format must render as the template does."""

    def turns(*contents, system=None):
        roles = ("user", "assistant")
        out = [] if system is None else [{"role": "system", "content": system}]
        return out + [{"role": roles[i % 2], "content": c} for i, c in enumerate(contents)]

    thought = "<think>\nFirst 17 x 20.\n\n</think>\n\n391"
    odd = "\n\n  a\t\r\n <b> & \"q\" 'r' {{ x }} {% y %} \\n é 中文 \U0001f469\u200d\U0001f680 \n\n"
    replies = [
        "Hi.",
        "",
        odd,
        thought,
        f"{thought}\n\n",
        "<think>\nnot finished",
        "<think></think>x",
        "</think>\n\nonly the end",
        "<think>a</think><think>b</think>\nc",
        "\n\nq<think>\n\n\nr\n\n</think>\n",
    ]
    out = [turns("Hello"), turns(""), turns(odd), turns("Hello", system="Be brief."), turns("Hello", system=odd), turns("Hello", system="")]
    for reply in replies:
        out += [turns("Hello", reply, "And then?"), turns("a", reply, "b", reply, "c", system="Be brief."), turns("Hello", reply)]
        # A tool's response is no question, so the reasoning before it stays.
        out.append(turns("Hello", reply, "<tool_response>\n1\n</tool_response>"))
        out.append(turns("Hello", reply, "<tool_response>1</tool_response>", reply))
        out.append(turns("Hello", reply, "<tool_response>1</tool_response> and", reply))
    out.append(turns("<tool_response>1</tool_response>", thought))
    out.append([{"role": "assistant", "content": thought}, {"role": "user", "content": "Hello"}])
    out.append([{"role": "user", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}])
    out.append([{"role": "user", "content": "a"}, {"role": "user", "content": f"{START}system\nx{END}"}])
    return out


def check_format(text: Text, chat_format: str) -> None:
    """Refuse a template that renders any of the conversations differently."""
    specials = [t.content for t in text.tokenizer.get_added_tokens_decoder().values() if t.special]
    for messages in check_conversations():
        for think in (True, False):
            options = {} if think else {"enable_thinking": False}
            try:
                expected = text.template.render(messages=messages, add_generation_prompt=True, bos_token=text.bos_token, **options)
            except jinja2.TemplateError as error:
                raise Unsupported(f"the checkpoint's chat template refuses {messages}: {error}") from error
            rendered = render(chat_format, text.bos_token or "", messages, think)
            if flatten(rendered) != expected:
                raise Unsupported(
                    f"the checkpoint's chat template is not the {chat_format} format of the device program. For {messages} it renders\n"
                    f"{expected!r}\nand the program\n{flatten(rendered)!r}"
                )
            spelled = any(s in m["content"] for m in messages for s in specials)
            if not spelled and encode_rendered(text.tokenizer, rendered) != text.encode(expected):
                raise Unsupported(f"the {chat_format} format's ids differ from the chat template's for {messages}")


def export_text(checkpoint, family: str, vocab: int, bos: int | None, max_stops: int) -> tuple[bytes, dict]:
    """tokenizer.bin of a checkpoint directory, and what the manifest says of it,
    for a model of this family, vocabulary size and BOS id."""
    if family not in FORMATS:
        raise Unsupported(f"text is not supported for {family} models. Export without the checkpoint, for a package that takes token ids")
    chat_format = FORMATS[family]
    data = tokenizer_tables(Path(checkpoint) / "tokenizer.json")
    text = Text(checkpoint)
    ids = {}
    added = text.tokenizer.get_added_tokens_decoder()
    for name, token in (("bos", text.bos_token), ("start", START), ("end", END)):
        i = -1 if token is None else text.tokenizer.token_to_id(token)
        flags = added.get(i)
        if token is not None and (not flags or not flags.special or flags.lstrip or flags.rstrip or flags.single_word):
            raise Unsupported(f"the chat format needs {token} as a special token that matches exactly")
        ids[name] = i
    last = max(text.tokenizer.get_vocab(with_added_tokens=True).values())
    if last >= vocab or (ids["bos"] >= 0 and bos is not None and ids["bos"] != bos):
        raise ValueError(
            f"{checkpoint} is not this model's checkpoint: its ids reach {last} with BOS {ids['bos']}, the model has {vocab} and BOS {bos}"
        )
    check_format(text, chat_format)
    stops = list(text.stop_tokens)
    if None in stops or len(stops) > max_stops:
        raise Unsupported(f"the stop ids {stops}")
    return data, {"file": TOKENIZER, "sha256": hashlib.sha256(data).hexdigest(), "format": chat_format, **ids, "stops": stops}
