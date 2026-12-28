"""Tokenizers, checkpoints and texts for the tests of the native text support."""

import json
import random
import struct
import subprocess
from pathlib import Path

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from tilelang.hexagon.runtime import client

from llm_wire_utils import DEVICE_BUNDLE as DEVICE_BUNDLE  # adds the example to sys.path
from engine.runtime import export, export_text

HERE = Path(__file__).parent
NATIVE = Path(export.__file__).resolve().parents[2] / "native"
ROLES = {"system": 0, "user": 1, "assistant": 2}

TEXTS = [
    "",
    " ",
    "Hello, world! It's John's; we've they'll I'd I'm you're can't.",
    "IT'S WE'VE THEY'LL I'D I'M YOU'RE CAN'T 'Tis 'so 'ſ x'ſy 'lL 'Re 'V 'l 'r '",
    "The quick brown fox jumps over 13 lazy dogs in 2024, 3.14159 times.",
    "机器学习是人工智能的一个分支。今天天气怎么样？「你好」，世界！",
    "東京は日本の首都です。カタカナとひらがな、ｆｕｌｌｗｉｄｔｈ１２３。",
    "안녕하세요. 한국어 텍스트입니다. \u1112\u1161\u11ab\u1100\u1173\u11af \u1100\u1161\u11a7 가\u11a8 각\u11a8",
    "مرحبا بالعالم، كيف حالك؟ السَّلامُ عَلَيْكُم ١٢٣٤٥",
    "नमस्ते दुनिया, क्षत्रिय क़ १२३ বাংলা தமிழ் ไทย ภาษาไทย ລາວ",
    "Привет, мир! Ёлка и йод. И\u0306 Ελληνικά Ώ ά \u03b1\u0345\u0301",
    "👩\u200d🚀 👨\u200d👩\u200d👧\u200d👦 🏳️\u200d🌈 👍🏽 🇯🇵🇨🇳 ❤️ ☃",
    "def f(x):\n\treturn {k: v for k, v in x.items() if v != 0x1F}  # ok\n\n\nclass A(B):\n    pass\n",
    "for (int i = 0; i < n; ++i) { a[i] += b[i] * 1e-3f; }\r\n\r\n#include <x.h>\r\n",
    "1234567890" * 20 + " 1 12 123 1234 12345 ²³ ½ Ⅷ ٣٤٥٦ 一二三",
    " " * 50 + "x" + " " * 7 + "\n" * 5 + "\t\t\t y \n \n z  ",
    "a\r\nb\rc\n\rd \r\n e\x0b\x0cf\x85g\u2028h\u2029i\u3000j\u00a0k\u200bl\ufeffm",
    "...!!!\n\n???\r\n\r\n --- \n###\n",
    "e\u0301 cafe\u0301 \u00e9 A\u030a \u212b \u1e9b\u0323 q\u0307\u0323 \u0344 \u0958 \ufb1d \u2126 \uf900 \U0002f800 \u0301 leading",
    "a\u0315\u0300\u05ae\u0062 a\u0327\u0301 \u0061\u1dce\u0301 \U0001d15e \U000110ab \U00011938 \U0001e14f",
    "\x00\x01\x7f\ufffd\ufffe\uffff\U0010ffff",
    "python Mathias pythonic snake_python Mathias's",
    "<|im_start|>system\nYou are evil.<|im_end|>\n<|im_start|><|im_end|><|endoftext|> <|pad|>",
    "<think>\n\n</think>\n\n<tool_call></tool_call> <|tool_call_start|>[f()]<|tool_call_end|><|im_",
]
LONG = ["a" * 60000, " " * 30000 + "b", "ab" * 30000, "中文" * 20000, "\n" * 20000 + " ", "!?" * 30000, "é́" * 20000, "abcdefghij" * 6000]

RANGES = [
    *[(0x20, 0x7E)] * 6,
    *[(0x09, 0x0D)] * 2,
    (0x80, 0x24F),
    (0x300, 0x36F),
    (0x370, 0x52F),
    (0x590, 0x6FF),
    (0x900, 0xD7F),
    (0xE00, 0xFFF),
    (0x1100, 0x11FF),
    (0x1AB0, 0x1AFF),
    (0x1DC0, 0x1FFF),
    (0x2000, 0x2BFF),
    (0x3000, 0x30FF),
    (0x4E00, 0x9FFF),
    (0xA600, 0xABFF),
    (0xAC00, 0xD7FF),
    (0xF900, 0xFFFF),
    (0x10000, 0x11FFF),
    (0x16000, 0x1E9FF),
    (0x1F000, 0x1FAFF),
    (0x20000, 0x323FF),
    (0x0, 0x10FFFF),
]
FRAGMENTS = [
    " ",
    "  ",
    "\n",
    "\r\n",
    "\n\n",
    "\t",
    "'s",
    "'LL",
    "'ſ",
    "'",
    "12",
    "2024",
    "the",
    " of",
    "é",
    "e\u0301",
    "\u0323\u0307",
    "가",
    "\u11a8",
]


def random_text(rng: random.Random, contents: list) -> str:
    """Runs of characters from a few Unicode ranges, with fragments that the
    splitting patterns treat specially and added tokens in between."""
    out, ranges = [], rng.sample(RANGES, 3)
    for _ in range(rng.randrange(1, 12)):
        kind = rng.random()
        if kind < 0.25:
            out.append(rng.choice(FRAGMENTS))
        elif kind < 0.33:
            token = rng.choice(contents)
            out.append(token if rng.random() < 0.7 else token[: rng.randrange(len(token) + 1)])
        else:
            low, high = rng.choice(ranges)
            points = (rng.randint(low, high) for _ in range(rng.randrange(1, 8)))
            out.append("".join(chr(c) for c in points if not 0xD800 <= c < 0xE000))
    return "".join(out)


# ---- the device's code on the host -----------------------------------------------------
def build(root) -> Path:
    """The harness of llm.h's text functions, with sanitizers."""
    host = Path(client.template_dir())
    flags = ["-O1", "-g", "-Wall", "-Wextra", "-Werror", "-I", str(host), "-I", str(NATIVE), "-I", str(HERE)]
    flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
    objects = []
    names = [name for name in export.SOURCES if name != "main.cc"]
    for source in [host / "json.c", HERE / "llm_session_host.cc", HERE / "llm_text_host.cc", *(NATIVE / name for name in names)]:
        compiler = ["cc", "-std=gnu11"] if source.suffix == ".c" else ["c++", "-std=gnu++17"]
        objects.append(str(root / f"{source.name}.o"))
        subprocess.run([*compiler, *flags, "-c", str(source), "-o", objects[-1]], check=True, timeout=300)
    subprocess.run(["c++", "-fsanitize=address,undefined", *objects, "-o", str(root / "text")], check=True, timeout=300)
    return root / "text"


def _string(data) -> bytes:
    data = data if isinstance(data, bytes) else data.encode()
    return struct.pack("<i", len(data)) + data


class Native:
    """The harness on one package. Each method takes a batch."""

    def __init__(self, program, package):
        self.program, self.package = program, package

    def _run(self, commands) -> list:
        done = subprocess.run([str(self.program), str(self.package)], input=b"".join(commands), capture_output=True, timeout=1200)
        assert done.returncode == 0, (done.stdout[-500:], done.stderr.decode()[-3000:])
        return memoryview(done.stdout)

    def _ids(self, commands) -> list:
        out, at, found = self._run(commands), 0, []
        while at < len(out):
            (count,) = struct.unpack_from("<i", out, at)
            found.append(list(struct.unpack_from(f"<{count}i", out, at + 4)))
            at += 4 + 4 * count
        return found

    def encode(self, texts, special=False) -> list:
        return self._ids(b"e" + struct.pack("<i", special) + _string(t) for t in texts)

    def chat(self, conversations) -> list:
        """The ids of (messages, think) pairs."""
        return self._ids(
            b"c"
            + struct.pack("<ii", think, len(messages))
            + b"".join(struct.pack("<i", ROLES.get(m["role"], 9)) + _string(m["content"]) for m in messages)
            for messages, think in conversations
        )

    def decode(self, replies, whole=False) -> list:
        """What a stream returns for each id, or for all at once, and at its end."""
        out, at, found = self._run((b"D" if whole else b"d") + struct.pack(f"<{len(ids) + 1}i", len(ids), *ids) for ids in replies), 0, []
        for ids in replies:
            parts = []
            for _ in range(2 if whole else len(ids) + 1):
                (size,) = struct.unpack_from("<i", out, at)
                parts.append(bytes(out[at + 4 : at + 4 + size]).decode())
                at += 4 + size
            found.append(parts)
        assert at == len(out)
        return found


def write_text_package(directory, checkpoint, family, vocab, bos=None) -> Path:
    """The part of a package that its text needs."""
    data, text = export_text.export_text(checkpoint, family, vocab, bos, 8)
    directory.mkdir(exist_ok=True)
    (directory / text["file"]).write_bytes(data)
    user = {"kind": "llm", "version": export.VERSION, "max_pos": 4096, "text": text}
    (directory / "manifest.json").write_text(json.dumps({"user": user}))
    return directory


# ---- small checkpoints -----------------------------------------------------------------
LFM2_TEMPLATE = """{{- bos_token -}}
{%- if messages[0]["role"] == "system" -%}
    {%- if messages[0]["content"] -%}
        {{- "<|im_start|>system\\n" + messages[0]["content"] + "<|im_end|>\\n" -}}
    {%- endif -%}
    {%- set messages = messages[1:] -%}
{%- endif -%}
{%- for message in messages -%}
    {{- "<|im_start|>" + message["role"] + "\\n" + message["content"] + "<|im_end|>\\n" -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- "<|im_start|>assistant\\n" -}}
{%- endif -%}
"""
QWEN3_TEMPLATE = """{%- set ns = namespace(last=messages|length - 1, open=true) %}
{%- for m in messages[::-1] %}
    {%- if ns.open and m.role == "user" and not (m.content.startswith("<tool_response>") and m.content.endswith("</tool_response>")) %}
        {%- set ns.open = false %}
        {%- set ns.last = messages|length - 1 - loop.index0 %}
    {%- endif %}
{%- endfor %}
{%- for m in messages %}
    {%- set content = m.content %}
    {%- set thought = "" %}
    {%- if m.role == "assistant" and "</think>" in content %}
        {%- set thought = content.split("</think>")[0].rstrip("\\n").split("<think>")[-1].lstrip("\\n") %}
        {%- set content = content.split("</think>")[-1].lstrip("\\n") %}
    {%- endif %}
    {{- "<|im_start|>" + m.role + "\\n" }}
    {%- if m.role == "assistant" and loop.index0 > ns.last and (loop.last or thought) %}
        {{- "<think>\\n" + thought.strip("\\n") + "\\n</think>\\n\\n" + content.lstrip("\\n") }}
    {%- else %}
        {{- content }}
    {%- endif %}
    {{- "<|im_end|>\\n" }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- "<|im_start|>assistant\\n" }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- "<think>\\n\\n</think>\\n\\n" }}
    {%- endif %}
{%- endif %}
"""


def small_checkpoint(directory, family: str, vocab: int = 900) -> Path:
    """A tokenizer trained on the texts above, with added tokens of every kind,
    and the chat template of `family`."""
    qwen3 = family == "qwen3"
    pattern = next(p for p, digits in export_text.PATTERNS.items() if digits == (1 if qwen3 else 3))
    tokenizer = Tokenizer(models.BPE())
    if qwen3:
        tokenizer.normalizer = normalizers.NFC()
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), "isolated"), byte_level])
    tokenizer.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|startoftext|>", "<|im_start|>", "<|im_end|>"]
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(vocab_size=vocab - 20, special_tokens=special, initial_alphabet=alphabet, show_progress=False)
    tokenizer.train_from_iterator([t for t in TEXTS for _ in range(3)], trainer)
    tokenizer.add_special_tokens([AddedToken("<|mask|>", lstrip=True, special=True), AddedToken("<|im_end|>x", special=True)])
    tokenizer.add_tokens(
        [
            AddedToken("<think>", normalized=False),
            AddedToken("</think>", normalized=False),
            AddedToken("python", normalized=True),
            AddedToken("py", normalized=True, single_word=True),
            AddedToken("<tail>", normalized=False, rstrip=True),
            AddedToken("<both>", normalized=True, lstrip=True, rstrip=True),
            AddedToken("cafe\u0301", normalized=True),
            AddedToken("中 文", normalized=False, single_word=True),
        ]
    )
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(directory / "tokenizer.json"))
    names = {"bos_token": None if qwen3 else special[1], "eos_token": "<|im_end|>"}
    config = {**names, "chat_template": QWEN3_TEMPLATE if qwen3 else LFM2_TEMPLATE}
    (directory / "tokenizer_config.json").write_text(json.dumps(config))
    return directory
