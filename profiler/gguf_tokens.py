"""Read and decode a GGUF vocabulary in the profiler without an inference runtime."""

import codecs
import re
import struct
from pathlib import Path

_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_PRINTABLE = [*range(33, 127), *range(161, 173), *range(174, 256)]
_GPT2 = {chr(c): c for c in _PRINTABLE}
_GPT2.update({chr(256 + i): c for i, c in enumerate(c for c in range(256) if c not in _GPT2.values())})
_BYTE = re.compile(r"<0x([0-9a-fA-F]{2})>")


class VocabularyError(ValueError):
    """Malformed or missing GGUF vocabulary metadata."""


def _vocabulary(path: Path):
    with path.open("rb") as file:
        def read(size):
            data = file.read(size)
            if len(data) != size:
                raise VocabularyError("GGUF metadata ends early")
            return data

        def number(width):
            return int.from_bytes(read(width), endian)

        def string():
            return read(number(8)).decode("utf-8")

        def skip(kind):
            if kind == 8:
                file.seek(number(8), 1)
            elif kind == 9:
                inner, count = number(4), number(8)
                if inner in _FIXED:
                    file.seek(count * _FIXED[inner], 1)
                else:
                    for _ in range(count):
                        skip(inner)
            elif kind in _FIXED:
                file.seek(_FIXED[kind], 1)
            else:
                raise VocabularyError(f"Unknown GGUF metadata type {kind}")

        magic = read(4)
        if magic != b"GGUF":
            raise VocabularyError("Not a GGUF model")
        version = read(4)
        endian = "little" if version[0] else "big"
        if int.from_bytes(version, endian) not in (2, 3):
            raise VocabularyError("Unsupported GGUF version")
        number(8)  # tensor count
        model, tokens, types = "", [], []
        for _ in range(number(8)):
            key, kind = string(), number(4)
            if key == "tokenizer.ggml.model" and kind == 8:
                model = string()
            elif key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type") and kind == 9:
                inner, count = number(4), number(8)
                if key.endswith(".tokens") and inner == 8:
                    tokens = [string() for _ in range(count)]
                elif key.endswith(".token_type") and inner == 5:
                    data = read(4 * count)
                    types = [value for (value,) in struct.iter_unpack("<i" if endian == "little" else ">i", data)]
                else:
                    for _ in range(count):
                        skip(inner)
            else:
                skip(kind)
        if not tokens:
            raise VocabularyError("GGUF has no tokenizer.ggml.tokens")
        return model, tokens, types


def pieces(path: Path, ids: list[int]) -> list[str | None]:
    model, tokens, types = _vocabulary(path)
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
    out = []
    for token in ids:
        if not 0 <= token < len(tokens):
            out.append(None)
            continue
        word = tokens[token]
        kind = types[token] if token < len(types) else 0
        if kind in (3, 5):  # control and unused
            raw = b""
        elif kind == 4:  # user-defined: literal text
            raw = word.encode()
        elif model == "gpt2":
            raw = b"".join(bytes([_GPT2[c]]) if c in _GPT2 else c.encode() for c in word)
        elif byte := _BYTE.fullmatch(word):
            raw = bytes.fromhex(byte[1])
        else:
            raw = word.replace("▁", " ").encode()
        out.append(utf8.decode(raw))
    tail = utf8.decode(b"", final=True)
    if tail:
        index = next(i for i in reversed(range(len(out))) if out[i] is not None)
        out[index] += tail
    return out
