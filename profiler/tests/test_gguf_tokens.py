"""GGUF token pieces with UTF-8 sequences split across token boundaries."""

import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_tokens import pieces


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


class GgufTokensTest(unittest.TestCase):
    def test_joins_byte_sequences_for_bpe_and_sentencepiece(self):
        for kind, vocabulary in [
            ("gpt2", ["Ġhi", "Ã", "©", "Ċ", "<eos>"]),
            ("llama", ["▁hi", "<0xC3>", "<0xA9>", "<0x0A>", "<eos>"]),
        ]:
            with self.subTest(kind=kind), TemporaryDirectory() as temp:
                path = Path(temp) / "model.gguf"
                path.write_bytes(
                    struct.pack("<4sIQQ", b"GGUF", 3, 0, 4)
                    + string("general.name") + struct.pack("<I", 8) + string("test")
                    + string("tokenizer.ggml.model") + struct.pack("<I", 8) + string(kind)
                    + string("tokenizer.ggml.token_type") + struct.pack("<IIQ5i", 9, 5, 5, 1, 1, 1, 1, 3)
                    + string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(vocabulary))
                    + b"".join(map(string, vocabulary))
                )
                self.assertEqual(pieces(path, [0, 1, 2, 3, 4, 99]), [" hi", "", "é", "\n", "", None])
