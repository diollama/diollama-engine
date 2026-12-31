"""Extract the reset ROM from the pinned SocmGemminiCalib1GHzConfig TLROM."""
import hashlib
import re
import sys
from pathlib import Path


def extract(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != (
        "aaba4d0df2d2fd4c24d66c7e4846830d882c6456593991e9514b8389ed8a24f8"
    ):
        raise ValueError("unexpected TLROM.sv")
    words = re.findall(rb"64'h([0-9A-F]+)", raw.partition(b"TLMonitor_61 monitor")[0])
    image = b"".join(int(word, 16).to_bytes(8, "little") for word in reversed(words))
    if len(image) != 4096 or image[192:196].hex() != "d00dfeed":
        raise ValueError("invalid ROM size or DTB")
    return image


if __name__ == "__main__":
    image = extract(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x", encoding="ascii") as out:
        for offset in range(0, len(image), 32):
            print(image[offset:offset + 32].hex(), file=out)
