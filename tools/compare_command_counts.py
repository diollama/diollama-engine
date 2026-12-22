"""Compare accepted RoCC instructions, not commands expanded inside a loop."""

import argparse
import json
from pathlib import Path


def read_counts(path: Path) -> dict[int, int]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a funct7 count map")
    counts = {}
    for key, value in data.items():
        if not key.isdecimal() or not 0 <= int(key) < 128 or key != str(int(key)):
            raise ValueError(f"{path}: invalid funct7 {key!r}")
        if type(value) is not int or value < 0:
            raise ValueError(f"{path}: invalid count for funct7 {key}")
        counts[int(key)] = value
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npu", type=Path)
    parser.add_argument("ff", type=Path)
    args = parser.parse_args()
    try:
        npu, ff = read_counts(args.npu), read_counts(args.ff)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    different = False
    for key in sorted(npu.keys() | ff.keys()):
        a, b = npu.get(key, 0), ff.get(key, 0)
        if a != b:
            print(f"funct7={key} gem5={a} fast-forward={b}")
            different = True
    if different:
        return 1
    print(f"Equal per-funct7 counts: {sum(npu.values())} accepted RoCC instructions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
