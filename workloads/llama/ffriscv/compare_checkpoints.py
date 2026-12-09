#!/usr/bin/env python3
"""Compare fast-forward m5.cpt and pmem files, optionally auditing HEAD FCSR changes."""
import argparse
import itertools
import re
from pathlib import Path

FFLAGS, FRM = 120, 121


def compare(a: Path, b: Path, head: bool):
    left, right = ((p / "m5.cpt").read_bytes().splitlines(keepends=True) for p in (a, b))
    section = b""
    differences = 0
    for num, (x, y) in enumerate(itertools.zip_longest(left, right), 1):
        if x == y:
            if x.startswith(b"["):
                section = x.strip()
            continue
        if (head and section.endswith(b".isa]") and x and y
                and x.startswith(b"miscRegFile=") and y.startswith(b"miscRegFile=")):
            xs, ys = (re.split(rb"(\s+)", line.removeprefix(b"miscRegFile=")) for line in (x, y))
            if len(xs) == len(ys):
                changes = [i for i, (v, w) in enumerate(zip(xs, ys)) if v != w]
                if all(i in (2 * FFLAGS, 2 * FRM) for i in changes):
                    for i in changes:
                        slot = i // 2
                        print(f"{a.name} {section.decode()} {('fflags' if slot == FFLAGS else 'frm')}[{slot}]: "
                              f"{int(xs[i]):#x} -> {int(ys[i]):#x}")
                    differences += len(changes)
                    continue
        raise SystemExit(f"{a.name}: unexpected m5.cpt difference in {section.decode()} at line {num}")

    name = next(x.removeprefix(b"filename=").strip().decode() for x in left
                if x.startswith(b"filename=system.physmem.store0."))
    with (a / name).open("rb") as first, (b / name).open("rb") as second:
        offset = 0
        while x := first.read(1 << 20):
            if second.read(1 << 20) != x:
                raise SystemExit(f"{a.name}: pmem difference within 1 MiB of offset {offset:#x}")
            offset += len(x)
        if second.read(1):
            raise SystemExit(f"{a.name}: candidate pmem is longer")
    print(f"{a.name}: pmem identical ({offset} bytes); m5.cpt FCSR slots changed={differences}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--head", action="store_true", help="allow only FCSR slots to differ")
    args = parser.parse_args()
    for name in ("cpt.0", "cpt.1"):
        compare(args.reference / name, args.candidate / name, args.head)
