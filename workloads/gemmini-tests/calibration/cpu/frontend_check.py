"""Check opt Branch, Fetch, MinorExecute and RAS events across a Rocket drain."""
import re
from collections.abc import Iterable


def check(lines: Iterable[str]) -> int:
    discarded: set[int] = set()
    reserved = 0
    halts = 0
    for line in lines:
        if "fetch1: Changing stream on branch: UnpredictedBranch" in line:
            reserved = stream(line)
        elif "execute: Branch data signalled: HaltFetch" in line:
            if stream(line) <= reserved:
                raise ValueError("HaltFetch reused the target stream")
            halts += 1
        elif "Discarding inst:" in line:
            if match := re.search(r"Discarding inst: \S+/(\d+)\.\d+ pc:", line):
                discarded.add(int(match[1]))
        elif match := re.search(r"Commit branch: sn:(\d+),", line):
            if int(match[1]) in discarded:
                raise ValueError(f"discarded branch trained: {match[1]}")
        elif "RAS::squash Incorrect" in line:
            raise ValueError("Rocket stack action rolled back")
    return halts


def stream(line: str) -> int:
    match = re.search(r" (\d+)\(stream\)", line)
    if not match:
        raise ValueError("missing stream tag")
    return int(match[1])
