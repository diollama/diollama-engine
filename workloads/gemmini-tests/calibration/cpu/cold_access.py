"""Extract independent step-9 D$ evidence, without rewriting either trace.

zstd -dc minor.log.zst | python3 cold_access.py BM_RUN RTL_RUN PROBE.wave
Each cache.json row is PC, ID cycle, request or Acquire cycle, kind, completion.
"""

import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

type Access = tuple[int, int, int, str, int]


def minor(lines: Iterable[str], first: int, last: int, origin: int, stop: int) -> list[Access]:
    ids: dict[str, tuple[int, int]] = {}
    pending: dict[str, tuple[int, str]] = {}
    result: list[Access] = []
    sending = releasing = ""
    blocked = False
    for line in lines:
        stamp, _, text = line.partition(": ")
        if not stamp.isdigit() or not origin * 1000 < int(stamp) < stop * 1000:
            continue
        tick = int(stamp) // 1000 - origin
        match = re.search(r"(Issuing inst|Trying to send request|Rocket release inst|"
                          r"Received response packet inst): (\S+) pc: (0x[\da-f]+)", text)
        if match:
            event, seq, address = match.groups()
            pc = int(address, 16)
            if event == "Issuing inst" and first <= pc <= last:
                ids[seq] = pc, tick
            elif event == "Trying to send request":
                sending = seq
            elif event == "Rocket release inst":
                releasing = seq
                pending[seq] = tick, "release"
            elif event == "Received response packet inst" and seq in ids:
                result.append((*ids[seq], *pending.pop(seq), tick))
        elif "Rocket release accepted" in text:
            if releasing in ids:
                result.append((*ids[releasing], *pending.pop(releasing), tick))
            releasing = ""
        elif "system.cpu.dcache:" in text:
            if "Blocking for cause 0" in text:
                if blocked:
                    raise ValueError("overlapping D$ blocks")
                blocked = True
            elif "Unblocking for cause 0" in text:
                if not blocked:
                    raise ValueError("orphan D$ unblock")
                blocked = False
            elif "access for " in text:
                if blocked:
                    raise ValueError("D$ accepted a request while blocked")
                if sending in ids:
                    if sending in pending or not re.search(r"\b(hit|miss)\b", text):
                        raise ValueError("ambiguous D$ access")
                    pending[sending] = tick, "hit" if " hit " in text else "miss"
                sending = ""
    if blocked or pending.keys() & ids.keys():
        raise ValueError("incomplete D$ observation")
    return result


def rtl(wave: Path, first: int, cycles: int) -> list[Access]:
    header, *rows = wave.read_text().splitlines()
    signals = header.split()
    samples = [dict(zip(signals, (int(x, 16) for x in row.split()), strict=True)) for row in rows]
    origin = max(i for i, s in enumerate(samples) if s["wbvalid"] and s["wb"] == first - 4) - 3
    window = samples[origin:origin + cycles + 3]
    pending = None
    result: list[Access] = []
    for tick, s in enumerate(window):
        acquire = s["av"] and s["ar"] and s["ao"] == 6
        if acquire and (pending is not None or not s["nack"]):
            raise ValueError("overlapping or unmatched AcquireBlock")
        # S2 identifies the outcome of a req.fire two cycles earlier.
        # A younger S1 slot killed by a redirect never produces a hit.
        if s["resp"] or s["nack"]:
            if tick < 3 or (s["resp"] and s["nack"]):
                raise ValueError("invalid RTL S2 outcome")
            issue, request = window[tick - 3], window[tick - 2]
            pc = s["wb"]
            if not (issue["valid"] and issue["ready"] and not issue["kill"] and
                    request["req"] and request["readyD"] and issue["id"] == request["ex"] == pc):
                raise ValueError("unmatched RTL ID/request")
            if acquire:
                pending = pc, tick - 3, tick
            else:
                if bool(s["resp"]) != bool(s["wbvalid"]):
                    raise ValueError("invalid RTL hit retirement")
                result.append((pc, tick - 3, tick - 2, "hit" if s["resp"] else "nack", tick))
        if s["grant"] and s["do"] == 5:
            if pending is None or not (s["dv"] and s["dr"]):
                raise ValueError("orphan GrantData")
            result.append((*pending, "miss", tick))
            pending = None
    if pending is not None:
        raise ValueError("missing GrantData")
    return result


if __name__ == "__main__":
    bm, reference, wave = map(Path, sys.argv[1:])
    record = json.loads((bm / "record.json").read_bytes())
    pcs = [json.loads(line)["pc"] for line in (bm / "trace.jsonl").read_text().splitlines()]
    length = json.loads((reference / "record.json").read_bytes())["cycles"]
    data = {"minor": minor(sys.stdin, pcs[0], pcs[-1], record["counter_start"] - 3, record["counter_stop"]),
            "rtl": rtl(wave, pcs[0], length)}
    with (bm / "cache.json").open("x") as output:
        print(json.dumps(data, sort_keys=True), file=output)
