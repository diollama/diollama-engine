"""Join accepted RoCC commands, CPU fences and DMA transfers on the gem5 clock."""

import gzip
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

FLAGS = ("--debug-flags=GemminiRocc,Exec", "--debug-file=cpu.gz")
TRACE = ("--trace", "commands-trace.json", "--trace-dma-requests")
COMMAND = re.compile(r"(\d+): system\.gemmini: cmd (\d+) funct (\d+) rs1 (\w+) rs2 (\w+)")
FENCE = re.compile(r"(\d+): system\.cpu: T0\s*: (0x\w+).*? : (fence(?:_i|\.[a-z]+)?\b[^:]*)\s*:")
LABELS = {0: "CONFIG", 2: "MVIN", 3: "MVOUT", 4: "COMPUTE_PRELOADED",
          5: "COMPUTE_ACCUMULATED", 6: "PRELOAD", 7: "FLUSH", 8: "LOOP_WS",
          **dict.fromkeys(range(9, 14), "LOOP_WS_CONFIG"), 126: "COUNTER"}


def collect_stream(base: str) -> bool:
    return base in ("measure/candidate/gem-train/bm", "measure/candidate/ws-control/se",
                    "measure/candidate/ws/bm", "measure/candidate/ws/se")


def reduce_stream(folder: Path, output: str, stats: str, *, measured: str | None = None) -> dict[str, object]:
    def count(key: str) -> int:
        name = "system.gemmini." + key
        value, = re.findall(rf"(?m)^{re.escape(name)}\s+(\d+)(?=\s|$)", stats)
        if measured is not None:
            other, = re.findall(rf"(?m)^{re.escape(name)}\s+(\d+)(?=\s|$)", measured)
            if other != value:
                raise ValueError(f"observer differs from measured {key}")
        return int(value)

    events: list[tuple[int, str, list[object]]] = []
    accepted = fences = retired = rocc = 0
    labels: dict[int, str] = {}
    with gzip.open(folder / "cpu.gz", "rt") as trace:
        for line in trace:
            if "system.gemmini: cmd " in line:
                match = COMMAND.fullmatch(line.strip())
                if not match:
                    raise ValueError("malformed RoCC trace")
                tick, ident, fn, a, b = (int(s, 0) for s in match.groups())
                accepted += 1
                if ident != accepted:
                    raise ValueError("missing or duplicate RoCC command")
                if fn in LABELS:
                    labels[ident] = LABELS[fn]
                # CONFIG_EX, except the stride-only form (Decoder.cc:54–59).
                if fn == 0 and not (a & 0x83) and not (a & 4):
                    raise ValueError("OS mixing in CONFIG_EX")
                events.append((tick, "config" if fn == 0 else "rocc", [ident, fn, a, b]))
            elif "system.cpu: T0" in line and "FAULTING" not in line:
                # The committed No_OpClass histogram includes guest fences
                # and atomic micro-ops. Only standalone fences enter the stream.
                retired += " : No_OpClass :" in line
                rocc += " : rocc" in line
                if "fence" in line and (fence := FENCE.search(line)):
                    fences += 1
                    events.append((int(fence[1]), "fence", [fence[2], fence[3].strip()]))
    if not fences or not accepted or count("commands") != accepted or count("modelFaults"):
        raise ValueError("incomplete WS stream or model fault")

    pending: dict[int, tuple[str, int, int, int]] = {}
    completed: list[int] = []
    requests: set[int] = set()
    transferred: Counter[str] = Counter()
    for event in json.loads((folder / "commands-trace.json").read_bytes(), parse_float=Decimal):
        # CPU fence instructions are in Exec, including non-blocking ones.
        # Chrome's FENCE_WAIT and RS_FULL duration slices carry no operands.
        if event.get("name") in ("FENCE_WAIT", "RS_FULL", "RD_WAIT") and event["ph"] == "X":
            continue
        args = event["args"]
        if args.get("faulted") or args.get("df") in ("os", "mixed"):
            raise ValueError("OS mixing or fault")
        if event.get("cat") != "dma":
            if event["ph"] == "X" and "command_id" in args and not args.get("parent_id"):
                if args["command_id"] in labels and labels[args["command_id"]] != event["name"]:
                    raise ValueError("RoCC command label mismatch")
                completed.append(args["command_id"])
            continue
        tick = event["ts"] * 1_000_000
        kind, ident = event["name"], event["id"]
        packet = (kind, args["command_id"], args["address"], args["bytes"])
        if tick != int(tick) or kind not in ("DMA_READ", "DMA_WRITE") or args["bytes"] <= 0:
            raise ValueError("invalid DMA trace")
        if event["ph"] == "b" and ident not in requests:
            requests.add(ident)
            pending[ident] = packet
            transferred[kind] += args["bytes"]
        elif event["ph"] != "e" or pending.pop(ident, None) != packet:
            raise ValueError("unpaired DMA event")
        events.append((int(tick), kind, [event["ph"], ident, *packet[1:]]))
    if (pending or not transferred or transferred["DMA_READ"] != count("dmaReadBytes")
            or transferred["DMA_WRITE"] != count("dmaWriteBytes")):
        raise ValueError("incomplete DMA transfer accounting")
    if requests != set(range(1, len(requests) + 1)):
        raise ValueError("DMA request coverage")
    if measured is not None:
        for source in (stats, measured):
            ops, = re.findall(r"(?m)^system\.cpu\.commitStats0\.committedInstType::No_OpClass\s+(\d+)\s", source)
            if int(ops) != retired:
                raise ValueError("incomplete retired fence class")
        if rocc != accepted or sorted(completed) != list(range(1, accepted + 1)):
            raise ValueError("incomplete retired RoCC or Chrome commands")
    events.sort(key=lambda item: item[0])
    return {"commands": [[kind, args] for _, kind, args in events], "output": output, "modelFaults": 0}
