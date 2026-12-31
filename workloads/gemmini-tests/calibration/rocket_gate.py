"""Independent Rocket measurement judge. Only compare.py --rocket uses this path.

Collection names: rtl/all/rtl, rtl-rebuild/all/rtl, old and candidate as
in the plan, step-N/GROUP/bm. A configuration control supplies its own
measurement tree in task-N/controls/NAME/CASE. Never edit a collected run.

Sidecars beside each run: rtl.log (if RTL_EXIT isn't in stdout.txt),
trace.jsonl (ordered first_divergence side observations), regions.json
(seed, warmup, instruction_count, pages of [va,pa], branch_indices),
commands.json (ws_comparison side fields except run_ref). task-16/model.json
supplies gitlink, P_sha256, hunks, upstream, hardware and limitations.
Step 9 cold traces also require cache.json from cpu/cold_access.py.

Integrity has two parts. Mistake checks replay each prerequisite and bind
later gem5 launches to the verified node. Every published chain judgment
also writes judged/STAGE/seal.json, and each node carries the closing seal
of its step: the SHA-256 of every file the step read or produced. A later
gate re-hashes the whole chain before it publishes anything.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shlex
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as option_field
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeGuard

if not __package__:
    # Direct script execution has no package context for sibling imports.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = Path(__file__).resolve().parent.name

from .compare import CALIBRATION, NOT_GATED, parse_output
from .rtl_output import split_console

type Row = dict[str, object]
type Key = tuple[str, str, int]
type Records = dict[Key, Row]
type Manifest = dict[str, dict[str, str]]

C = Path(__file__).resolve().parent
LOCK = "8da783f311db9153abefde3d449c0b6564603b308d6523472c30b2f7ff143901"
GATES = "97e83ca04e50d57322d6f4e5ee6b99fd65c07fc2dbfebe5df128b5e76981eda5"
KERNEL_INPUTS = "dc2afeb5f70d19b852e985ff4e32bf965a47520a9e3ddcf603a474f3b7171fbe"
RV64_OUTPUTS = "c3720327df45968f62566b48ded6a0f0be9ac0871e80ac21255bdfd7e62d3315"
HISTORY = {
    "rtl-reference.tsv": "311ed0213f49e935dd89c8cdad7778957532c031c672568449050e75c22a2946",
    "compare-final.txt": "d4ee7380ed5a261edbdd557b6f91ba89d1efbe965fa3553eb41bc87f7cd8ad3a",
}
HELD = {"tiled_matmul_ws_Bt", "tiled_matmul_ws_full_C", "tiled_matmul_ws_low_D",
        "conv_with_kernel_dilation", "resadd_stride", "conv_perf", "padded", "raw_hazard", "mvin_scale"}
GEM = set(CALIBRATION) | {"gemmini_counter"}
WS = {"mvin_mvout", "matmul_ws", "tiled_matmul_ws", "tiled_matmul_ws_At", "tiled_matmul_ws_perf", "calib_micro"}
GROUPS = ["mem", "cache", "int", "md", "fp", "pred", "front"]
STEPS = {**dict(enumerate(GROUPS, 9)), 28: "cache"}
ORDER = (8, *STEPS, 16)
OWNERS = {str(n): n for n in (*STEPS, 16)}
KEY = ("test", "metric", "ordinal")
CARRY = (*KEY, "error_cycles", "owner", "evidence", "introduced")
CLOSED = (*CARRY, "resolved_attempt", "resolved_error_cycles", "new_owner", "decision")
DECISION = "핵심 구조 먼저, 10번은 나중에"
COLD = {("cold_ld", "aggregate", 0), ("cold_sd", "aggregate", 0)}
L2_REPORT = {("l2_hit", "aggregate", 0), ("l2_miss", "aggregate", 0)}
POSTED = {("calib_micro", metric, 0) for metric in
          ("mvin_4", "mvout_4", "ws_compute_4", "ws_accumulate_4")}
OS_REFILL = ("tiled_matmul_os", "gemmini_cycles", 0)
WB_REFILL = ("wb_overlap", "repeated", 0)
JALR = ("jalr_add", "repeated", 0)
INDIRECT = ("indirect", "repeated", 0)
RAS8 = ("ras8", "repeated", 0)
PC_ALIAS = ("pc_alias", "repeated", 0)
WS_REFILL = ("tiled_matmul_ws", "gemmini_cycles", 0)
FRONT_DEBTS = {INDIRECT, RAS8, PC_ALIAS}
REVISIT = COLD | L2_REPORT | POSTED | {OS_REFILL, ("conv_rect", "gemmini_conv", 0),
                            ("ic16", "aggregate", 0), ("ic32", "aggregate", 0),
                            ("redirect_refill", "aggregate", 0)}
IDENTITY = ("input_sha256", "output_sha256", "roi_sha256")
# Diagnostic only: the 32544-byte initializer perturbs the 16 KiB I$.
# The sealed version table describes the capture, never timing targets.
VERSIONS: dict[str, Row] = {"pred-init-v2": {"step": 14, "groups": ["pred", "front"]}}
ORDER_PROOF = "measure/step-14/pred/order"
ROM_SHA256 = "8b2fe5114488eba0e04c788312e734804d01db980a6e3d4be01ea6afe964f4ab"
HTIF_OUTPUTS = ("guest.bin", "htif.tsv")


def uses_htif(build: str, mode: str, group: str = "") -> bool:
    # Preserve the location of the bare-metal collection, not its ABI.
    return mode == "bm" and (build in ("step-15", "step-28") or
                             (build == "candidate" and group != "structure"))


def exit_cause(mode: str) -> str:
    if mode == "htif":
        return "HTIF"
    return "semi:ADP_Stopped_ApplicationExit" if mode == "bm" else "exiting with last active thread context"


def check_htif(log: str, console: bytes, tick: int) -> None:
    lines = log.splitlines()
    require(len(lines) >= 5 and len(lines) % 2 == 1 and lines[0] == "tick\toperation\tvalue",
            "HTIF transcript")
    addresses = []
    for line, symbol in zip(lines[1:3], ("tohost", "fromhost"), strict=True):
        when, op, value = line.split("\t")
        address = int(value, 16)
        require(when == "0" and op == symbol and 0x80000000 <= address < 2**32 and
                address % 8 == 0 and address not in addresses, "HTIF mailbox")
        addresses.append(address)
    previous = size = 0
    for i in range(3, len(lines), 2):
        when, op, value = lines[i].split("\t")
        request, cmd = int(when), int(value, 16)
        require(op == "request" and request > previous and (request - previous) % 290000 == 0,
                "HTIF poll")
        when, op, value = lines[i+1].split("\t")
        previous = int(when)
        if i + 2 == len(lines):
            require(cmd == 1 and op == "exit" and value == "0" and previous == tick == request + 310000
                    and size == len(console), "HTIF exit")
        else:
            require(0x80000000 <= cmd <= 0xffffffc0 and cmd % 8 == 0 and op == "write" and
                    previous == request + 620000 and 0 <= int(value) <= 1048576, "HTIF write")
            size += int(value)
# Original opt/RTL reductions, independently verified and sealed in attempt 9.
# Sequence IDs and capture ticks cannot be inferred from the PLRU model.
EXCEPTION_CAPTURE = "retries/14/152f9e37-3b6c-4f6a-a742-1e597cce3373/try3/order"


def require(condition: object, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def step_number(root: Path, number: int) -> int:
    """The plan repeats `step 10 cache` after 15, without replacing step 10."""
    if number == 10 and (root / "judged/step-15/result.json").is_file():
        return 28
    return number


def predecessor(number: int) -> int:
    return ORDER[ORDER.index(number) - 1]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def unique[K, V](pairs: Iterable[tuple[K, V]]) -> dict[K, V]:
    result: dict[K, V] = {}
    for k, v in pairs:
        require(k not in result, f"duplicate {k}")
        result[k] = v
    return result


def is_row(value: object) -> TypeGuard[Row]:
    return isinstance(value, dict)


def is_array(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def obj(value: object) -> Row:
    if not is_row(value):
        raise ValueError("expected JSON object")
    return value


def array(value: object) -> list[object]:
    if not is_array(value):
        raise ValueError("expected JSON array")
    return value


def single_cpu(system: Row) -> Row:
    cores = array(system["cpu"])
    require(len(cores) == 1, "expected exactly one system.cpu entry")
    return obj(cores[0])


def check_load_bypass(cpu: Row) -> None:
    """Apply Minor's first matching timing, including its opClass filter."""
    def provides(unit: Row) -> bool:
        classes = array(obj(unit["opClasses"])["opClasses"])
        return not classes or any(obj(c)["opClass"] == "MemRead" for c in classes)

    units = array(obj(cpu["executeFuncUnits"])["funcUnits"])
    memory = [obj(u) for u in units if provides(obj(u))]
    require(memory, "missing MemRead FU")
    for unit in memory:
        def latency(funct3: int) -> int:
            word = (funct3 << 12) | 0x03
            for timing in map(obj, array(unit["timings"])):
                if provides(timing) and word & integer(timing["mask"]) == timing["match"]:
                    require(not timing["suppress"], "suppressed integer load")
                    return (integer(unit["opLat"]) + integer(timing["extraCommitLat"]) +
                            integer(timing["extraAssumedLat"]))
            raise ValueError("missing integer load timing")

        require([latency(i) for i in range(7)] == [3, 3, 2, 2, 3, 3, 2],
                "LB/LH bypass must take one cycle longer than LW/LD")


def check_muldiv(cpu: Row) -> None:
    """One physical port, not two units advertising equivalent timings."""
    ports: dict[str, list[int]] = {"IntMult": [], "IntDiv": []}
    units = array(obj(cpu["executeFuncUnits"])["funcUnits"])
    for index, unit in enumerate(map(obj, units)):
        classes = array(obj(unit["opClasses"])["opClasses"])
        for op, indices in ports.items():
            if not classes or any(obj(c)["opClass"] == op for c in classes):
                indices.append(index)
    require(len(ports["IntMult"]) == 1 and ports["IntMult"] == ports["IntDiv"],
            "IntMult and IntDiv must share one iterative unit")


def check_predictor(cpu: Row) -> None:
    """BTB.scala:14-26,78-87: 28 targets, 6 links and a 512x1 BHT folded with eight packet directions."""
    predictor = obj(cpu["branchPred"])
    btb, ras = obj(predictor["btb"]), obj(predictor["ras"])
    cond = predictor["conditionalBranchPred"]
    kind = string(cond["type"]) if is_row(cond) else "none"
    require(kind == "RocketBHT" and predictor["rocketPackets"] is True,
            f"no packet history: {kind} cannot separate aliased histories")
    table = obj(cond)
    require(table["numEntries"] == 512 and table["counterBits"] == 1 and table["historyBits"] == 8,
            "BHT geometry")
    require(btb["type"] == "RocketBTB" and btb["numEntries"] == btb["associativity"] == 28,
            "BTB capacity")
    require(ras["numEntries"] == 6 and ras["rocketStack"] is True, "RAS capacity")
    require(predictor["indirectBranchPred"] is None, "separate indirect predictor")


def check_alias(rtl: list[Row], minor: list[Row], folded: bool) -> None:
    """Use committed lookup snapshots, not the model name, to detect aliasing."""
    seen: dict[tuple[int, int], tuple[int, int]] = {}
    indices: dict[int, set[int]] = {}
    mismatch = False
    for a, b in zip(rtl, minor, strict=True):
        pc = integer(a["pc"])
        require((pc, a["pc_ordinal"], a["window"]) ==
                (b["pc"], b["pc_ordinal"], b["window"]), "alias dynamic order")
        if not a["branch_history"]:
            require(not b["branch_history"], "extra alias update")
            continue
        h, index, _, _ = map(integer, array(a["branch_history"]))
        observed, actual, _, _ = map(integer, array(b["branch_history"]))
        mismatch |= (h, index) != (observed, actual)
        if h != observed:
            continue  # Earlier aliasing can change a later speculative snapshot.
        other = seen.get((pc, actual))
        if other and other[1] != index:
            raise ValueError(f"packet history alias at {pc:#x}: histories {other[0]}/{h}, "
                             f"RTL indices {other[1]}/{index}, observed {actual}/{actual}; "
                             f"hashHistory={folded}")
        seen[pc, actual] = h, index
        indices.setdefault(pc, set()).add(actual)
    require(not mismatch and any(len(values) > 1 for values in indices.values()) and folded,
            f"missing measured history separation; hashHistory={folded}")


def btb_order(rtl: Row, minor: Row, name: str) -> None:
    """Compare in opening-state way coordinates. No cycle-based tolerance."""
    for field in ("responses", "mutations"):
        left, right = array(rtl[field]), array(minor[field])
        require(len(left) == len(right), f"BTB {field} count {name}: {len(left)} != {len(right)}")
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            require(len(array(a)) == 4 and encode(a) == encode(b),
                    f"BTB {field} {name} event {i}: RTL {a} != Minor {b}")


def check_fp_formats(cpu: Row) -> None:
    """Resolve actual first-match rules, including fallback SIMD units."""
    def provides(item: Row, op: str) -> bool:
        classes = array(obj(item["opClasses"])["opClasses"])
        return not classes or any(obj(c)["opClass"] == op for c in classes)

    units = list(map(obj, array(obj(cpu["executeFuncUnits"])["funcUnits"])))
    for op, opcode in (("FloatAdd", 0x53), ("FloatMult", 0x10000053),
                       ("FloatMultAcc", 0x43)):
        for fmt, interval in enumerate((4, 6)):
            word = opcode | (fmt << 25)
            routes = []
            for unit in units:
                if not provides(unit, op):
                    continue
                timing = next((rule for rule in map(obj, array(unit["timings"]))
                               if provides(rule, op) and word & integer(rule["mask"]) == rule["match"]), None)
                if timing is None or not timing["suppress"]:
                    extra = integer(timing["extraAssumedLat"]) if timing else 0
                    delay = integer(timing["extraCommitLat"]) if timing else 0
                    routes.append((unit["issueLat"], integer(unit["opLat"]) + delay, extra))
            require(routes == [(1, 3, interval - 3)], f"{op} S/D format timing: fmt={fmt}")


def completion_order(entries: list[Row]) -> list[int]:
    """Even report-only MulDiv rows must preserve the single integer WB port."""
    writes: list[tuple[int, int, int]] = []
    for index, entry in enumerate(entries):
        tick, = array(entry["wb"])
        event, = [array(ev) for ev in array(entry["events"]) if array(ev)[1] == "wb"]
        require(event[0] == tick and integer(event[2]) < 1 << 64, "invalid integer WB")
        writes.append((integer(entry["window"]), integer(tick), index))
    require(len({(n, t) for n, t, _ in writes}) == len(writes), "simultaneous integer WB")
    return [i for _, _, i in sorted(writes)]


def string(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("expected string")
    return value


def strings(value: object) -> list[str]:
    return [string(item) for item in array(value)]


LOAD_JSON: Callable[[str], object] = json.JSONDecoder(object_pairs_hook=unique).decode


def decode(data: bytes | str) -> Row:
    row = obj(LOAD_JSON(data.decode() if isinstance(data, bytes) else data))
    _ = encode(row)  # reject non-finite numbers, including overflow
    return row


def table(text: str, fields: Sequence[str]) -> list[dict[str, str]]:
    reader = csv.reader(io.StringIO(text), delimiter="\t", strict=True)
    require(next(reader, None) == list(fields), "wrong TSV header")
    return [dict(zip(fields, row, strict=True)) for row in reader]


def tsv(rows: Iterable[Mapping[str, object]], fields: Sequence[str]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fields, delimiter="\t", lineterminator="\n",
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def preserve(path: Path, text: str) -> None:
    if path.exists():
        require(path.read_bytes() == text.encode(), f"refusing overwrite: {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            _ = f.write(text)


def key(row: Mapping[str, object]) -> Key:
    return string(row["test"]), string(row["metric"]), integer(row["ordinal"])


def integer(value: object, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid integer {value!r}")
    return value


def ratio(k: Key, rtl: object, gem5: object, gate: bool, tolerance: int = 5) -> Row:
    rtl = integer(rtl, 1)
    gem5 = integer(gem5, 1)
    error = 100 * (gem5 - rtl)
    return dict(zip(KEY, k), rtl=rtl, gem5=gem5, ratio=gem5 / rtl,
                error_pct=error / rtl, abs_pct=abs(error) / rtl,
                gate=gate, passed=abs(error) <= tolerance * rtl)


def front_status(rows: list[Row], prior_passes: set[Key], carried: set[Key]) -> tuple[set[Key], list[Key]]:
    """Do not let a continuing cache observation mask a step-14 regression."""
    failures = {key(row) for row in rows if row["gate"] and not row["passed"]}
    return failures & prior_passes, sorted(failures - prior_passes - carried)


def stats(rows: list[Row]) -> Row:
    require(rows, "empty comparison")
    n = len(rows)
    a = math.prod(integer(row["gem5"], 1) for row in rows)
    b = math.prod(integer(row["rtl"], 1) for row in rows)
    errors = [100 * abs(integer(r["gem5"]) - integer(r["rtl"])) / integer(r["rtl"]) for r in rows]
    logs = [math.log(integer(r["gem5"]) / integer(r["rtl"])) for r in rows]
    # Integer products decide both inclusive boundaries; logs are display only.
    return {"count": n, "passed": sum(row["passed"] is True for row in rows),
            "max_abs_pct": max(errors),
            "geomean_pct": 100 * math.expm1(math.fsum(logs) / n),
            "geomean_pass": 95**n * b <= 100**n * a <= 105**n * b}


def blocking_order(entries: list[Row], bodies: int, *, rtl: bool,
                   accepted: Mapping[tuple[int, int], tuple[int, str, int]]) -> dict[str, int]:
    """C12 cold contract: check both protocols, never equate ReleaseAck with a fill."""
    counts: Counter[str] = Counter()
    # Keyed by (PC, ID cycle), not PC alone: each replay is a new request.
    accesses = dict(accepted)
    intervals: list[tuple[int, int]] = []
    hits: list[int] = []
    redirects = {integer(array(event)[0]) for row in entries for event in array(row["events"])
                 if array(event)[1] == "nack"}
    kinds = {"issue", "lsq", "response", "wb", "nack", "grant"}
    kinds |= {"release_ack"} if rtl else {"discard", "release", "handoff"}
    last_wb = -1
    for inst in entries:
        times: dict[str, list[int]] = {kind: [] for kind in kinds}
        for event in array(inst["events"]):
            tick, kind, value = array(event)
            name = string(kind)
            require(name in kinds and value == 1, "C12 unknown event")
            times[name].append(integer(tick))
            counts[name] += 1
        issues, requests, replies = times["issue"], times["lsq"], times["response"]
        nacks, grants = times["nack"], times["grant"]
        wb, = times["wb"]
        require(issues and issues == inst["issue"] and inst["wb"] == [wb] and
                inst["memory_response"] == (replies or None) and wb > last_wb and
                issues[-1] < wb, "C12 issue/retirement")
        last_wb = wb
        opcode = int(string(inst["instruction"]), 16) & 127
        if opcode not in (3, 35):
            require(not any(times[k] for k in times.keys() - {"issue", "wb", "discard"}),
                    "C12 non-memory access")
            continue
        require(requests and replies and issues[-1] < requests[-1] < replies[-1] <= wb,
                "C12 final hit")
        require(opcode != 35 or replies[-1] == wb, "C12 store retirement")
        pc = integer(inst["pc"])
        require(len(replies) == 1 + (0 if rtl else len(grants)) and
                (rtl or replies[:-1] == grants), "C12 refill is not a hit")
        # Each attempt owns one ID and EX request. An S2 nack kills the
        # younger S1 slot, whose request is visible even without acceptance.
        require(len(issues) == len(requests) and
                all(i < q for i, q in zip(issues, requests)) and
                all(q < i for q, i in zip(requests, issues[1:])), "C12 distinct ID/LSQ attempts")
        if rtl:
            require(all(i + 1 == q for i, q in zip(issues, requests)), "C12 RTL ID/request")
        require(nacks == [q + 2 for q in requests[:-1] if q + 2 in nacks],
                "C12 S2 nack/reissue")
        discarded = []
        for request, retry in zip(requests, issues[1:]):
            nack = request + 2
            if nack in nacks:
                require(nack < retry, "C12 retry before nack")
            else:
                require(request + 1 in redirects and request + 1 < retry, "C12 missing nack")
                discarded.append((request, retry))
        releases = times.get("release", [])
        if rtl:
            require(all(any(n < ack for n in nacks) and any(n > ack for n in nacks)
                        for ack in times["release_ack"]), "C12 orphan ReleaseAck")
        else:
            require(len(discarded) == len(times["discard"]) and
                    all(q < tick < retry for (q, retry), tick in zip(discarded, times["discard"])),
                    "C12 unmatched discard")
            require(len(set(releases)) == len(releases) == len(times["handoff"]) and
                    len(nacks) == len(releases) + len(grants), "C12 incomplete miss")
            for release, sent in zip(releases, times["handoff"], strict=True):
                require(release in requests and release + 2 in nacks and
                        release <= sent < min((t for t in requests if t > release), default=-1),
                        "C12 acquire before dirty handoff")
                issue = issues[requests.index(release)]
                require(accesses.pop((pc, issue), None) == (release, "release", sent),
                        "C12 release handoff")
                intervals.append((release, sent))
        # Consume grants in request order. A later issue cannot discharge
        # two nacks. RTL can nack without A.fire (release or backpressure).
        pending = iter(grants)
        for issue, request, retry in zip(issues, requests, issues[1:]):
            if request + 2 not in nacks or request in releases:
                continue
            start, kind, reply = accesses.pop((pc, issue), (-1, "", -1))
            if rtl and kind == "nack":
                # No Acquire on A: this must retry into another nack,
                # never complete as if a Grant had been received.
                require(start == request and reply == request + 2 and
                        any(n > retry for n in nacks), "C12 missing Acquire")
                continue
            require(kind == "miss" and start == request + (2 if rtl else 0), "C12 miss acceptance")
            grant = next(pending, -1)
            require(request + 2 < grant == reply <= retry, "C12 replay before Grant")
            intervals.append((start, grant))
        require(next(pending, None) is None, "C12 orphan Grant")
        # RTL lsq is req.fire; Minor lsq only initiates a request and
        # may precede actual D$ acceptance. Check the latter on both sides.
        hit, kind, reply = accesses.pop((pc, issues[-1]), (-1, "", -1))
        require(kind == "hit" and requests[-1] <= hit < reply == replies[-1] and
                (not rtl or (requests[-1] == hit and reply == wb)), "C12 hit acceptance")
        hits.append(hit)
    require(not accesses, "C12 unmatched cache acceptance")
    require(counts["grant"] >= bodies, "C12 missing cold fills")
    end = -1
    for start, grant in sorted(intervals):
        require(end <= start and not any(start <= t < grant for t in hits),
                "C12 overlapping fill or hit")
        end = grant
    return dict(counts)


REVISIT_OUTPUTS = ("run.json", "config.json", "stdout.txt", "simout.txt", "simerr.txt",
                   "stats.txt", "runner.command.json", "runner.log")
CANDIDATE = "measure/candidate/dev/bm"
STRUCTURE = "measure/candidate/structure/bm"
REVISIT_BASE = "measure/step-28/cache/bm"
JUDGMENTS = {16: "freeze", 17: "parity-train", 18: "gemmini"}
PARENTS = {
    **{f"measure/step-{n}/{STEPS[n]}/bm": n - 1 for n in range(11, 16)},
    REVISIT_BASE: 15, CANDIDATE: 28, STRUCTURE: 28,
    "measure/candidate/train/se": 16, "measure/candidate/control/plain": 16,
    "measure/candidate/align-train/bm": 16, "measure/candidate/align-train/se": 16,
    "measure/candidate/gem-train/bm": 17, "measure/candidate/ws/bm": 17,
    "measure/candidate/ws/se": 17, "measure/candidate/ws-control/se": 17,
    "measure/candidate/held/bm": 18, "measure/candidate/held/se": 18,
    "measure/candidate/align-held/bm": 18, "measure/candidate/align-held/se": 18,
}


def judgment(number: int) -> str:
    return JUDGMENTS.get(number, f"step-{number}")


# Sealed steps in order. The first one seals the unsealed history it adopts.
CHAIN = (10, 11, 12, 13, 14, 15, 28, 16, 17, 18, 19)
STAGES = {**{f"step-{n}": n for n in STEPS}, "probes": 16, "train": 16, "gemmini-dev": 16,
          "freeze": 16, "parity-train": 17, "gemmini": 18, "parity-held": 19, "held": 19,
          "seal": 19, "qualify": 19,
          **{f"version-{name}": integer(spec["step"]) for name, spec in VERSIONS.items()}}
OWNED = {16: ("measure/candidate/dev", "measure/candidate/structure"),
         17: ("measure/candidate/train", "measure/candidate/control", "measure/candidate/align-train"),
         18: ("measure/candidate/gem-train", "measure/candidate/ws", "measure/candidate/ws-control"),
         19: ("measure/candidate/held", "measure/candidate/align-held", "sealed"),
         **{integer(spec["step"]): (f"measure/step-{spec['step']}", f"measure/{name}")
            for name, spec in VERSIONS.items()}}
PRODUCED = {16: ("freeze.json",), 19: ("@/rocket-v2.json",),
            28: ("@/reference-dram-first-v1.json", "@/cpu/probes-dram-first-v1.tsv", "@/cpu/dram_first.S"),
            **{integer(spec["step"]): (f"@/reference-{name}.json", f"@/rtl-reference-{name}.tsv")
               for name, spec in VERSIONS.items()}}
LEDGERS = ("@/carry-forward.tsv", "@/carry-forward-closed.tsv")


def owned(step: int) -> tuple[str, ...]:
    """Directories a step produces. Its closing seal lists each one completely."""
    return (*OWNED.get(step, (f"measure/step-{step}",)),
            *(f"judged/{stage}" for stage, number in STAGES.items() if number == step))


def references(value: object) -> Iterator[tuple[str, object]]:
    """Every {path, sha256} pair in a receipt, at any depth."""
    if is_array(value):
        for item in value:
            yield from references(item)
    elif is_row(value):
        if "sha256" in value:
            yield string(value["path"]), value["sha256"]
        for item in value.values():
            yield from references(item)


class Revisit:
    """Each gem5 invocation commits to the preceding capture before it starts."""

    def __init__(self, parent: str, base: str = REVISIT_BASE) -> None:
        self.parent = parent
        self.base = base
        self.field = f"step{PARENTS[base]}_sha256"
        self.previous = digest(encode([base, parent]).encode())
        self.entries: dict[str, Row] = {}

    def dump(self, name: str, start: int, run: Row) -> str:
        identity = [run[k] for k in ("commit", "fast_sha256", "elf_sha256", "P_sha256")]
        if self.base.startswith("measure/candidate/"):
            identity.append(run["model_content_id"])
            if "opt_sha256" in run:
                identity.append(run["opt_sha256"])
        if run["mode"] == "bm" and self.base != STRUCTURE:
            identity.append(run["tsi_sha256"])
        elif run["mode"] == "htif":
            identity.extend(run[k] for k in ("mode", "tsi_sha256", "rom_sha256", "htif_sha256", "poll_ticks"))
        launch = encode([self.base, self.parent, self.previous, name, start, identity])
        return f"revisit-{self.parent}-{start}-{digest(launch.encode())}.ini"

    def append(self, name: str, start: int, files: dict[str, str]) -> None:
        entry: Row = dict(previous=self.previous, started_ns=start, files=files)
        self.entries[name] = entry
        self.previous = digest(encode([name, entry]).encode())

    def manifest(self) -> Row:
        return {self.field: self.parent, "entries": self.entries, "head": self.previous}


def evidence_root(root: Path) -> Path:
    """A fresh step-11 run owns its outputs, not the sealed predecessor."""
    if (root.parts[-4:-2] == ("retries", "11") and root.name == "run" and
            re.fullmatch("[0-9a-f-]{36}", root.parent.name)):
        require(root.resolve() == root, "invalid retry root")
        return root.parents[3]
    return root


def issue_shift(a: Row, b: Row) -> bool:
    """Only move a single issue/WB pair together, never change its latency."""
    if a["memory_response"] != b["memory_response"]:
        return False
    latency: list[int] = []
    for side in (a, b):
        issue, wb = array(side["issue"]), array(side["wb"])
        if len(issue) != 1 or len(wb) != 1 or side["events"] != [[issue[0], "issue", 1], [wb[0], "wb", 1]]:
            return False
        latency.append(integer(wb[0]) - integer(issue[0]))
    return latency[0] == latency[1]


def predictor_state(row: Row) -> tuple[object, ...]:
    """Canonicalize equivalent PLRU subtrees, retaining the special way zero."""
    ways = array(row["ways"])
    bits = integer(row["bits"])
    stack = array(row["stack"])
    require(len(ways) == 28 and len({encode(w) for w in ways}) == 28 and
            all(len(array(w)) == 4 for w in ways) and 0 <= bits < 1 << 27 and
            re.fullmatch("[01]{512}", string(row["bht"])) and 0 <= integer(row["history"]) < 256
            and len(stack) == 6, "incomplete predictor state")

    def tree(start: int, offset: int, count: int) -> object:
        if count == 1:
            return start == 0, ways[start]
        half = 1 << ((count - 1).bit_length() - 1)
        left = tree(start, offset, half)
        right = tree(start + half, offset + half - 1, count - half)
        return (right, left) if bits >> (offset + count - 2) & 1 else (left, right)

    return row["pc"], row["bht"], row["history"], stack, tree(0, 0, 28)


def btb_events(window: Row, labels: list[int]) -> Row:
    """Retain event order and targets; only timestamp and local sequence ID are diagnostic."""
    result: Row = {}
    for field in ("responses", "mutations"):
        events: list[list[object]] = []
        for raw in map(array, array(window[field])):
            source, value, way, target, tick, *_ = raw
            _ = integer(tick)
            if field == "responses":
                _ = integer(source)
                require((value == 0 and way is None and target is None)
                        or (value == 1 and way is not None and target is not None), "BTB response")
            else:
                require(source in ("install", "invalidate") and way is not None, "BTB mutation")
                _ = integer(value)
            if target is not None:
                _ = integer(target)
            require(way is None or integer(way) < len(labels), "invalid BTB way")
            events.append([source, value, None if way is None else labels[integer(way)], target])
        result[field] = events
    return result


def plru(bits: int, touch: int | None = None) -> int:
    """BTB.scala's 28 leaves: select a victim or replay one known way access."""
    size, offset, victim = 28, 0, 0
    while size > 1:
        half = 1 << ((size - 1).bit_length() - 1)
        bit = 1 << (offset + size - 2)
        high = bits & bit if touch is None else touch & half
        if touch is not None:
            bits = bits & ~bit if high else bits | bit
        if high:
            victim += half
            offset += half - 1
            size -= half
        else:
            size = half
    return victim if touch is None else bits


def check_fence_opening(rtl: Row, minor: Row) -> None:
    """Replay only the observed non-CFI clear and the final counter-line jump."""
    left, right = array(rtl["ways"]), array(minor["ways"])
    require(len(left) == len(right) == 28 and left[0] is None and rtl["active"] == 0xffffffe,
            "unexpected invalidation mask")
    pc = integer(rtl["pc"])
    jump = right.index([pc-124, pc-60, 1, 1])
    first, last = map(array, array(rtl["last_writes"]))
    require(first[1:] == [pc-128, 0, pc-124] and last[1:] == [pc-124, left.index(right[jump]), pc-60]
            and integer(first[0]) < integer(last[0]) < integer(rtl["t"]), "missing FENCE invalidation")
    corrected = plru(plru(integer(minor["bits"]), 0), jump)
    invalid = [-1, -1, -1, -1]
    require(predictor_state(dict(rtl, ways=[invalid, *left[1:]])) ==
            predictor_state(dict(minor, ways=[invalid, *right[1:]], bits=corrected)),
            "unexplained ras8 opening")


def replay_nested_returns(window: Row) -> Row:
    """Counterfactual for the eight nested links, including empty-RAS S1 hits.

    Only the entry state may differ. Derive each call/return and its actual
    target from the dynamic path, not the recorded BTB outcomes.
    """
    initial = obj(window["initial"])
    table = [array(item)[:2] if item is not None else None for item in array(initial["ways"])]
    bits = integer(initial["bits"])
    pcs = list(map(integer, array(window["pcs"])))
    require(len(pcs) == 31 * 64, "unexpected ras8 invalidation window")
    hits: list[list[object]] = []
    writes: list[list[object]] = []
    stack = list(map(integer, array(initial["stack"])))

    def lookup(pc: int) -> int | None:
        return next((i for i, entry in enumerate(table) if entry and entry[0] == pc), None)

    for start in range(0, len(pcs), 31):
        # jal; seven (save, jal); leaf add, ret; seven (restore, ret).
        for index in (start, *range(start + 2, start + 31, 2)):
            pc = pcs[index]
            dest = pcs[index + 1] if index + 1 < len(pcs) else pcs[start] + 4
            call = index < start + 16
            way = lookup(pc)
            entry = table[way] if way is not None else None
            raw = integer(entry[1]) if entry else None
            ras = not call and bool(stack)
            if call:
                stack = [pc + 4, *stack[:5]]
            elif ras:
                raw = stack.pop(0)
                require(raw == dest, "unexpected nested return target")
            hits.append([pc, int(way is not None), way, raw if way is not None else None])
            if way is not None:
                bits = plru(bits, way)
                if raw == dest:
                    continue
            if not call and not ras:
                # The two younger S1 reads can affect replacement even
                # when an unresolved indirect suppresses S2 allocation.
                nxt = raw if raw is not None else pc + 4
                for _ in range(2):
                    hit = lookup(nxt)
                    if hit is None:
                        nxt += 4
                    else:
                        bits = plru(bits, hit)
                        nxt = integer(array(table[hit])[1])
            victim = plru(bits) if way is None else way
            bits = plru(bits, victim)
            table[victim] = [pc, dest]
            writes.append(["install", pc, victim, dest])
    return {"responses": hits, "mutations": writes}


def checked_btb_window(name: str, packet: Row, observed: Row, indirect: bool) -> None:
    """Way labels are fixed by the initial pairing, never by observed outcomes."""
    require(packet["pcs"] == observed["pcs"] and array(packet["pcs"]), f"BTB dynamic order {name}")
    initial, other = obj(packet["initial"]), obj(observed["initial"])
    require(predictor_state(initial) == predictor_state(other), f"BTB opening {name}")
    ways = array(initial["ways"])
    labels = [ways.index(entry) for entry in array(other["ways"])]
    expected = btb_events(packet, list(range(28)))
    actual = btb_events(observed, labels)
    if indirect:
        # Only the missed JALR whose successor is already in the frontend
        # may have a MEM installation in Minor but none in RTL.
        pcs = array(packet["pcs"])
        require(not expected["mutations"] and len(pcs) == 3 * len(array(expected["responses"])),
                "unexpected indirect RTL updates")
        # Each JALR misses. No hit touches PLRU between the MEM installs.
        # Select in physical Minor order, then translate to the paired labels.
        bits = integer(other["bits"])
        writes: list[list[object]] = []
        for i, response in enumerate(map(array, array(expected["responses"]))):
            pc = integer(pcs[3*i+1])
            require(response == [pc, 0, None, None] and pcs[3*i+2] == pc + 8,
                    "unexpected indirect redirect")
            victim = plru(bits)
            writes.append(["install", pc, labels[victim], pc + 8])
            bits = plru(bits, victim)
        expected["mutations"] = writes
    btb_order(expected, actual, name)


def occupied_state(state: Row) -> Row:
    """Preserve invalid slots in the same tree; never infer a replacement."""
    ways = array(state["ways"])
    mask = sum(1 << i for i, way in enumerate(ways) if way is not None)
    require(state.get("active", (1 << 28) - 1) == mask, "BTB active mask")
    return dict(state, ways=[way if way is not None else [-1]*4 for way in ways])


def strict_window(name: str, expected: Row, observed: Row) -> None:
    directions = list(map(array, array(expected["directions"])))
    require(observed["directions"] == directions and
            observed["writes"] == [r[:3] + r[4:] for r in directions], f"BHT read/write order {name}")
    left, right = (dict(side, initial=occupied_state(obj(side["initial"]))) for side in (expected, observed))
    checked_btb_window(name, left, right, False)


def wb_refill_shift(minor: list[Row], rtl: list[Row]) -> bool:
    """Recognize only the measured 128-window refill, including its WB rotation."""
    if len(minor) != 11 * (64 + 128) or len(rtl) != len(minor):
        return False
    # The MULH was already issued. Six independent writers miss their
    # original WB slots; the consumer then regains three cycles of overlap.
    producer = 957
    if (rtl[producer]["issue"] != [323] or rtl[producer]["wb"] != [333] or
            rtl[producer + 3]["pc"] != 0x80401100 or rtl[producer + 9]["issue"] != [349]):
        return False
    for i, (a, b) in enumerate(zip(minor, rtl, strict=True)):
        if (a["window"] != b["window"] or a["pc"] != b["pc"] or
                a["operand_ready"] != b["operand_ready"] or a["memory_response"] != b["memory_response"]):
            return False
        shift = 0 if i < producer + 3 else -17 if i < producer + 9 else -14
        rank = 6 if i == producer else -1 if producer + 3 <= i < producer + 9 else 0
        delay = 2 if i == producer else 0
        if (integer(a["write_order"]) != integer(b["write_order"]) + rank or
                a["issue"] != [integer(array(b["issue"])[0]) + shift] or
                a["wb"] != [integer(array(b["wb"])[0]) + shift + delay]):
            return False
        expected = [[integer(t) + shift + (delay if kind == "wb" else 0), kind, value]
                    for t, kind, value in map(array, array(b["events"]))]
        if a["events"] != expected:
            return False
    return True


class Judge:
    def __init__(self, root: Path, source: Path = C, *, control_parent: Path | None = None,
                 origin: Path | None = None) -> None:
        self.root: Path = root
        local = evidence_root(control_parent or root)
        self.origin: Path = origin or local
        self.control_parent = control_parent
        self.retry = local != (control_parent or root)
        # A retry may have closed the first sealed step in its own run
        # directory. Preserve logical refs during replay, but audit the
        # physical names the closing node actually signed.
        self.history_root: Path | None = None
        receipt = local / "task-10-rocket-cpu-calibration.json"
        if receipt.is_file():
            result = Path(string(obj(decode(receipt.read_bytes())["step"])["path"]))
            # Other QA replicas have their own history and keep the
            # original receipt's absolute path, outside their root.
            if result.is_relative_to(receipt.parent / "retries/10"):
                require(result.parts[-4:] == ("run", "judged", "step-10", "result.json") and
                        result.resolve() == result, "invalid step-10 adoption")
                self.history_root = result.parents[2]
        self.int_root: Path | None = (control_parent or root) if self.retry else None
        receipt = self.origin / "task-11-rocket-cpu-calibration.json"
        if not self.retry and receipt.is_file():
            published = decode(receipt.read_bytes())
            if published.get("next_allowed") is True:
                result = Path(string(obj(published["step"])["path"]))
                if result.is_relative_to(self.origin / "retries/11"):
                    require(result.parts[-4:] == ("run", "judged", "step-11", "result.json") and
                            evidence_root(result.parents[2]) == self.origin and result.resolve() == result,
                            "invalid step-11 adoption")
                    self.int_root = result.parents[2]
        self.candidate_dir: Path | None = None
        self.issuer: Judge | None = None
        self.source: Path = source
        self.verified: dict[str, str] = {}
        self.last_start = 0
        self.qa_rows: dict[str, Row] = {}
        self.inputs: dict[str, str] = {}
        self.artifacts: dict[str, str] = {}
        self.outputs: dict[str, str] = {}  # Written by execute() after the seal audit.
        self.hashes: dict[Path, str] = {}
        self.rows: list[Row] = []
        self.builds: dict[str, tuple[object, object]] = {}
        self.content: dict[str, str] = {}
        self.runs: dict[str, Row] = {}
        self.manifests: dict[str, str] = {}
        self.probes: Manifest = {}
        self.kernels: Manifest = {}
        self.rv64: dict[str, str] = {}
        self.rtl: Records = {}
        self.train: set[str] = set()
        self.held: set[str] = set()
        self.control: set[str] = set()
        self.dev: set[str] = set()
        self.contract: Row = decode(self.read("inputs/contract-v1.json", LOCK))
        spec = self.read("@/gemmini-gates.tsv", GATES)
        self.gates: dict[Key, bool] = {}
        for row in table(spec, strings(self.contract["gemmini"])):
            k = row["test"], row["metric"], int(row["ordinal"])
            require(k not in self.gates and row["gate"] in ("0", "1"), "gate key")
            self.gates[k] = row["gate"] == "1"
        self.directed: set[str] = {k[0] for k, gate in self.gates.items() if gate}

    def columns(self, section: str, field: str = "columns") -> list[str]:
        return strings(obj(self.contract[section])[field])

    def path(self, ref: str) -> Path:
        base, name = (self.source, ref[2:]) if ref.startswith("@/") else (self.root, ref)
        if self.control_parent and not ref.startswith("@/"):
            step = self.root.parents[2].name.removeprefix("task-")
            if not ref.startswith((f"measure/step-{step}/", f"judged/step-{step}/")):
                base = self.control_parent
        if self.retry and base != self.source and not (ref + "/").startswith(
                ("measure/step-11/", "judged/step-11/", "task-11/", "access.jsonl/")):
            base = self.origin
        if self.history_root is not None and ref.startswith((
                "inputs/", "measure/old/", "measure/rtl/", "measure/rtl-rebuild/",
                "measure/step-9/", "measure/step-10/", "measure/task9-scope.md",
                "judged/baseline/", "judged/step-9/", "judged/step-10/")):
            base = self.history_root
        if self.int_root is not None and base == self.origin and (ref + "/").startswith(
                ("measure/step-11/", "judged/step-11/", "task-11/")):
            base = self.int_root
        if self.candidate_dir is not None and ref.startswith("measure/candidate/"):
            base, name = self.candidate_dir, ref.removeprefix("measure/candidate/")
        path = base / name
        require(not Path(name).is_absolute() and path.resolve().is_relative_to(base.resolve()),
                f"invalid reference {ref}")
        return path

    def read(self, ref: str, expected: str | None = None) -> str:
        data = self.path(ref).read_bytes()
        sha = digest(data)
        self.inputs[ref] = sha
        require(expected is None or expected == sha, f"digest mismatch: {ref}")
        return data.decode()

    def obj(self, ref: str) -> Row:
        return decode(self.read(ref))

    def history(self) -> Row:
        frozen = self.read("inputs/frozen.sha256").splitlines()
        for name, sha in HISTORY.items():
            require(f"{sha}  workloads/gemmini-tests/calibration/{name}" in frozen, name)
        ref = self.read("@/rtl-reference.tsv", HISTORY["rtl-reference.tsv"])
        old = self.read("@/compare-final.txt", HISTORY["compare-final.txt"])
        rtl: dict[Key, int] = {}
        ordinal: Counter[tuple[str, str]] = Counter()
        for line in ref.splitlines():
            if line and not line.startswith("#"):
                t, m, cycles = line.split("\t")
                rtl[t, m, ordinal[t, m]] = int(cycles)
                ordinal[t, m] += 1
        require(list(rtl) == list(self.gates), "historical coverage")
        ordinal.clear()
        legacy: list[Row] = []
        for line in old.splitlines()[1:]:
            split, t, m, a, b, _, *flag = line.split()
            k = t, m, ordinal[t, m]
            ordinal[t, m] += 1
            require(rtl[k] == int(a), "historical RTL")
            row = ratio(k, rtl[k], int(b), self.gates[k])
            gated = t in CALIBRATION and not NOT_GATED.match(m)
            require(bool(flag) == (gated and not row["passed"]), "historical OUT")
            if gated:
                legacy.append(row)
            self.rows.append(dict(row, split=split, old_gate=gated))
        new = [r for r in self.rows if r["gate"]]
        misses = [r["test"] for r in new if not r["passed"]]
        counts = [len(self.rows), stats(legacy)["passed"], len(legacy), stats(new)["passed"], len(new)]
        require(counts == [60, 27, 31, 26, 28] and misses == ["resadd", "tiled_matmul_ws_At"],
                "historical denominator")
        return {"historical_exit": 1, "old": "27/31", "documented": "26/28", "misses": misses,
                "old_only": [r["metric"] for r in legacy if not r["gate"]]}

    def manifests_cpu(self) -> None:
        for kind, path, target in (("probes", "@/cpu/probes.tsv", self.probes),
                                   ("kernels", "@/kernels/manifest.tsv", self.kernels)):
            for row in table(self.read(path), strings(self.contract[kind])):
                name = row["id"]
                require(re.fullmatch(r"[\w.-]+", name) and name not in (".", "..")
                        and name not in self.manifests and name not in GEM | HELD
                        and all(row.values()), f"invalid manifest id: {name}")
                self.manifests[name] = self.inputs[path]
                target[name] = row
        require({r["group"] for r in self.probes.values()} == {*GROUPS, "mixed"}, "probe groups")
        for r in self.probes.values():
            require(r["gate"] in ("1", "0") and r["metric"] in ("aggregate", "repeated")
                    and re.fullmatch("[1-9][0-9]*", r["N"]), "probe gate/metric")
            require(r["gate"] == "1" or r["C-row"] in ("C5", "C6", "C14"), "ungated probe")
            require(r["gate"] == "0" or r["C-row"] != "C14", "C14 must be reported")
        for r in self.kernels.values():
            require(all(re.fullmatch("[0-9a-f]{64}", r[f]) for f in
                        ("inputs_sha256", "expected_sha256", "source_sha256")), "kernel hash")
        self.train = {t for t, r in self.kernels.items() if r["split"] == "train"}
        self.held = {t for t, r in self.kernels.items() if r["split"] == "held"}
        require((len(self.train), len(self.held), len(self.kernels)) == (8, 12, 20), "kernel split")
        # The target oracle is valid only for these frozen inputs and split.
        require(self.inputs["@/kernels/manifest.tsv"] == KERNEL_INPUTS, "kernel manifest digest")
        outputs = self.read("@/kernels/expected-rv64-v1.tsv", RV64_OUTPUTS)
        self.rv64 = unique((r["id"], r["output_sha256"]) for r in table(outputs, ("id", "output_sha256")))
        require(self.rv64.keys() == self.kernels.keys(), "RV64 kernel coverage")
        self.control = set(self.probes) | self.train | {"mvin_mvout"}
        self.dev = self.control | self.directed

    def fields(self, record: Row, names: list[str], nullable: set[str]) -> None:
        for name in names:
            v = record[name]
            if v is None:
                reason = obj(record["null_reasons"])[name]
                require(name in nullable and isinstance(reason, str) and reason.strip(), name)
            elif name in self.columns("types", "integer") or name == "schema":
                _ = integer(v)
            elif name.endswith("_sha256") or name == "commit":
                require(re.fullmatch("[0-9a-f]{40}" if name == "commit" else "[0-9a-f]{64}", string(v)), name)
            elif name == "argv":
                require(v and all(strings(v)), name)
            elif name in self.columns("types", "string"):
                require(isinstance(v, str) and v.strip(), name)

    def program(self, base: str, name: str) -> Records:
        _, build, group, mode = base.split("/")
        path = f"{base}/{name}"
        ref = path + "/run.json"
        run = self.obj(ref)
        cpu = name in self.manifests
        rtl = mode == "rtl"
        nullable: set[str] = {"fast_sha256", "config_sha256"} if rtl else set()
        shared = self.columns("program_run", "fields")
        self.fields(run, shared, nullable)
        htif = uses_htif(build, mode, group)
        require(run["schema"] == 1 and run["id"] == name and run["mode"] == ("htif" if htif else mode),
                f"run identity {ref}")
        require(run["clock_hz"] == 10**9, "clock")
        require(run["functional"] is True and run["exit"] == 0, f"functional exit {ref}")
        require(run["manifest_sha256"] == self.manifests.get(name, GATES), "manifest digest")
        identity = run["commit"], run["fast_sha256"]
        if build == "candidate":
            from .model_contract import model_id
            commit = string(run["commit"])
            if commit not in self.content:
                self.content[commit] = model_id(self.origin, commit)
            content = self.content[commit]
            require(run["model_content_id"] == content, f"changed model content {ref}")
            identity = content, run["fast_sha256"]
        require(self.builds.setdefault(build, identity) == identity, "mixed builds")
        stdout = self.read(path + "/stdout.txt", string(run["stdout_sha256"]))
        if rtl:
            log_ref = path + "/rtl.log"
            logs = [stdout] if "RTL_EXIT" in stdout else []
            if self.path(log_ref).exists():
                logs.append(self.read(log_ref))
            require(logs and all(re.findall(r"RTL_EXIT\s*=\s*(\S*)", text) == ["0"]
                                 for text in logs), f"RTL_EXIT {path}")
            raw = self.read(path + "/rtl.log.stdout", string(run["rtl_stdout_sha256"]))
            host = self.read(path + "/rtl.log.host", string(run["rtl_host_sha256"]))
            require(split_console(raw.encode()) == (stdout.encode(), host.encode()), "RTL console mismatch")
        else:
            args = strings(run["argv"])
            require(("--rocket" in args) == (mode != "plain") and
                    ("--bare-metal" in args) == (mode == "bm"), "wrong model")
            require(args[args.index("--cpu") + 1] == "minor" and args[args.index("--num-cores") + 1] == "1"
                    and args[args.index("--clock") + 1] == "1GHz", "CPU/clock")
            flow = args[args.index("--gemmini-dataflow") + 1] if "--gemmini-dataflow" in args else "both"
            require(flow == ("ws" if group == "ws" else "both"), "dataflow")
            log = self.read(path + "/simout.txt").strip().splitlines()
            cause = exit_cause(string(run["mode"]))
            require(re.fullmatch(rf"Exiting @ tick [1-9]\d* because {cause} \(code 0\)", log[-1]), "guest exit")
            faults = re.findall(r"(?m)^\S*modelFaults\s+(\S+)", self.read(path + "/stats.txt"))
            require(faults and set(faults) == {"0"}, "modelFaults")
            config = decode(self.read(path + "/config.json", string(run["config_sha256"])))
            system = obj(config["system"])
            core = single_cpu(system)
            require(core["type"] in ("BaseMinorCPU", "MinorCPU"), "single Minor")
            require(obj(system["clk_domain"])["clock"] == [1000], "effective clock")
            require(args.count("--calibration-htif") == int(htif), "HTIF mode")
            if build == "candidate":
                from . import launch
                _ = launch.verify(self, path, run, config)
            if base == STRUCTURE:
                require("--calibration-tsi" not in args and "tsi_sha256" not in run and
                        config["full_system"] is True and obj(system["workload"])["bootloader"] == args[-1]
                        and obj(system["workload"])["auto_reset_vect"] is True and
                        obj(system["l2cache"])["tsi_image"] == "" and obj(system["l2cache"])["boot_rom"] is False
                        and obj(system["l2cache"])["tohost"] == 0, "structure must run original BM")
            if htif:
                rtl_run = self.obj(f"measure/rtl/all/rtl/{name}/run.json")
                require(run["elf_sha256"] == run["tsi_sha256"] == rtl_run["elf_sha256"],
                        "HTIF executed ELF/TSI")
                require(args[-4:] == ["--calibration-htif", "--calibration-tsi", args[-1], args[-1]]
                        and args.count("--calibration-tsi") == 1, "HTIF argv")
                workload, l2 = obj(system["workload"]), obj(system["l2cache"])
                policy = obj(obj(core["icache"])["replacement_policy"])
                require(config["full_system"] is True and workload["auto_reset_vect"] is False and
                        workload["reset_vect"] == 0x10040 and workload["bootloader"] == args[-1] ==
                        l2["tsi_image"] and l2["boot_rom"] is True and
                        (policy["boot_rom"] is True if build != "candidate" else
                         policy["type"] == "RocketTsiRP" and policy["initial_state"] == 1 and
                         policy["instruction"] is True), "HTIF config")
                snapshot = "measure/candidate/dev/snapshot" if build == "candidate" else f"measure/{build}/snapshot"
                runtime = self.obj(f"{snapshot}/inputs.json")
                require(run["poll_ticks"] == 290000 and run["rom_sha256"] == ROM_SHA256 and
                        runtime["gem5.fast"] == run["fast_sha256"] and
                        runtime["riscv_gemmini_se.py"] == run["P_sha256"] and
                        runtime["rocket_htif.py"] == run["htif_sha256"], "HTIF snapshot")
                _ = self.read(f"{snapshot}/rocket_htif.py", string(run["htif_sha256"]))
                rom = self.read(f"{snapshot}/rocket_bootrom.hex", string(runtime["rocket_bootrom.hex"]))
                require(digest(bytes.fromhex(rom)) == ROM_SHA256, "HTIF ROM")
                require(self.read(path + "/guest.bin", string(run["stdout_sha256"])) == stdout,
                        "HTIF console")
                check_htif(self.read(path + "/htif.tsv", string(run["transcript_sha256"])),
                           stdout.encode(), int(log[-1].split()[3]))
                require(digest(self.read(path + "/stats.txt").encode()) == run["stats_sha256"], "gem5 ticks")
                require(re.findall(r"MSIP posted at (\d+)", self.read(path + "/simerr.txt")) == ["1024000"],
                        "HTIF boot")
        printed: dict[Key, int] = {}
        keys: list[Key]
        if cpu:
            keys = [(name, self.probes[name]["metric"] if name in self.probes else "cycles", 0)]
        else:
            keys = [k for k in self.gates if k[0] == name]
            require(not re.search(r"(?:Cycles taken: |Ideal cycles: |^CALIB \S+ )\d+[^0-9\s]", stdout, re.MULTILINE),
                    "non-integer output")
            printed = {(name, metric, i): v for metric, values in parse_output(stdout).items()
                       for i, v in enumerate(values)}
            require(list(printed) == keys, f"printed coverage {path}")
        files = [path + ("" if len(keys) == 1 else f"/rows/{name}/{m}/{i}") + "/record.json"
                 for _, m, i in keys]
        folder = self.path(path)
        actual = {f"{path}/{x.relative_to(folder)}" for x in folder.rglob("record.json")}
        require(run["rows"] == files and set(files) == actual and "cycles" not in run, f"rows {path}")
        self.runs[path] = run
        result: Records = {}
        fields = strings(self.contract["record"])
        for k, file in zip(keys, files, strict=True):
            row = self.obj(file)
            self.fields(row, fields, nullable if cpu else
                        nullable | {*IDENTITY, "counter_start", "counter_stop"})
            require(key(row) == k and row["run_ref"] == ref, "row key/run_ref")
            for field in set(fields) & set(shared):
                require(row[field] == run[field], f"run mismatch {field}")
            if base in PARENTS:
                for field in ("started_ns", f"step{PARENTS[base]}_sha256"):
                    require(encode(row[field]) == encode(run[field]), f"run mismatch {field}")
                # The collector serializes the same metadata into every row.
                for field in run.keys() - {"id", "functional", "rows", "stdout_sha256"}:
                    require(encode(row[field]) == encode(run[field]), f"run mismatch {field}")
                for field in ("id", "functional", "rows", "stdout_sha256"):
                    require(field not in row, f"unexpected run field {field}")
            _ = integer(row["cycles"], 1)
            if build == "candidate":
                from . import launch
                proof = launch.region_proof(self, name) if cpu else dict.fromkeys(IDENTITY)
                for field in IDENTITY:
                    require(row[field] == proof[field], f"candidate {field}: {name}")
            if cpu:
                self.counters(row, stdout)
                if build == "candidate":
                    require(row["group"] == (self.probes[name]["group"] if name in self.probes else "kernel")
                            and row["split"] == (self.kernels[name]["split"] if name in self.kernels else "dev"),
                            "candidate group/split")
            else:
                require(row["group"] == "gemmini", f"Gemmini group {file}")
                require(row["split"] == ("held" if name in HELD else "dev"), f"Gemmini split {file}")
                if not rtl and k in self.rtl:
                    check_identity(self.rtl[k], row)
                require(row["cycles"] == printed[k], "printed cycles")
            result[k] = dict(row, record_ref=file)
        return result

    def counters(self, row: Mapping[str, object], stdout: str) -> None:
        t, cycles = string(row["test"]), integer(row["cycles"], 1)
        lines = [s for s in stdout.splitlines() if s.startswith(("RAW ", "CALIB ", "CHECK "))]
        expected = [f"CALIB {t} {cycles}", f"CHECK {t} {row['output_sha256']}"]
        if t in self.kernels:
            spec = self.kernels[t]
            require(row["split"] == spec["split"] and row["input_sha256"] == spec["inputs_sha256"]
                    and row["output_sha256"] == self.rv64[t], "kernel checksum/split")
            require(row["mode"] != "rtl" or cycles <= 10**7, "kernel budget")
        else:
            require(row["group"] == self.probes[t]["group"], "probe group")
        if t in self.probes and self.probes[t]["metric"] == "repeated":
            require(self.probes[t]["N"] == "64", "repeated N")
            for n in (64, 128):
                a, b, d = (integer(row[f"{f}_{n}"]) for f in ("counter_start", "counter_stop", "cycles"))
                require(b - a == d > 0, "raw duration")
                expected.append(f"RAW {t} {n} {a} {b} {d}")
            require(integer(row["cycles_128"]) - integer(row["cycles_64"]) == cycles and
                    all(row[f] == row[f + "_64"] for f in ("counter_start", "counter_stop")), "raw delta")
        else:
            require(not set(self.columns("repeated_probe", "extra_fields")).intersection(row),
                    "unexpected RAW pair")
            require(integer(row["counter_stop"]) - integer(row["counter_start"]) == cycles, "counter delta")
        require(sorted(lines) == sorted(expected), "CALIB/CHECK/RAW")

    def collect(self, base: str, names: set[str], selection: set[str] | None = None) -> Records:
        actual = {x.name for x in self.path(base).iterdir() if x.is_dir()}
        require(actual == names, f"coverage {base}: {sorted(actual ^ names)}")
        rows: Records = {}
        bound = base in PARENTS
        require(bound or not base.startswith("measure/candidate/"), "unbound candidate collection")
        for t in sorted(names if bound or selection is None else selection):
            require(t in names, "unexpected program")
            rows.update(self.program(base, t))
        if bound:
            self.verify_batch(base, names, rows)
            if base.startswith("measure/candidate/"):
                from .model_contract import model_id
                for commit, expected in self.content.items():
                    require(model_id(self.origin, commit) == expected, "changed inputs during batch")
            for row in rows.values():
                row.update(self.qa_rows.get(string(row["record_ref"]), {}))
            if selection is not None:
                return {k: v for k, v in rows.items() if k[0] in selection}
        return rows

    def compare(self, measured: Records, split: str, gated: bool = True) -> list[Row]:
        rows: list[Row] = []
        for k, rec in measured.items():
            t = k[0]
            rtl = self.rtl[k]
            check_identity(rtl, rec)
            active = self.gates.get(k, self.probes[t]["gate"] == "1" if t in self.probes else t in self.train)
            r = ratio(k, rtl["cycles"], rec["cycles"], active and gated, 10 if t in self.train else 5)
            if "cycles_64" in rec:
                r.update(rtl_per_body=f"{rtl['cycles']}/64", gem5_per_body=f"{rec['cycles']}/64")
            r.update(split=split, record_ref=rec["record_ref"], rtl_ref=rtl["record_ref"],
                     output_sha256=rec["output_sha256"])
            if k[1].startswith("cpu_") and split not in ("held", "historical"):
                continue
            rows.append(r)
        self.rows.extend(rows)
        return rows

    def first_touch(self, rows: list[Row], measured: Records, base: str, split: str) -> set[Key]:
        """Only replace the timing gate; preserve the original traces and ratios."""
        if not any(t in self.probes for t, _, _ in COLD):
            return set()
        from .cpu import dram_first
        require(COLD <= measured.keys(), "missing cold measurements")
        replacements = dram_first.compare(self, base, measured[min(COLD)], split)
        dram_first.substitute(rows, replacements)
        self.rows.extend(replacements)
        return {key(row) for row in replacements}

    def reference(self) -> Row:
        names = GEM | HELD | set(self.manifests)
        original = self.collect("measure/rtl/all/rtl", names)
        rebuild = "measure/rtl-rebuild/all/rtl"
        selected = names
        if len(list(self.path(rebuild).iterdir())) == 4:
            # Reduced rerun is valid only with matching independent build inventories.
            a, b = (self.obj(f"{d}/identity.json") for d in ("rtl", "rtl-rebuild"))
            require(a == b and all(a.get(f) for f in ("rtl", "runner", "elf", "ini", "seed")),
                    "independent build identity")
            selected = {x.name for x in self.path(rebuild).iterdir()}
            require({"mvin_mvout", "calib_micro"} <= selected and
                    any(t in self.probes and "add" in t.lower() for t in selected) and
                    any(t in self.train and "dot" in self.kernels[t]["symbol"] for t in selected),
                    "repeat coverage")
        repeat = self.collect(rebuild, selected)
        for k in repeat:
            row = original[k]
            check_identity(row, repeat[k])
            for field in ("cycles", "counter_start", "counter_stop", *self.columns("repeated_probe", "extra_fields")):
                require(row.get(field) == repeat[k].get(field), f"RTL repeat {k} {field}")
        for t in selected:
            a, b = (self.runs[f"measure/{s}/all/rtl/{t}"] for s in ("rtl", "rtl-rebuild"))
            require(a["stdout_sha256"] == b["stdout_sha256"], "RTL repeat stdout")
            require(a["elf_sha256"] == b["elf_sha256"], "RTL repeat ELF")
        manifest: list[Row] = []
        outputs: dict[str, str] = {}
        for suffix, keys in (("1ghz", list(self.gates)), ("cpu", [k for k in original if k[0] in self.manifests])):
            rows = [original[k] for k in keys]
            outputs[f"rtl-reference-{suffix}.tsv"] = tsv(rows, ("test", "metric", "cycles"))
            for row in rows:
                manifest.append({f: row[f] for f in (*KEY, "record_ref", "split", "clock_hz", "commit",
                                                     "cycles", "elf_sha256", "manifest_sha256", *IDENTITY)}
                                | {"unit": "D" if "cycles_64" in row else "cycles",
                                   "sha256": self.inputs[string(row["record_ref"])]})
        outputs["reference-1ghz.json"] = encode({"schema": 1, "rows": manifest}) + "\n"
        for name, data in outputs.items():
            target = self.source / name
            if target.exists():
                require(target.read_bytes() == data.encode(), f"refusing overwrite: {name}")
        for name, data in outputs.items():
            preserve(self.source / name, data)
        self.rows = manifest
        return {"programs": len(names), "legacy": 27, "kernels": 20, "historical_rows": 60}

    def load_rtl(self, names: set[str]) -> None:
        self.rtl = self.collect("measure/rtl/all/rtl", GEM | HELD | set(self.manifests), names)
        _ = self.lock_reference("@/reference-1ghz.json", self.rtl)

    def lock_reference(self, ref: str, rows: Records) -> Row:
        reference = self.obj(ref)
        locked = unique((key(obj(r)), obj(r)) for r in array(reference["rows"]))
        for k, row in rows.items():
            require(locked[k]["sha256"] == self.inputs[string(row["record_ref"])] and
                    all(locked[k][f] == row[f] for f in ("record_ref", "split", "clock_hz", "commit",
                                                          "cycles", "elf_sha256", "manifest_sha256", *IDENTITY)),
                    "reference changed")
        return reference

    def version_manifest(self, name: str) -> dict[str, Row]:
        manifest = self.obj(f"measure/{name}/manifest.json")
        probes = {t: obj(spec) for t, spec in obj(manifest["probes"]).items()}
        groups = strings(VERSIONS[name]["groups"])
        require(manifest["version"] == name and
                probes.keys() == {t for t, r in self.probes.items() if r["group"] in groups},
                "version coverage")
        return probes

    def version_identity(self, probes: Mapping[str, Row], row: Row) -> None:
        """An RTL row of the version is bound to its own ELF and initialized ROI bytes."""
        spec = probes[string(row["test"])]
        image = obj(obj(spec["images"])["rtl"])
        require(row["elf_sha256"] == image["sha256"] and row["roi_sha256"] == spec["roi_sha256"] and
                row["manifest_sha256"] == self.inputs["@/cpu/probes.tsv"],
                f"version ELF identity {row['test']}")

    def check_exception_capture(self, name: str, proof: Row, events: Row) -> None:
        """Bind all laps, raw times, SN and physical descriptors after mechanism replay."""
        for file, data in (("proof.json", proof), ("btb.json", events)):
            capture = self.obj(f"{EXCEPTION_CAPTURE}/{name}/{file}")
            require(encode(data) == encode(capture), f"changed exception capture {name}/{file}")

    def predictor_proof(self, measured: Records, carried: set[Key], *, step: int = 14) -> None:
        """Require paired initial states from the same model but separate ELFs."""
        version = "pred-init-v2"
        _ = self.prior(f"version-{version}")
        probes = self.version_manifest(version)
        for k, row in measured.items():
            t = k[0]
            if t not in probes:
                continue
            spec = probes[t]
            images = obj(spec["images"])
            source = ORDER_PROOF if step == 14 else f"measure/step-{step}/{STEPS[step]}/order"
            proof = self.obj(f"{source}/{t}/proof.json")
            require(proof["manifest"] == self.inputs[f"measure/{version}/manifest.json"]
                    and proof["images"] == images and proof["fast"] == row["fast_sha256"]
                    and proof["config"] == row["P_sha256"], f"stale predictor proof {t}")
            require(row["elf_sha256"] == obj(images["bm" if step == 14 else "rtl"])["base_sha256"]
                    and row["tsi_sha256"] == obj(images["rtl"])["base_sha256"],
                    f"diagnostic image used for timing {t}")
            events = self.obj(f"{source}/{t}/btb.json")
            if step != 14:
                require(proof["rtl"] == self.obj(f"{ORDER_PROOF}/{t}/proof.json")["rtl"] and
                        events["rtl"] == self.obj(f"{ORDER_PROOF}/{t}/btb.json")["rtl"] and
                        proof["executed"] == proof["tsi"] == obj(images["rtl"])["sha256"],
                        f"unbound HTIF predictor proof {t}")
            windows = array(events["rtl"])
            require(len(windows) == len(array(spec["openings"])), f"BTB window coverage {t}")
            starts = [0x80400000 + integer(i) for i in array(spec["openings"]) for _ in range(3)]
            rtl, bm = (list(map(obj, array(proof[side]))) for side in ("rtl", "bm"))
            require(starts and [r["pc"] for r in rtl] == starts and len(bm) == len(starts),
                    f"predictor opening coverage {t}")
            for j, (a, b) in enumerate(zip(rtl, bm, strict=True)):
                if step != 14:
                    require(predictor_state(occupied_state(a)) == predictor_state(occupied_state(b)),
                            f"predictor state mismatch {t}/{j}")
                elif k == RAS8 and k in carried and j < 3:
                    check_fence_opening(a, b)
                else:
                    require(predictor_state(a) == predictor_state(b), f"predictor state mismatch {t}")
            for i, (left, right) in enumerate(zip(windows, array(events["bm"]), strict=True)):
                label = f"{t}/{64 << i}"
                for side, states in ((obj(left), rtl), (obj(right), bm)):
                    require(side["initial"] == states[3*i+2], f"unbound BTB opening {label}")
                require(array(obj(left)["directions"]) == array(obj(right)["directions"]),
                        f"BHT read/write order {label}")
                if step != 14:
                    strict_window(label, obj(left), obj(right))
                elif k == RAS8 and k in carried and i == 0:
                    require(obj(left)["pcs"] == obj(right)["pcs"], "ras8 dynamic path")
                    for side in (obj(left), obj(right)):
                        btb_order(replay_nested_returns(side), btb_events(side, list(range(28))), label)
                else:
                    checked_btb_window(label, obj(left), obj(right), k == INDIRECT and k in carried)
            if step == 14 and k in (INDIRECT, RAS8) and k in carried:
                self.check_exception_capture(t, proof, events)

    def version(self, name: str) -> Row:
        """Reproduce the sealed diagnostic capture inventory, not timing targets."""
        require(name in VERSIONS, "unknown probe version")
        probes = self.version_manifest(name)
        base = self.collect("measure/rtl/all/rtl", GEM | HELD | set(self.manifests), set(probes))
        _ = self.lock_reference("@/reference-1ghz.json", base)
        rows = self.collect(f"measure/{name}/probes/rtl", set(probes))
        reference: list[Row] = []
        for k, row in rows.items():
            self.version_identity(probes, row)
            old = base[k]
            spec = probes[k[0]]
            # Only the predictor initialization differs: the timed body,
            # its inputs and the printed observation are the parent's.
            require(old["elf_sha256"] == obj(obj(spec["images"])["rtl"])["base_sha256"] and
                    all(old[f] == row[f] for f in ("group", "split", "input_sha256", "output_sha256")) and
                    old["roi_sha256"] != row["roi_sha256"], f"version parent identity {k[0]}")
            reference.append({f: row[f] for f in (*KEY, "record_ref", "split", "clock_hz", "commit",
                                                 "cycles", "elf_sha256", "manifest_sha256", *IDENTITY)}
                             | {"unit": "D" if "cycles_64" in row else "cycles",
                                "sha256": self.inputs[string(row["record_ref"])],
                                "base_cycles": old["cycles"], "base_elf_sha256": old["elf_sha256"],
                                "init_sha256": spec["init_sha256"]})
        outputs = {f"rtl-reference-{name}.tsv": tsv(reference, ("test", "metric", "cycles")),
                   f"reference-{name}.json": encode({
                       "schema": 1, "version": name, "step": VERSIONS[name]["step"],
                       "manifest_sha256": self.inputs[f"measure/{name}/manifest.json"],
                       "rows": reference}) + "\n"}
        for file, data in outputs.items():
            target = self.source / file
            if target.exists():
                require(target.read_bytes() == data.encode(), f"refusing overwrite: {file}")
        for file, data in outputs.items():
            preserve(self.source / file, data)
        self.rows = reference
        return {"version": name, "programs": len(rows), "step": VERSIONS[name]["step"],
                "changed": sum(r["cycles"] != r["base_cycles"] for r in reference)}

    def development(self, stage: str) -> Row:
        names = {"train": self.train, "probes": set(self.probes), "gemmini-dev": self.directed}
        selected = names.get(stage, self.dev)
        self.load_rtl(selected)
        build = "old" if stage == "baseline" else "candidate"
        measured = self.collect(f"measure/{build}/dev/bm", self.dev, selected)
        rows = self.compare(measured, stage)
        if stage == "probes":
            self.first_touch(rows, measured, CANDIDATE, stage)
        if stage == "baseline":
            plain = self.collect("measure/old/control/plain", self.control)
            _ = self.collect("measure/old/train/se", self.train)
            gem = [r for r in rows if self.gates.get(key(r))]
            passed = [key(r) for r in gem if r["passed"]]
            return {"B0": len(passed), "passes": passed,
                    "plain_configs": {k[0]: v["config_sha256"] for k, v in plain.items()},
                    "train": stats([r for r in rows if r["test"] in self.train]),
                    "misses": [key(r) for r in rows if r["gate"] and not r["passed"]]}
        if stage == "gemmini-dev":
            return self.nonregression(rows)
        summary = stats([r for r in rows if r["gate"]])
        ok = summary["passed"] == summary["count"] and (stage != "train" or summary["geomean_pass"])
        return dict(summary, ok=ok)

    def nonregression(self, rows: list[Row]) -> Row:
        return self.pass_set(rows, self.prior("baseline"))

    def pass_set(self, rows: list[Row], before: Mapping[str, object]) -> Row:
        gated = [r for r in rows if self.gates.get(key(r))]
        require(len(gated) == 28, "Gemmini coverage")
        passed = {key(r) for r in gated if r["passed"]}
        lost = pass_keys(before) - passed
        return dict(stats(gated), B0=before["B0"], lost=sorted(lost),
                    ok=not lost and len(passed) >= max(26, integer(before["B0"])))

    def prior(self, version: str) -> Row:
        result = self.obj(f"judged/{version}/result.json")
        require(result["stage"] == version and result["exit"] == 0, f"prerequisite {version}")
        if version.startswith("step-"):
            require(array(result["rows"]), f"empty history {version}")
        if version == "step-10":
            history = self.read("judged/step-10/carry-forward.tsv",
                                string(obj(result["artifacts"])["carry-forward.tsv"]))
            require(table(history, CARRY), "empty step-10 carry-forward history")
        # Replay the same computation without publishing anything. A receipt
        # cannot choose which inputs, rows or derived fields are checked.
        if version not in self.verified:
            replay = Judge(self.root, self.source, control_parent=self.control_parent, origin=self.origin)
            replay.verified = self.verified
            replay.qa_rows = self.qa_rows
            replay.check_closed(version)
            replay.manifests_cpu()
            match version:
                case "baseline" | "probes" | "train" | "gemmini-dev":
                    summary = replay.development(version)
                case "freeze":
                    summary = replay.freeze()
                case "parity-held" | "parity-train":
                    summary = replay.parity(version.removeprefix("parity-"))
                case "gemmini":
                    summary = replay.gemmini()
                case "held":
                    summary = replay.held_result()
                case _ if version.startswith("version-"):
                    summary = replay.version(version.removeprefix("version-"))
                case _ if version.startswith("step-"):
                    number = int(version[5:])
                    summary = replay.step(number, STEPS[number], replay=True)
                case _:
                    # Non-prerequisite commands are opened only for QA copies.
                    summary = None
            if summary is not None:
                expected = build_result(replay, version, summary)
                require(expected["exit"] == 0 and encode(expected) == encode(result),
                        f"inconsistent prerequisite {version}")
                self.verified[version] = digest(encode(result).encode())
        if version in self.verified:
            require(self.verified[version] == digest(encode(result).encode()), f"changed {version}")
        for ref, sha in obj(result["inputs"]).items():
            if ref == "binary":
                continue
            if ref not in self.inputs:
                # Check identity without decoding measurements outside this split.
                self.inputs[ref] = digest(self.path(ref).read_bytes())
            require(self.inputs[ref] == sha, f"stale input {ref}")
        for file, sha in obj(result["artifacts"]).items():
            _ = self.read(f"judged/{version}/{file}", string(sha))
        return result

    def check_closed(self, version: str) -> None:
        if version not in ("reference", "baseline") and not version.startswith(("step-", "version-")):
            require(not table(self.read("@/carry-forward.tsv"), CARRY), "open carry-forward ledger")
            parent = self.adopt_revisit()
            collection = self.obj(f"{CANDIDATE}.json")
            require(collection["step28_sha256"] == parent, "stale step-28 node at candidate collection")

    def adopt_revisit(self) -> str:
        revisit = self.prior("step-28")
        require(integer(revisit["last_start_ns"], 1) < self.step_receipt(28),
                "step-28 receipt predates cache collection")
        return self.inputs["nodes/28.json"]

    def evidence_file(self, name: str, expected: object) -> Path:
        """Resolve published paths against the original root, including in QA copies."""
        path = Path(name)
        require(re.fullmatch("[0-9a-f]{64}", string(expected)), f"invalid digest {name}")
        if path.is_relative_to(self.origin):
            path = path.relative_to(self.origin)
        if not path.is_absolute():
            name = str(path)
            path = self.path(name)
        require(path.is_file(), f"missing evidence {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual == expected and self.inputs.get(name, actual) == actual, f"stale evidence {name}")
        if not Path(name).is_absolute():
            self.inputs[name] = actual
        return path

    def evidence_refs(self, value: object) -> None:
        """Check path/hash pairs, including QA cases and prior-attempt references."""
        for name, expected in references(value):
            _ = self.evidence_file(name, expected)

    def step_receipt(self, number: int) -> int:
        """Verify the adopted node, its inputs and the result replayed by prior()."""
        node = self.obj(f"nodes/{number}.json")
        ref = f"task-{number}-rocket-cpu-calibration.json"
        status = "PASS-with-revisit" if number == 10 else "PASS"
        require(integer(node["task"]) == number and node["status"] == status and
                node["receipt"] == str(self.origin / ref), f"unverified node {number}")
        receipt = decode(self.read(ref, string(node["sha256"])))
        inputs = obj(node["inputs"])
        require(inputs and inputs == obj(receipt["inputs"]), f"node {number} inputs disagree with receipt")
        # Only the node holds its seal. The receipt binds the seal's digest.
        for key, value in node.items():
            if key not in ("receipt", "sha256", "seal"):
                require(encode(receipt[key]) == encode(value), f"node {number} mismatch {key}")
        for name, expected in inputs.items():
            _ = self.evidence_file(name, expected)
        self.evidence_refs(receipt)
        if "artifacts" in receipt:
            manifest = obj(receipt["artifacts"])
            path = self.evidence_file(string(manifest["path"]), manifest["sha256"])
            for name, expected in decode(path.read_bytes()).items():
                _ = self.evidence_file(name, expected)
        result = f"judged/{judgment(number)}/result.json"
        require(result in self.inputs, f"missing replay of {judgment(number)}")
        step = obj(receipt["step"])
        # QA reads a local copy, but its receipt and launch argv still name
        # the original publication, including a step-11 retry when adopted.
        published = self.int_root if number == 11 and self.int_root else self.origin
        require(step["sha256"] == self.inputs[result] and
                (number == 10 or step["path"] == str(published / result)),
                f"unverified step-{number} receipt")
        completed = integer(receipt["completed_ns"], 1)
        if number != 10:
            require(integer(self.obj(result)["last_start_ns"], 1) < completed,
                    f"step-{number} receipt predates collection")
        if number == 10:
            require(node["next_allowed"] is True, "step-10 not adopted")
        elif number == 15:
            require(str(self.origin / "judged/step-14/result.json") in inputs, "missing step-14 input")
            parent = obj(receipt["parent"])
            require(parent["path"] == str(self.origin / "nodes/10.json") and
                    self.step_receipt(10) < completed, "unverified step-10 parent")
        elif number == 28:
            require(all(str(self.origin / path) in inputs for path in
                        ("nodes/15.json", "measure/step-28/cache/bm.json")), "missing step-28 input")
        elif number in JUDGMENTS:
            parent = 28 if number == 16 else number - 1
            require(str(self.origin / f"nodes/{parent}.json") in inputs, f"missing step-{parent} input")
        return completed

    def batch_parent(self, base: str) -> tuple[str, int]:
        number = PARENTS[base]
        stage = judgment(number)
        if stage not in self.verified or f"judged/{stage}/result.json" not in self.inputs:
            _ = self.prior(stage)
        completed = self.step_receipt(number)
        return self.inputs[f"nodes/{number}.json"], completed

    def hash(self, path: Path) -> str:
        if path not in self.hashes:
            with path.open("rb") as stream:
                self.hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
        return self.hashes[path]

    def key(self, path: Path) -> str:
        """Seal names: @/ for judge sources, origin-relative evidence, absolute elsewhere."""
        if path.is_relative_to(self.source):
            return "@/" + str(path.relative_to(self.source))
        return str(path.relative_to(self.origin) if path.is_relative_to(self.origin) else path)

    def locate(self, key: str, base: Path) -> Path:
        if key.startswith("@/"):
            return self.source / key[2:]
        return Path(key) if Path(key).is_absolute() else base / key

    def seal_step(self, step: int, receipt: Row | None = None) -> Row:
        """Whole-evidence manifest of one step: every file it read or produced.

        Publishing a judgment seals what the open step holds so far. A receipt
        closes the step: its node then lists each owned directory as a complete
        set and keeps the access history through the step's first successful
        judgments. QA replicas in task-N/controls stay outside the seal.
        """
        files: dict[str, str] = {}

        def add(path: Path) -> None:
            files[self.key(path)] = self.hash(path)

        stages = [s for s, n in STAGES.items() if n == step and self.path(f"judged/{s}/result.json").is_file()]
        require(stages, f"seal: no step-{step} judgment")
        refs: set[str] = set()
        for stage in stages:
            if receipt is not None:
                _ = self.check_seal(decode(self.path(f"judged/{stage}/seal.json").read_bytes()), self.origin)
            refs.update(obj(decode(self.path(f"judged/{stage}/result.json").read_bytes())["inputs"]))
        refs.discard("binary")
        consumed = {"/".join(ref.split("/")[:4]) for ref in refs if ref.startswith("measure/") and ref.count("/") > 3}
        dirs = [d for d in owned(step) if (self.root / d).is_dir()]
        controls = self.root / f"task-{step}/controls"
        for ref in sorted(refs):
            add(self.path(ref))
        for ref in [*(f"{d}.json" for d in sorted(consumed)), *PRODUCED.get(step, ())]:
            if self.path(ref).is_file():
                add(self.path(ref))
        for folder in sorted({*consumed, *dirs, f"task-{step}"}):
            for path in self.path(folder).rglob("*"):
                if path.is_file() and not path.is_relative_to(controls):
                    add(path)
        history = self.root / "access.jsonl"
        data = history.read_bytes() if history.is_file() else b""
        size = len(data)
        if receipt is not None:
            pairs = [*obj(receipt["inputs"]).items(), *references(receipt)]
            if "artifacts" in receipt:
                manifest = Path(string(obj(receipt["artifacts"])["path"]))
                pairs.extend(decode(manifest.read_bytes()).items())
            for name, expected in pairs:
                path = Path(name) if Path(name).is_absolute() else self.path(name)
                require(path.is_file() and self.hash(path) == expected, f"seal: changed {name}")
                add(path)
            # End at the step's first successful judgments, so that rewriting
            # the same node later seals the same history.
            ends: dict[str, int] = {}
            offset = 0
            for line in data.splitlines(keepends=True):
                offset += len(line)
                row = decode(line)
                if row["mode"] == "judge" and row["exit"] == 0 and not row["control"] and row["stage"] in stages:
                    _ = ends.setdefault(string(row["stage"]), offset)
            require(ends, f"seal: no step-{step} access history")
            size = max(ends.values())
        return {"schema": 1, "files": files, "logs": {self.key(history): [size, digest(data[:size])]},
                "sets": sorted(self.key(self.root / d) for d in dirs) if receipt is not None else []}

    def check_seal(self, seal: Row, base: Path) -> dict[str, str]:
        """Re-hash a seal. A changed, missing or unlisted file is evident."""
        files = {string(k): string(v) for k, v in obj(seal["files"]).items()}
        for key, expected in files.items():
            path = self.locate(key, base)
            require(path.is_file(), f"seal: missing {key}")
            require(self.hash(path) == expected, f"seal: changed {key}")
        for folder in strings(seal["sets"]):
            top = self.locate(folder, base)
            extra = [name for path in sorted(top.rglob("*")) if path.is_file()
                     and (name := f"{folder}/{path.relative_to(top)}") not in files]
            require(not extra, f"seal: unsealed {''.join(extra[:1])}")
        for key, value in obj(seal["logs"]).items():
            size, expected = array(value)
            path = self.locate(key, base)
            data = path.read_bytes()[:integer(size)] if path.is_file() else b""
            require(len(data) == size and digest(data) == expected, f"seal: changed {key}")
        return files

    def seal_chain(self, step: int) -> dict[str, str]:
        """Verify every closed step before `step`, newest first, back to the first seal."""
        covered: dict[str, str] = {}
        successor: dict[str, str] | None = None
        for number in reversed(CHAIN[:CHAIN.index(step)]):
            ref = f"nodes/{number}.json"
            require((self.origin / ref).is_file(), f"seal: missing {ref}")
            raw = (self.origin / ref).read_bytes()
            node = decode(raw)
            seal = obj(node["seal"])
            receipt = Path(string(node["receipt"])).read_bytes()
            require(node["seal_sha256"] == digest(encode(seal).encode()) == decode(receipt)["seal_sha256"]
                    and node["sha256"] == digest(receipt), f"seal: digest {ref}")
            # The successor sealed this node's bytes when it read them.
            require(successor is None or successor.get(ref) == digest(raw), f"seal: chain {ref}")
            successor = self.check_seal(seal, self.origin)
            covered.update(successor)
        return covered

    def verify_seals(self, step: int) -> dict[str, str]:
        """Verify closed nodes and every publication already made in this step."""
        covered = self.seal_chain(step)
        # Replay follows computational dependencies, not publication order.
        for prior, number in STAGES.items():
            if number != step:
                continue
            path = self.path(f"judged/{prior}/seal.json")
            if not path.parent.exists():
                continue
            require(path.is_file(), f"seal: missing judged/{prior}/seal.json")
            covered.update(self.check_seal(decode(path.read_bytes()), self.origin))
        return covered

    def audit(self, step: int, covered: Mapping[str, str]) -> None:
        """Check the judgment's reads against the verified evidence."""
        position = CHAIN.index(step)
        if not position:
            return  # The first sealed step adopts its unsealed history by sealing it.
        closed = {name for n in CHAIN[:position]
                  for name in (f"nodes/{n}.json", f"task-{n}-rocket-cpu-calibration.json")}
        current = (*owned(step), f"task-{step}", f"retries/{step}")
        for ref, sha in self.inputs.items():
            # Read only sealed files, verified nodes or this step's own evidence.
            require(ref == "binary" or covered.get(self.key(self.path(ref))) == sha or ref in closed or
                    ref in (*LEDGERS, *PRODUCED.get(step, ())) or
                    any(ref.startswith(folder + "/") for folder in current), f"seal: unsealed {ref}")

    def revisit_output(self, path: str, run: Row, rows: list[Row]) -> int:
        # Use the very bytes validated by program(), including the original guest stream.
        def checked(file: str) -> str:
            ref = f"{path}/{file}"
            return self.read(ref, self.inputs[ref])

        log = checked("simout.txt")
        prefix, marker, tail = log.partition("info: Standard input is not a terminal, disabling listeners.\n")
        cause = exit_cause(string(run["mode"]))
        exit_line = re.search(rf"(?m)^Exiting @ tick ([1-9]\d*) because {cause} \(code 0\)\n\Z", tail)
        if not marker or not exit_line or tail.count("Exiting @") != 1 or tail[:exit_line.start()] != checked("stdout.txt"):
            raise ValueError(f"revisit guest output {path}")
        require(re.findall(r"(?m)^command line: (.*)$", prefix) == [shlex.join(strings(run["argv"]))],
                f"gem5 command line {path}")
        stamp, = re.findall(r"(?m)^gem5 started (.*)$", prefix)
        when = datetime.strptime(stamp, "%b %d %Y %H:%M:%S").replace(tzinfo=UTC)
        # gem5 prints only whole seconds; the launch digest binds the precise start.
        second = int(when.timestamp())
        require(second >= integer(run["started_ns"]) // 10**9, f"pre-launch gem5 output {path}")
        tick = int(exit_line[1])
        stats = checked("stats.txt")
        values = unique(re.findall(r"(?m)^(finalTick|simTicks|simFreq|system\.cpu\.numCycles|"
                                   r"system\.clk_domain\.clock)\s+(\S+)", stats))
        require(values["finalTick"] == values["simTicks"] == str(tick) and values["simFreq"] == "1000000000000"
                and values["system.clk_domain.clock"] == "1000" and "End Simulation Statistics" in stats,
                f"gem5 ticks {path}")
        # CPU quiescence can leave fewer active cycles than elapsed clock periods.
        require(0 < int(values["system.cpu.numCycles"]) * 1000 <= tick, f"CPU cycles {path}")
        counters = re.findall(r"(?m)^COUNTERS.*$", tail)
        expected: list[str] = []
        for row in rows:
            if row["test"] in self.manifests and row["metric"] != "repeated":
                expected.append(f"COUNTERS {row['test']} {row['counter_start']} {row['counter_stop']}")
            if row["test"] not in self.manifests:
                require(row["counter_start"] is None and row["counter_stop"] is None, "legacy counters")
            stop = row.get("counter_stop_128", row["counter_stop"])
            require(integer(row["cycles"]) * 1000 <= tick and
                    (stop is None or integer(stop) * 1000 <= tick), f"counter beyond exit {path}")
        require(counters == expected, f"guest COUNTERS {path}")
        return second * 10**9

    def verify_batch(self, base: str, names: set[str], measured: Records) -> None:
        parent, completed = (self.issuer or self).batch_parent(base)
        chain = Revisit(parent, base)
        records = {string(row["record_ref"]): row for row in measured.values()}
        last = completed
        for name in sorted(names):
            path = f"{base}/{name}"
            run = self.runs[path]
            start = integer(run["started_ns"], 1)
            require(run[chain.field] == parent, f"stale step-{PARENTS[base]} node: {base}")
            require(start > completed and start >= last, f"{base} must run after step-{PARENTS[base]} in order")
            dump = chain.dump(name, start, run)
            args = strings(run["argv"])
            outputs = {self.path(path)}
            if self.candidate_dir is None:
                outputs.add(self.origin / path)
                if self.int_root and base == "measure/step-11/int/bm" and not self.retry:
                    outputs.add(self.int_root / path)
            require(args[1] == "-re" and args[2] in {f"--outdir={p}" for p in outputs}
                    and args[3] == f"--dump-config={dump}"
                    and Path(args[-1]).name == name, f"revisit launch chain {name}")
            command = self.obj(f"{path}/runner.command.json")
            require(strings(command["argv"])[-len(args):] == args and integer(command["exit"]) == 0,
                    f"runner invocation {name}")
            _ = self.read(f"{path}/runner.log", string(command["log_sha256"]))
            _ = self.read(f"{path}/simerr.txt")
            require(self.read(f"{path}/{dump}").strip(), f"empty gem5 dump {name}")
            files = {file: self.inputs[f"{path}/{file}"] for file in (*REVISIT_OUTPUTS, dump)}
            if run["mode"] == "htif":
                files.update({file: self.inputs[f"{path}/{file}"] for file in HTIF_OUTPUTS})
            if base.startswith("measure/candidate/") and name in self.kernels and run["mode"] != "plain":
                from . import launch
                launch.observe(self, path, "diagnostic")
                for file in launch.observed_files("diagnostic", run["mode"] == "htif"):
                    files[file] = self.inputs[f"{path}/{file}"]
                files["regions.json"] = self.inputs[f"{path}/regions.json"]
            if name in WS and base.startswith("measure/candidate/"):
                from . import launch, ws_stream
                if ws_stream.collect_stream(base):
                    for file in (*launch.observed_files("observer", run["mode"] == "htif"), "commands.json"):
                        ref = f"{path}/{file}"
                        files[file] = self.inputs[ref] = self.hash(self.path(ref))
                    self.check_stream(path, args)
            refs = strings(run["rows"])
            for ref in refs:
                files[ref.removeprefix(path + "/")] = self.inputs[ref]
            launched = self.revisit_output(path, run, [records[ref] for ref in refs])
            chain.append(name, start, files)
            last = max(start, launched)
        inventory = self.obj(f"{base}.json")
        require(encode(inventory) == encode(chain.manifest()), "revisit manifest mismatch")
        self.last_start = max(self.last_start, last)

    def check_stream(self, path: str, args: list[str]) -> None:
        from . import launch, ws_stream
        launch.observe(self, path, "observer")
        folder = self.path(path + "/observer")
        require(strings(self.obj(path + "/run.json")["argv"]) == args, "observer parent")
        reduced = ws_stream.reduce_stream(folder, self.read(path + "/stdout.txt"),
                                          self.read(path + "/observer/stats.txt"), measured=self.read(path + "/stats.txt"))
        require(self.obj(path + "/commands.json") == reduced, "OS mixing or changed WS evidence")

    def transfer(self, prior: Mapping[str, str], replay: bool, owner: int, decision: str) -> None:
        """Bind a deadline change to the original row and the signed-step ledger."""
        number = prior["owner"]
        name = "carry-forward-closed.tsv"
        if name not in self.artifacts:
            path = self.path(f"judged/step-{number}/{name}" if replay else "@/" + name)
            self.artifacts[name] = path.read_text()
        matches = [r for r in table(self.artifacts[name], CLOSED)
                   if all(r[f] == prior[f] for f in CARRY)]
        require(len(matches) == 1 and matches[0]["new_owner"] == str(owner) and
                matches[0]["decision"] == decision, f"missing owner-{number} user decision")

    def carry(self, number: int, rows: list[Row], replay: bool) -> set[Key]:
        # Snapshot each open ledger. Rechecking step N after N+1 has closed
        # a debt must use N's observations, not today's mutable source file.
        name = "carry-forward.tsv"
        path = self.path(f"judged/step-{number}/{name}" if replay else "@/" + name)
        text = path.read_bytes().decode()
        self.artifacts[name] = text
        measured = {key(r): r for r in rows}
        prior = {}
        if number > 9:
            snapshot = self.read(f"judged/step-{predecessor(number)}/{name}")
            prior = {(r["test"], r["metric"], int(r["ordinal"])): r for r in table(snapshot, CARRY)}
        opened: set[Key] = set()
        for entry in table(text, CARRY):
            k = entry["test"], entry["metric"], int(entry["ordinal"])
            require(k in measured and k not in opened, "unknown or duplicate carry-forward key")
            require(entry["owner"] in OWNERS, "invalid carry-forward owner")
            require(entry["introduced"] in OWNERS, "invalid carry-forward introduction")
            owner = OWNERS[entry["owner"]]
            introduced = OWNERS[entry["introduced"]]
            require(introduced in STEPS and
                    ORDER.index(introduced) <= ORDER.index(number) < ORDER.index(owner),
                    "carry-forward owner must be later than this step")
            if k in prior:
                same = entry["owner"] == prior[k]["owner"]
                transfer = (prior[k]["owner"] == str(number) and owner == 28 and introduced == 9
                            and ((number == 10 and k in COLD) or (number == 11 and k in POSTED)))
                require(entry["introduced"] == prior[k]["introduced"] and (same or transfer),
                        "carry-forward cannot move its deadline")
                if transfer:
                    self.transfer(prior[k], replay, owner, DECISION if number == 10 else "5행 owner를 28로 이관")
            else:
                require(introduced == number, "backdated carry-forward")
                if number == 11 and k in (OS_REFILL, JALR):
                    decision = "jalr_add: owner를 15로 이관" if k == JALR else "5행 owner를 28로 이관"
                    self.transfer(entry | {"owner": "11"}, replay, owner, decision)
                if number == 12 and k == WB_REFILL:
                    self.transfer(entry | {"owner": "12"}, replay, owner, "wb_overlap: owner를 28로 이관")
                if number == 14 and k in FRONT_DEBTS:
                    self.transfer(entry | {"owner": "14"}, replay, owner, f"{k[0]}: owner를 15로 이관")
                if number == 14 and k == WS_REFILL:
                    self.transfer(entry | {"owner": "14"}, replay, owner, "matmul_ws: 28번으로 이관")
                if number == 14 and k == OS_REFILL:
                    self.transfer(entry | {"owner": "14"}, replay, owner, "matmul_os: owner 28로 다시 이관")
                    closed = table(self.artifacts["carry-forward-closed.tsv"], CLOSED)
                    require(any((r["test"], r["metric"], int(r["ordinal"])) == OS_REFILL
                                and r["introduced"] == "11" and r["owner"] == "28"
                                and r["decision"] == "recovered" for r in closed),
                            "missing OS recovery before reopening")
            if k == JALR:
                require(owner == 15 and introduced == 11, "wrong JALR deadline")
            elif k in FRONT_DEBTS:
                require(owner == 15 and introduced == 14, f"wrong {k[0]} deadline")
            elif k == WS_REFILL:
                require(owner == 28 and introduced == 14 and
                        (number == 15 and k in prior or int(entry["error_cycles"]) == 206),
                        "wrong WS refill observation or deadline")
            elif k == OS_REFILL and introduced == 14:
                require(owner == 28, "wrong reopened OS deadline")
            elif k == WB_REFILL:
                require(owner == 28 and introduced == 12 and
                        (number == 15 and k in prior or int(entry["error_cycles"]) == -14),
                        "wrong WB refill observation or deadline")
            elif k in POSTED and number < 11:
                require(owner == 11 and introduced == 9, "wrong posted deadline")
            elif owner == 28 or (number != 9 and k in REVISIT):
                start = 9 if k in COLD | POSTED else 11 if k == OS_REFILL else 10
                require(owner == 28 and k in REVISIT and introduced == start and number != 9,
                        "unapproved revisit key")
            row = measured[k]
            # With the indirect predictor disabled the existing S2 debt
            # can cross the timing threshold. The exact observation and
            # the issue-only trace constraint still bind this row.
            refreshed = k == JALR and number == 14 and k in prior
            if number == 15 and owner == 28:
                require(k in prior and prior[k]["owner"] == "28", "new revisit requires a decision")
                refreshed = True  # Even a passing observation closes only at 28.
            require((row["gate"] or (owner == 28 and k in L2_REPORT)) and
                    (refreshed or row["passed"] == (k in (JALR, WB_REFILL))) and
                    integer(row["gem5"]) - integer(row["rtl"]) == int(entry["error_cycles"]),
                    "stale carry-forward observation")
            require(entry["evidence"].strip() and not entry["evidence"].startswith("@/") and
                    self.read(entry["evidence"]).strip(),
                    "missing carry-forward evidence")
            if k[0] in self.probes:
                probe = self.probes[k[0]]
                due = 16 if probe["group"] == "mixed" else 9 + GROUPS.index(probe["group"])
                if probe["group"] == "mem" and probe["metric"] == "aggregate":
                    due = 10  # refill time only; blocking order is always checked
                require(owner == due or (due == 10 and owner == 28) or k in (JALR, WB_REFILL, RAS8, PC_ALIAS),
                        "wrong probe carry-forward owner")
            opened.add(k)
        if number == 15:
            require(opened == {k for k, old in prior.items() if old["owner"] == "28"},
                    "missing owner-28 observation")
        return opened

    def step(self, number: int, group: str, *, replay: bool = False) -> Row:
        require(STEPS.get(number) == group, "step group")
        baseline = self.prior("baseline")
        previous = baseline if number == 9 else self.prior(f"step-{predecessor(number)}")
        tests = {t for t, r in self.probes.items() if r["group"] in GROUPS[:ORDER.index(number)]}
        names = self.dev
        self.load_rtl(names)
        base = f"measure/step-{number}/{group}/bm"
        measured = self.collect(base, names)
        rows = self.compare(measured, group)
        if number == 14 and "history_alias" in self.probes:
            t = "history_alias"
            row = measured[t, "repeated", 0]
            proof = self.obj(f"{ORDER_PROOF}/{t}/proof.json")
            require(proof["fast"] == row["fast_sha256"] and proof["config"] == row["P_sha256"],
                    "stale history-alias capture")
            cpu = single_cpu(obj(self.obj(f"{base}/{t}/config.json")["system"]))
            check_predictor(cpu)
            bht = obj(obj(cpu["branchPred"])["conditionalBranchPred"])
            reference, observed = ([decode(line) for line in self.read(
                f"{ORDER_PROOF}/{t}/{side}.jsonl").splitlines()] for side in ("rtl", "bm"))
            check_alias(reference, observed, bht["hashHistory"] is True)
        divergences: list[Row] = []
        blocking: dict[str, object] = {}
        fatal = 0
        for row in rows:
            t = string(row["test"])
            if t not in tests:
                continue
            config = obj(self.obj(f"{base}/{t}/config.json")["system"])
            cpu = single_cpu(config)
            if number >= 11 and t in ("lw_add", "lb_add", "lh_add", "lbu_add", "lhu_add"):
                check_load_bypass(cpu)
            if number >= 12 and self.probes[t]["C-row"] in ("C5", "C6"):
                check_muldiv(cpu)
            if number >= 13 and self.probes[t]["C-row"] == "C7":
                check_fp_formats(cpu)
            if number >= 14 and self.probes[t]["group"] in ("pred", "front"):
                check_predictor(cpu)
                require(obj(obj(cpu["branchPred"])["conditionalBranchPred"])["hashHistory"] is True,
                        "history fold disabled")
            dcache = obj(cpu["dcache"])
            require(dcache["mshrs"] == 1 and dcache["demand_mshr_reserve"] == 0
                    and integer(cpu["executeMaxAccessesInMemory"]) > 1, "blocking cache/LSQ")
            if self.probes[t]["C-row"] == "C12":
                require(dcache["type"] == "RocketDCache" and dcache["size"] == 16384
                        and dcache["assoc"] == 4 and dcache["tag_latency"] == dcache["data_latency"] == 2
                        and obj(dcache["replacement_policy"])["type"] == "RocketDCacheRP"
                        and config["cache_line_size"] == 64 and cpu["executeRocketMemory"] is True,
                        "C12 cache geometry/pipeline")
            if number >= 10:
                l2 = obj(config["l2cache"])
                require(l2["mshrs"] == 10 and l2["assoc"] == 8 and
                        l2["size"] == 524288 and obj(cpu["icache"])["mshrs"] == 1, "L2 geometry")
        # Validate geometry before the ledger, including for negative controls.
        carried = self.carry(number, rows, replay)
        if number in (14, 15):
            # carry() checks the delta. Bind the pointer to that same
            # validated measurement, not an older diagnosis of the debt.
            for entry in table(self.artifacts["carry-forward.tsv"], CARRY):
                k = entry["test"], entry["metric"], int(entry["ordinal"])
                require(entry["evidence"] == measured[k]["record_ref"],
                        f"stale carry-forward evidence {k}")
        if number >= 14:
            self.predictor_proof(measured, carried, step=number)
        deferred = carried & REVISIT if number != 9 else set()
        # Keep the original gates for trace checks if either companion fails.
        trace_rows = [row.copy() for row in rows] if number == 28 else rows
        replacements = self.first_touch(rows, measured, base, group) if number == 28 else set()
        pair_passed = len(replacements) == 2 and replacements <= {
            key(r) for r in rows if r["gate"] and r["passed"]}
        for row in trace_rows:
            t = string(row["test"])
            if t not in tests:
                continue
            revisit = key(row) in deferred
            # “새 탐침으로 판정 (권장)” — report these cold observations, not their timing.
            report_cold = number == 28 and pair_passed and key(row) in COLD
            # “시각 차이는 보고만 (권장)” — only instruction timestamps, never totals or event order.
            report_time = number == 28 and key(row) in {
                ("ic32", "aggregate", 0), ("redirect_refill", "aggregate", 0)}
            jalr = key(row) == JALR and JALR in carried
            later_time = ((number == 9 and self.probes[t]["metric"] == "aggregate") or
                          (number == 14 and self.probes[t]["group"] == "pred") or revisit or report_cold or
                          report_time)
            minor = measured[key(row)]
            rtl = self.rtl[key(row)]
            sides: list[list[Row]] = []
            for record in (minor, rtl):
                trace = string(record["record_ref"]).replace("record.json", "trace.jsonl")
                if (record is rtl and self.probes[t]["group"] == "int" and
                        not self.path(trace).is_file()):
                    # New VCD reductions belong to step 11, never to the
                    # historical RTL collection already sealed by step 10.
                    trace = f"task-11/rtl/{t}/trace.jsonl"
                if (record is rtl and self.probes[t]["group"] == "md" and
                        not self.path(trace).is_file()):
                    trace = f"task-12/rtl/{t}/trace.jsonl"
                if (record is rtl and self.probes[t]["group"] == "fp" and
                        not self.path(trace).is_file()):
                    trace = f"task-13/rtl/{t}/trace.jsonl"
                if record is rtl and number >= 15 and self.probes[t]["group"] in ("pred", "front"):
                    trace = f"task-15/rtl/{t}/trace.jsonl"
                diagnostic = number == 14 and self.probes[t]["group"] == "pred"
                trace_side = "rtl" if record is rtl else "bm"
                if diagnostic:
                    trace = f"{ORDER_PROOF}/{t}/{trace_side}.jsonl"
                entries = [decode(line) for line in self.read(trace).splitlines()]
                require(entries, "empty trace")
                if diagnostic:
                    windows = array(self.obj(f"{ORDER_PROOF}/{t}/btb.json")[trace_side])
                    for index, window in enumerate(map(obj, windows)):
                        body = [r for r in entries if r["window"] == 64 << index]
                        require([r["pc"] for r in body] == window["pcs"], f"BTB path coverage {t}")
                        controls = [r["pc"] for r in body
                                    if int(string(r["instruction"]), 16) & 127 in (99, 103, 111)]
                        require([array(event)[0] for event in array(window["responses"])] == controls,
                                f"BTB response coverage {t}")
                occurrences: Counter[int] = Counter()
                for entry in entries:
                    entry.update(record_ref=f"{ORDER_PROOF}/{t}/proof.json" if diagnostic
                                 else record["record_ref"], trace_ref=trace)
                    require(set(self.columns("first_divergence", "side_fields")) <= entry.keys(),
                            "trace fields")
                    pc = integer(entry["pc"])
                    require(integer(entry["pc_ordinal"]) == occurrences[pc], "dynamic PC")
                    occurrences[pc] += 1
                    events = list(map(array, array(entry["events"])))
                    times = [integer(tick) for tick, _, _ in events]
                    require(times and times == sorted(times), "event order")
                    if number == 28:
                        from .cpu.minor_signals import check_instruction
                        try:
                            check_instruction(entry, events, refill_packets=record is minor and key(row) in COLD)
                        except ValueError as exc:
                            raise ValueError(f"{exc}: {trace_side} {t} pc={pc:#x}") from exc
                sides.append(entries)
            if self.probes[t]["C-row"] in ("C5", "C6"):
                for entries in sides:
                    for rank, index in enumerate(completion_order(entries)):
                        entries[index]["write_order"] = rank
            refill = key(row) == WB_REFILL and WB_REFILL in carried
            observed = refill and wb_refill_shift(sides[0], sides[1])
            cold = (number == 9 and self.probes[t]["metric"] == "aggregate") or key(row) in COLD
            if cold:
                bodies = int(self.probes[t]["N"])
                # The LSQ can initiate an access that the blocking D$ never
                # accepts. Bind D$ accesses and TileLink A.fire independently.
                cache = self.obj(f"{base}/{t}/cache.json")
                checks = []
                for side, name in zip(sides, ("minor", "rtl"), strict=True):
                    accepted = unique(((integer(pc), integer(issue)),
                                       (integer(start), string(kind), integer(reply)))
                                      for pc, issue, start, kind, reply in map(array, array(cache[name])))
                    checks.append(blocking_order(side, bodies, rtl=name == "rtl", accepted=accepted))
                blocking[t] = checks
            stages = ("instruction", "operand_ready", "issue", "memory_response", "wb")
            origin_a, origin_b = (integer(entries[0]["pc"]) for entries in sides)
            first: Row | None = None
            for a, b in zip(sides[0], sides[1], strict=True):
                stage = next((f for f in stages if a[f] != b[f]), None)
                if (integer(a["pc"]) - origin_a != integer(b["pc"]) - origin_b or
                        (number >= 15 and a["pc"] != b["pc"])):
                    stage = "instruction"
                structural = stage == "instruction" or a["pc_ordinal"] != b["pc_ordinal"]
                if a.get("write_order") != b.get("write_order"):
                    structural |= not observed
                    stage = stage or "wb"
                structural |= a["branch_history"] != b["branch_history"]
                different_events = [array(e)[1:] for e in array(a["events"])] != [
                    array(e)[1:] for e in array(b["events"])]
                # Defer only the observed refill/retry differences. PC,
                # instruction, history and independent blocking stay binding.
                protocol = (cold and (number == 9 or revisit)) or (revisit and key(row) in L2_REPORT)
                if not report_cold:
                    structural |= different_events and not protocol
                    structural |= (cold or revisit) and a["operand_ready"] != b["operand_ready"]
                # Only a shifted issue with the same issue-to-WB interval
                # is owned by the frontend. Do not defer any other mismatch.
                shifted = jalr and stage == "issue" and issue_shift(a, b)
                if (a["pc_ordinal"], a["branch_history"], a["events"]) != (
                        b["pc_ordinal"], b["branch_history"], b["events"]):
                    stage = stage or "issue"
                if stage and first is None:
                    first = dict(zip(KEY, key(row)), stage=stage, minor=a, rtl=b)
                # A timing diagnostic must not hide a later structural failure.
                if structural or (stage and row["gate"] and not later_time and not shifted and not observed):
                    fatal += 1
                    break
            if first is not None:
                divergences.append(first)
            elif jalr:
                raise ValueError("stale JALR timing carry-forward")
            elif refill and number < 15:
                raise ValueError("stale WB refill carry-forward")
        self.artifacts["first-divergence.jsonl"] = "".join(encode(d) + "\n" for d in divergences)
        passes = [key(r) for r in rows if r["gate"] and r["passed"]]
        protected = {key(obj(r)) for r in array(baseline["rows"]) if obj(r)["gate"] and obj(r)["passed"]}
        protected.update(pass_keys(previous))
        for item in array(previous.get("carried", [])):
            t, metric, ordinal = array(item)
            prior_key = string(t), string(metric), integer(ordinal)
            if prior_key not in L2_REPORT:  # C14 time stays report-only.
                protected.add(prior_key)
        if replacements:
            protected -= COLD
        lost = protected - set(passes)
        # At 14 the predictor contract is ordered, not redirect latency.
        # Keep all original ratios and the independent B0/prior pass gate.
        timed = tests - {t for t in tests if number == 14 and self.probes[t]["group"] == "pred"}
        timed.update(t for t, _, _ in replacements)
        required = {key(r) for r in rows if r["test"] in timed and r["gate"] and not r["passed"]}
        if number == 9:
            required.update(key(d) for d in divergences if d["test"] in blocking)
        uncovered = (lost | required) - carried
        front: Row = {}
        if number == 15:
            regressions, pending = front_status(rows, pass_keys(previous), carried)
            uncovered.update(regressions)
            front.update(regressions=sorted(regressions), open_for_16=pending)
        return {**front, "ok": not fatal and not uncovered, "passes": passes, "lost": sorted(lost),
                "carried": sorted(carried), "uncovered": sorted(uncovered), "blocking": blocking,
                "divergences": len(divergences), "fatal_divergences": fatal}

    def freeze(self) -> Row:
        before = self.collect("measure/old/dev/bm", self.dev)
        _ = self.collect(CANDIDATE, self.dev)
        probes = self.prior("probes")
        if any(t in self.probes for t, _, _ in COLD):
            from .cpu import dram_first
            # prior() replays both raw traces and imports their input hashes.
            # Do not freeze an old-style pass set with the wrong denominator.
            rows = unique((key(obj(r)), obj(r)) for r in array(probes["rows"]))
            require(all(k in rows and rows[k]["gate"] is False for k in COLD) and
                    all(k in rows and rows[k]["gate"] is True and rows[k]["passed"] is True
                        for k in ((t, "aggregate", 0) for t in dram_first.NAMES)),
                    "incomplete first-touch gates")
        for version in ("train", "gemmini-dev"):
            _ = self.prior(version)
        require(before, "old snapshot")
        _ = self.collect(STRUCTURE, self.dev)
        mapping = table(self.read("task-16/structure.tsv"), self.columns("structure"))
        model = self.obj("task-16/model.json")
        from .model_contract import git, source_hunks
        expected = source_hunks()
        require(sorted(r["diff_hunk"] for r in mapping if r["diff_hunk"]) == expected
                and sorted(strings(model["hunks"])) == expected, "unmapped code hunk")
        require({r["C-row"] for r in mapping} - {"nonstructural", "test bench"} ==
                {f"C{i}" for i in range(1, 19)}, "structure C1-C18 coverage")
        sources: dict[str, list[str]] = {}
        source_hashes: dict[str, str] = {}
        for r in mapping:
            require(bool(r["config_path"]) != bool(r["diff_hunk"]) and r["reason"].strip(),
                    "structure evidence needs exactly one locator")
            if r["C-row"] == "nonstructural":
                require(r["config_path"], "nonstructural hunk")
                if not r["rtl_path_line"]:
                    continue
            if r["C-row"] == "test bench":
                require(r["diff_hunk"].startswith("workloads/gemmini-tests/calibration/rtl"),
                        "not an RTL test bench hunk")
            require(r["C-row"] == "nonstructural" or all(r[f].strip() for f in ("rtl_path_line", "transform", "realized_setting",
                                               "before", "after", "counterexample", "residual")
                        if f not in ("before", "after") or r["diff_hunk"]), "structure evidence")
            for locator in r["rtl_path_line"].split(";"):
                name, _, span = locator.strip().rpartition(":")
                ref = Path(name)
                require(ref.parts and ref.parts[0] == "rtl" and ".." not in ref.parts and
                        ref.suffix in (".scala", ".sv", ".v", ".h", ".cpp", ".cc", ".ini", ".S", ".hex")
                        and re.fullmatch(r"[1-9]\d*(?:-[1-9]\d*)?", span), "structure source locator")
                if name not in sources:
                    source = self.origin / name
                    require(source.is_file() and source.resolve().is_relative_to((self.origin / "rtl").resolve()),
                            f"missing structure source {name}")
                    raw = source.read_bytes()
                    source_hashes[name] = digest(raw)
                    sources[name] = raw.decode().splitlines()
                start, _, stop = span.partition("-")
                lo, hi = int(start), int(stop or start)
                require(lo <= hi <= len(sources[name]) and any(s.strip() for s in sources[name][lo-1:hi]),
                        f"empty structure source {locator}")
        mapped = Counter((r["config_path"], r["before"], r["after"]) for r in mapping if r["config_path"])
        labels = {(r["config_path"], r["before"], r["after"]): r["C-row"] for r in mapping if r["config_path"]}
        nonstructural = {(r["config_path"], r["before"], r["after"]) for r in mapping
                         if r["C-row"] == "nonstructural"}
        changes: list[dict[str, str]] = []
        for t in sorted(self.dev):
            a, b, c = (f"{base}/{t}" for base in ("measure/old/dev/bm", STRUCTURE, CANDIDATE))
            require(self.runs[a]["elf_sha256"] == self.runs[b]["elf_sha256"], f"changed ELF {t}")
            require(self.runs[b]["P_sha256"] == self.runs[c]["P_sha256"], f"changed config source {t}")
            refs = [d + "/config.json" for d in (a, b, c)]
            realized = [self.obj(ref) for ref in refs]
            configs = [leaves(cfg) for cfg in realized]
            # A subtree digest binds the entire finite set of typed (path, value)
            # pairs, including missing and extra keys, not a prefix exemption.
            devices = loader_devices(realized[2])
            boot = "/system/workload/bootloader"
            bm, htif = (encode(strings(self.runs[d]["argv"])[-1]) for d in (b, c))
            require(configs[1][boot] == bm and configs[2][boot] == htif, "structure ELF path")
            old_image = Path(strings(self.runs[a]["argv"])[-1])
            if boot in configs[0]:
                task = 6 if t in self.manifests else 26
                receipt = decode((self.origin / f"task-{task}-rocket-cpu-calibration.json").read_bytes())
                require(configs[0][boot] == encode(str(old_image)) and
                        old_image == Path(string(receipt["elf_root"])) / "bm" / t
                        and self.hash(old_image) == self.runs[a]["elf_sha256"], "old BM ELF")
            for index in (0, 1):
                left, right = configs[index:index + 2]
                for pointer in sorted(left.keys() | right.keys()):
                    old, new = left.get(pointer, ""), right.get(pointer, "")
                    if old == new:
                        continue
                    if index:
                        allowed = (loader_difference(pointer, old, new) or
                                   (not old and devices.get(pointer) == new) or
                                   (pointer == boot and (old, new) == (bm, htif)) or
                                   (pointer == "/system/l2cache/tsi_image" and (old, new) == ('""', htif)))
                        require(allowed, f"model differs by loader: {t} {pointer}")
                    environment = bool(index) or (pointer == boot and bool(old))
                    require(((pointer, old, new) in nonstructural) == environment,
                            f"wrong nonstructural classification {pointer}")
                    require(mapped[pointer, old, new] == 1, f"unmapped {pointer}")
                    if not environment:
                        # The same slot may house different operations in the
                        # two builds. Only removals are owned by the old unit.
                        allowed = config_rows(pointer, realized[1 if new else 0])
                        label = labels[pointer, old, new]
                        require(allowed, f"unmapped structure path {pointer}")
                        require(label in allowed, f"structure label {label} for {pointer}")
                    changes.append({"before_config": refs[index], "after_config": refs[index + 1],
                                    "config_path": pointer, "before": old, "after": new})
        require(set(mapped) == {(r["config_path"], r["before"], r["after"]) for r in changes},
                "unused mapping")
        self.artifacts["config-diff.tsv"] = tsv(changes, self.columns("config_diff"))
        content, fast = self.builds["candidate"]
        commit = self.runs[f"{CANDIDATE}/{min(self.dev)}"]["commit"]
        require(model["gitlink"] == git("rev-parse", "HEAD:gem5") and
                re.fullmatch("[0-9a-f]{64}", string(model["P_sha256"])) and
                all(self.runs[f"{CANDIDATE}/{t}"]["P_sha256"] == model["P_sha256"] for t in self.dev),
                "source identity")
        frozen = {"schema": 1, "commit": commit, "model_content_id": content,
                  "fast_sha256": fast, "clock_hz": 10**9,
                  "opt_sha256": self.obj("measure/candidate/dev/snapshot/inputs.json")["gem5.opt"],
                  "model": model, "structure_sources": source_hashes, "inputs": self.inputs}
        self.outputs["freeze.json"] = encode(frozen) + "\n"
        return {"changes": len(changes), "fast_sha256": fast, "freeze_sha256": digest(encode(frozen).encode())}

    def frozen(self) -> Row:
        frozen = self.obj("freeze.json")
        prior = self.prior("freeze")
        require(digest(encode(frozen).encode()) == prior["freeze_sha256"], "changed freeze")
        require(frozen["inputs"] == prior["inputs"] and frozen["fast_sha256"] == prior["fast_sha256"],
                "freeze identity")
        from .model_contract import model_id
        require(model_id(self.origin, string(frozen["commit"])) == frozen["model_content_id"],
                "changed frozen model")
        self.builds["candidate"] = frozen["model_content_id"], frozen["fast_sha256"]
        return frozen

    def parity(self, split: str) -> Row:
        _ = self.frozen()
        if split == "held":
            _ = self.prior("parity-train")
            _ = self.prior("gemmini")
            names, base, inventory = self.held, "held", self.held | HELD
        else:
            names, base, inventory = self.train, "dev", self.dev
            control = [self.collect(f"measure/{s}/control/plain", self.control) for s in ("old", "candidate")]
            for name in sorted(self.control):
                check_plain(self, name)
            for k, r in control[0].items():
                require(all(r[f] == control[1][k][f] for f in ("cycles", *IDENTITY, "elf_sha256")),
                        "plain regression")
        natural = self.pairs(self.collect(f"measure/candidate/{base}/bm", inventory, names),
                             self.collect(f"measure/candidate/{split}/se", names))
        # Judge the modes from one starting state. The runs above enter the ROI
        # with different L1, predictor and replacement state: report, do not gate.
        aligned = f"measure/candidate/align-{split}"
        self.rows = self.pairs(self.collect(f"{aligned}/bm", names), self.collect(f"{aligned}/se", names))
        self.artifacts[f"parity-{split}.jsonl"] = "".join(encode(p) + "\n" for p in self.rows)
        self.artifacts[f"unaligned-{split}.jsonl"] = "".join(encode(p) + "\n" for p in natural)
        passed = sum(p["delta_cycles"] == 0 for p in self.rows)
        return {"count": len(names), "passed": passed, "ok": passed == len(names),
                "unaligned_delta_cycles": [{f: p[f] for f in (*KEY, "delta_cycles")} for p in natural]}

    def pairs(self, bm: Records, se: Records) -> list[Row]:
        rows: list[Row] = []
        for k in bm:
            pair: dict[str, object] = dict(zip(KEY, k))
            sides: dict[str, Row] = {}
            region: Row = {}
            mappings: list[tuple[list[tuple[int, int]], object]] = []
            for side, r in (("bm", bm[k]), ("se", se[k])):
                ref = string(r["record_ref"]).replace("record.json", "regions.json")
                region = self.obj(ref)
                region.update(self.qa_rows.get(ref, {}))
                pages = array(region["pages"])
                require(pages and region["branch_indices"] and integer(region["instruction_count"], 1),
                        "missing runtime mappings")
                mappings.append(([(integer(va) % 65536, integer(pa) % 65536) for va, pa in map(array, pages)],
                                 region["branch_indices"]))
                sides[side] = dict({f: r[f] for f in ("record_ref", "cycles", *IDENTITY)},
                                  regions_ref=ref, seed=region["seed"], warmup=region["warmup"],
                                  instruction_count=region["instruction_count"])
            require(mappings[0] == mappings[1], "page color/branch index")
            pair.update(sides)
            require(all(sides["bm"][f] == sides["se"][f] for f in (*IDENTITY, "seed", "warmup",
                                                                  "instruction_count")), "pair identity")
            delta = integer(se[k]["cycles"]) - integer(bm[k]["cycles"])
            difference: Row = {}
            if delta:
                difference = obj(region.get("first_difference", {}))
                require(set(difference) <= set(self.columns("parity", "difference_fields")),
                        "difference fields")
            pair.update(delta_cycles=delta, first_difference=difference)
            rows.append(pair)
        return rows

    def gemmini(self) -> Row:
        _ = self.frozen()
        _ = self.prior("parity-train")
        self.load_rtl(GEM)
        both = self.collect("measure/candidate/gem-train/bm", GEM)
        result = self.nonregression(self.compare(both, "gemmini"))
        evidence: list[Row] = []
        cycles: dict[Key, dict[str, int]] = {}
        for mode in ("bm", "se"):
            control = "gem-train" if mode == "bm" else "ws-control"
            if mode == "se":
                both = self.collect("measure/candidate/ws-control/se", WS)
            ws = self.collect(f"measure/candidate/ws/{mode}", WS)
            for t in sorted(WS):
                sides: dict[str, Row] = {}
                timed: list[Row] = []
                for side, group in (("ws", "ws"), ("both", control)):
                    base = f"measure/candidate/{group}/{mode}/{t}"
                    stream = self.obj(base + "/commands.json")
                    commands = array(stream["commands"])
                    require(commands and stream["modelFaults"] == 0 and
                            all(isinstance(kind, str) and not re.search(r"\bos\b", encode([kind, args]), re.IGNORECASE)
                                for kind, args in map(array, commands)), "OS mixing or fault")
                    sides[side] = {"run_ref": base + "/run.json", "commands": commands,
                                   "output": stream["output"], "modelFaults": 0}
                require(all(sides["ws"][f] == sides["both"][f] for f in ("commands", "output")), "WS stream")
                for k in ws:
                    if k[0] == t and self.gates[k]:
                        value = integer(ws[k]["cycles"])
                        require(value == both[k]["cycles"], "WS timed row")
                        cycles.setdefault(k, {})[mode] = value
                        timed.append({"metric": k[1], "ordinal": k[2],
                                      "ws_cycles": value, "both_cycles": both[k]["cycles"]})
                evidence.append({**sides, "test": t, "mode": mode, "timed_rows": timed})
        require(len(cycles) == 21, "WS coverage")
        self.artifacts["ws.jsonl"] = "".join(encode(r) + "\n" for r in evidence)
        result["ws_delta_cycles"] = [dict(zip(KEY, k), delta_cycles=v["se"] - v["bm"])
                                     for k, v in cycles.items()]
        return result

    def held_result(self) -> Row:
        _ = self.frozen()
        for name in ("parity-train", "gemmini", "parity-held"):
            _ = self.prior(name)
        self.load_rtl(self.held | HELD | GEM)
        bm = self.collect("measure/candidate/held/bm", self.held | HELD)
        kernels = self.compare({k: v for k, v in bm.items() if k[0] in self.held}, "held", False)
        historical = self.collect("measure/candidate/gem-train/bm", GEM)
        historical.update({k: v for k, v in bm.items() if k[0] in HELD})
        require(historical.keys() == self.gates.keys(), "60 historical rows")
        _ = self.compare(historical, "historical", False)
        return dict(stats(kernels), historical=60, external_cpu=sum(k[1].startswith("cpu_") for k in historical))

    def seal(self) -> Row:
        frozen = self.frozen()
        versions = ("probes", "train", "gemmini-dev", "parity-train", "gemmini", "parity-held", "held")
        results = {v: self.prior(v) for v in versions}
        history = [decode(line) for line in (self.root / "access.jsonl").read_text().splitlines()]
        order: list[str] = []
        for r in history:
            require(set(self.columns("access", "fields")) <= r.keys(), "access fields")
            if r["control"] or r["exit"] != 0:
                continue
            if r["split"] in ("held", "align-held") and r["mode"] in ("bm", "se"):
                require({"freeze", "parity-train", "gemmini"} <= set(order), "early held measurement")
            if r["stage"] == "held" and r["mode"] == "judge":
                require("parity-held" in order, "early held judgment")
            if r["mode"] == "judge":
                order.append(string(r["stage"]))
        cursor = 0
        for name in (*versions[:3], "freeze", *versions[3:]):
            cursor = order.index(name, cursor) + 1
        gates = {v: {f: r[f] for f in ("count", "passed", "exit")} for v, r in results.items()}
        evidence = {p: h for p, h in self.inputs.items() if p.startswith("measure/candidate/")}
        model = obj(frozen["model"])
        identity = {"gitlink": model["gitlink"], "model_content_id": frozen["model_content_id"],
                    "opt_sha256": frozen["opt_sha256"],
                    "fast_sha256": frozen["fast_sha256"],
                    "P_sha256": model["P_sha256"], "evidence_sha256": digest(encode(evidence).encode())}
        profile = {"schema": 1, "profile": "calibrated-rocket-v2", "upstream": model["upstream"],
                   "hardware": model["hardware"], "qualified": [identity], "gates": gates,
                   "ws_delta_cycles": results["gemmini"]["ws_delta_cycles"],
                   "held_max_abs_pct": results["held"]["max_abs_pct"], "limitations": model["limitations"]}
        require(not re.search(r'"/', encode(profile)), "absolute profile path")
        summary = {"profile": profile, "evidence": evidence, "judgments": results}
        text = encode(summary) + "\n"
        checks = {"sealed/summary.json": digest(text.encode()), **evidence}
        self.outputs.update({"sealed/summary.json": text, "@/rocket-v2.json": encode(profile) + "\n",
                             "sealed/checksums.sha256": "".join(
                                 f"{h}  {self.root / ref}\n" for ref, h in sorted(checks.items()))})
        return {"gates": gates, "qualified": identity}

    def qualify(self, binary: Path, measure: Path) -> Row:
        summary = self.obj("sealed/summary.json")
        profile = self.obj("@/rocket-v2.json")
        require(profile == summary["profile"], "sealed profile")
        identity = obj(array(profile["qualified"])[0])
        require(digest(encode(summary["evidence"]).encode()) == identity["evidence_sha256"], "seal digest")
        with binary.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        self.inputs["binary"] = sha
        # Replay the sealed side and require complete candidate coverage, even
        # when the binary is unchanged. A submitted tree cannot supply nodes.
        _ = self.prior("held")
        evidence = {p: h for p, h in self.inputs.items() if p.startswith("measure/candidate/")}
        require(evidence == summary["evidence"], "sealed candidate coverage")
        submitted = Judge(self.root, self.source, origin=self.origin)
        submitted.candidate_dir = measure
        submitted.issuer = self
        submitted.manifests_cpu()
        require(submitted.obj("measure/candidate/dev/snapshot/inputs.json")["gem5.opt"] ==
                identity["opt_sha256"], "observer binary digest")
        for base in PARENTS:
            if not base.startswith("measure/candidate/"):
                continue
            names = {ref.removeprefix(base + "/").split("/")[0] for ref in evidence
                     if ref.startswith(base + "/") and ref.endswith("/run.json")}
            require(names, f"missing sealed batch {base}")
            first = submitted.obj(f"{base}/{min(names)}/run.json")
            require(first["fast_sha256"] == sha, "stale build")
            # A superseded submission can also have moved. Diagnose its
            # issuer before resolving paths inside the submitted directory.
            number = PARENTS[base]
            require(first[f"step{number}_sha256"] == self.inputs[f"nodes/{number}.json"],
                    f"stale step-{number} node: {base}")
            measured = submitted.collect(base, names)
            if base == CANDIDATE and any(t in names for t, _, _ in COLD):
                from .cpu import dram_first
                replacements = dram_first.compare(submitted, base, measured[min(COLD)], "probes")
                require(all(r["passed"] is True for r in replacements), "first-touch regression")
            require(submitted.builds["candidate"] == (identity["model_content_id"], sha), "stale build")
        for ref, expected in obj(summary["evidence"]).items():
            relative = Path(ref).relative_to("measure/candidate")
            _ = self.evidence_file(ref, expected)
            # A new launch has its own host timestamps, output directory,
            # dump name and chain. Those were checked above, not normalized
            # before validation. Compare the reproducible observations here.
            if relative.name in ("run.json", "record.json"):
                observed, original = submitted.obj(ref), self.obj(ref)
                require(observed["fast_sha256"] == sha, "stale build")
                for row in (observed, original):
                    # Each origin was verified against the measured content
                    # above. A documentation-only successor can re-run it.
                    require(row["model_content_id"] == identity["model_content_id"], "changed model")
                    del row["commit"]
                    del row["fast_sha256"], row["started_ns"]
                    args = strings(row["argv"])
                    row["argv"] = [args[1], *args[4:]]
                require(observed == original, f"changed evidence {relative}")
            elif relative.name in ("config.json", "stdout.txt", "regions.json", "commands.json"):
                _ = submitted.read(ref, string(expected))
            elif relative.name == "simout.txt":
                require(submitted.read(ref).splitlines()[-1] == self.read(ref).splitlines()[-1],
                        f"changed exit tick {relative}")
        if sha != identity["fast_sha256"]:
            # A release rebuild must attest its own source, not reuse the
            # identity of the sealed executable merely because cycles match.
            model = decode((measure / "model.json").read_bytes())
            require(all(model[k] == identity[k] for k in ("gitlink", "P_sha256")), "release source")
            require(model["fast_sha256"] == sha, "stale build")
            return {"qualified": True, "added": 0, "release_candidate": dict(identity, fast_sha256=sha)}
        return {"qualified": True, "added": 0}


def pass_keys(result: Mapping[str, object]) -> set[Key]:
    return {(string(t), string(m), integer(i)) for t, m, i in map(array, array(result["passes"]))}


def check_identity(expected: Row, observed: Row) -> None:
    for field in ("group", "split", *IDENTITY):
        require(expected[field] == observed[field], f"identity mismatch {field}: {key(observed)}")


def check_plain(j: Judge, name: str) -> None:
    """Compare full plain configurations, including default-off additions."""
    baseline, current = (f"measure/{build}/control/plain/{name}" for build in ("old", "candidate"))
    require(j.runs[baseline]["elf_sha256"] == j.runs[current]["elf_sha256"], f"plain ELF {name}")
    a, b = (leaves(j.obj(f"{base}/config.json")) for base in (baseline, current))
    defaults = {
        "/system/cpu/0/branchPred/ras/rocketStack": "false",
        "/system/cpu/0/branchPred/rocketPackets": "false",
        "/system/cpu/0/executeRocketMemory": "false",
        "/system/gemmini/fence_release_cycles": "0",
        "/system/mem_ctrl/dram/tCKE": "1250",
        "/system/mem_ctrl/dramsim2_axi": "false",
        "/system/mem_ctrl/write_queue_forwarding": "true",
    }
    for key, value in defaults.items():
        if key in b and key not in a:
            a[key] = value
    for base, config in ((baseline, a), (current, b)):
        process = "/system/cpu/0/workload/0/"
        require(config.pop(process + "cmd/0") == encode(strings(j.runs[base]["argv"])[-1])
                and re.fullmatch(r'"/tmp/tmp\.\w+"', config.pop(process + "cwd")), "plain config paths")
    require(a == b, f"plain config {name}: {next((k for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)), '')}")


def fu_rows(pointer: str, config: Row) -> tuple[str, ...]:
    """Resolve a leaf in the actual FU tree, never a fixed slot number."""
    cpu = single_cpu(obj(config["system"]))
    units = array(obj(cpu["executeFuncUnits"])["funcUnits"])
    slot, *parts = pointer.removeprefix(FU_PREFIX).split("/")
    unit = obj(units[int(slot)])
    if "cantForwardFromFUIndices" in parts or "srcRegsRelativeLats" in parts:
        return ("C3",)

    def classes(entry: Row) -> set[str]:
        return {string(obj(item)["opClass"]) for item in array(obj(entry["opClasses"])["opClasses"])}

    ops = classes(unit)
    if parts[:1] == ["timings"] and len(parts) > 1:
        timing = obj(array(unit["timings"])[int(parts[1])])
        ops = classes(timing) or ops
        if ops == {"IntMult", "IntDiv"}:
            mask, match = integer(timing["mask"]), integer(timing["match"])
            # RV64 M-extension OP/OP-32: funct3[2] separates products
            # from quotients/remainders, including the W forms.
            require(mask & 0xfe00407f == 0xfe00407f and
                    match & 0xfe00007f in (0x02000033, 0x0200003b), "unknown MulDiv timing")
            return ("C6",) if match & 0x4000 else ("C5",)
        if ops == {"IntAlu"} and integer(timing["match"]) in (0x67, 0x9002, 0x707b):
            return ("C3",)
    elif parts[:2] == ["opClasses", "opClasses"] and len(parts) > 2:
        entry = array(obj(unit["opClasses"])["opClasses"])[int(parts[2])]
        ops = {string(obj(entry)["opClass"])}
    if ops == {"IntMult", "IntDiv"}:
        return ("C5", "C6")
    if ops == {"IntMult"}:
        return ("C5",)
    if ops == {"IntDiv"}:
        return ("C6",)
    if ops & {"IntAlu", "InstPrefetch", "System"}:
        return ("C2",)
    if ops & {"MemRead", "MemWrite", "FloatMemRead", "FloatMemWrite"} or any(
            op.startswith("Simd") and ("Load" in op or "Store" in op) for op in ops):
        return ("C4",)
    if ops and all(op.startswith(("Float", "Simd", "Bf16", "Matrix")) for op in ops):
        return ("C7",)
    return ()


FU_PREFIX = "/system/cpu/0/executeFuncUnits/funcUnits/"


def config_rows(pointer: str, config: Row) -> tuple[str, ...]:
    """Most specific subtree first. New configuration families need an explicit owner."""
    if pointer.startswith(FU_PREFIX):
        return fu_rows(pointer, config)
    for prefix, rows in CONFIG_ROWS:
        if pointer == prefix or pointer.startswith(prefix + "/"):
            return rows
    return ()


CONFIG_ROWS = (
    ("/system/cpu/0/icache", ("C13",)),
    ("/system/cpu/0/dcache/wait_for_last_grant", ("C16",)),
    ("/system/cpu/0/dcache/release_beat_bytes", ("C16",)),
    ("/system/cpu/0/dcache", ("C12",)),
    ("/system/cpu/0/branchPred/btb", ("C9",)),
    ("/system/cpu/0/branchPred/conditionalBranchPred", ("C10",)),
    ("/system/cpu/0/branchPred/ras", ("C11",)),
    ("/system/cpu/0/branchPred/indirectBranchPred", ("C9",)),
    ("/system/cpu/0/branchPred", ("C8",)),
    ("/system/cpu/0/mmu", ("C18",)),
    ("/system/cpu/0/executeRocketMemory", ("C12",)),
    *((f"/system/cpu/0/{field}", ("C1",)) for field in (
        "decodeInputWidth", "executeInputWidth", "executeIssueLimit", "executeCommitLimit",
        "executeMemoryIssueLimit", "executeMemoryCommitLimit", "fetch1LineWidth", "fetch1LineSnapWidth")),
    *((f"/system/cpu/0/{field}", ("C8",)) for field in (
        "fetch2InputBufferSize", "fetch1RedirectUnderMiss", "fetch1ToFetch2BackwardDelay", "executeBranchDelay")),
    ("/system/cpu/0/executeSetTraceTimeOnIssue", ("C2",)),
    ("/system/cpu/0/executeSetTraceTimeOnCommit", ("C2",)),
    ("/system/l2cache", ("C14",)),
    ("/system/l2bus", ("C15",)),
    ("/system/membus", ("C15",)),
    ("/system/mem_ctrl/dram", ("C16",)),
    ("/system/mem_ctrl", ("C15",)),
    ("/system/gemmini", ("C17",)),
    ("/system/iocache", ("C15",)),
    ("/system/clk_domain", ("C1",)),
    ("/system/mem_ranges", ("C18",)),
    ("/system/workload", ("C18",)),
    ("/full_system", ("C18",)),
)


def loader_devices(config: Row) -> dict[str, str]:
    # One-hart HTIF devices from the verified 1 GHz configuration.
    expected = {
        "rom": "2ea920c1a313c2e58be1e39a66683ec9174b100ed726c5c80f803522741d8ab8",
        "scr": "5a6adffb03670eca945350ee89cb766a4150749773f9a9fc383b2b9e5f71ccbc",
        "rombus": "6b1d690b5e20695b455df63e3353152a8bc5252234b7e4329dfa9895d0bcf0a1",
        "clint": "2329daac013965175e4e53bd873c498c0fa3e28ea1623c6aeadf9cf5fc32fdfd",
    }
    result: dict[str, str] = {}
    system = obj(config["system"])
    for name, checksum in expected.items():
        require(name in system and digest(encode(system[name]).encode()) == checksum,
                f"missing or changed loader device {name}")
        result.update(leaves(system[name], "/system/" + name))
    return result


def loader_difference(pointer: str, before: str, after: str) -> bool:
    """Permit host devices and their exact apertures, never cache policies or timing."""
    path = pointer.removeprefix("/system/")
    if not pointer.startswith("/system/"):
        return False
    ranges = {
        "cpu/0/mmu/pma_checker/uncacheable": ("[]", ""),
        "cpu/0/mmu/pma_checker/uncacheable/0": ("", '"16384:20480"'),
        "cpu/0/mmu/pma_checker/uncacheable/1": ("", '"33554432:33603584"'),
        "l2cache/addr_ranges/0": ('"0:18446744073709551615"', '"0:16384"'),
        "l2cache/addr_ranges/1": ("", '"20480:65536"'),
        "l2cache/addr_ranges/2": ("", '"131072:33554432"'),
        "l2cache/addr_ranges/3": ("", '"33603584:18446744073709551615"'),
        "l2cache/boot_rom": ("false", "true"),
        "l2cache/poll_port/is_source": ("", '"True"'),
        "l2cache/poll_port/peer": ("", '"system.l2bus.cpu_side_ports[6]"'),
        "l2cache/poll_port/role": ("", '"GEM5 REQUESTOR"'),
        "workload/auto_reset_vect": ("true", "false"),
        "workload/reset_vect": ("0", "65600"),
        "memories/1": ("", '"system.rom"'),
        "memories/2": ("", '"system.scr"'),
        "membus/cpu_side_ports/peer/1": ('"system.system_port"', ""),
        "system_port/peer": ('"system.membus.cpu_side_ports[1]"', '"system.l2bus.cpu_side_ports[5]"'),
        "l2bus/cpu_side_ports/peer/5": ("", '"system.system_port"'),
        "l2bus/cpu_side_ports/peer/6": ("", '"system.l2cache.poll_port"'),
        "l2bus/mem_side_ports/peer/1": ("", '"system.rombus.cpu_side_ports[0]"'),
        "l2bus/mem_side_ports/peer/2": ("", '"system.scr.port"'),
        "l2bus/mem_side_ports/peer/3": ("", '"system.clint.pio"'),
    }
    if path == "l2cache/tohost":
        return (before, after) == ("0", "2147487744")
    return ranges.get(path) == (before, after)


def leaves(value: object, pointer: str = "") -> dict[str, str]:
    pairs: Iterable[tuple[str | int, object]]
    if is_row(value) and value:
        pairs = value.items()
    elif is_array(value) and value:
        pairs = enumerate(value)
    else:
        return {pointer: encode(value)}
    result: dict[str, str] = {}
    for k, v in pairs:
        token = str(k).replace("~", "~0").replace("/", "~1")
        result.update(leaves(v, pointer + "/" + token))
    return result


@dataclass
class Options(argparse.Namespace):
    root: Path = Path()
    command: str = ""
    params: list[str] = option_field(default_factory=list)
    argv: list[str] = option_field(default_factory=list)
    control: str | None = None
    stage: str | None = None
    binary: Path | None = None
    measure: Path | None = None


def evaluate(j: Judge, args: Options, version: str) -> Row:
    if version == "legacy":
        return j.history()
    j.manifests_cpu()
    match version:
        case "reference":
            return j.reference()
        case "baseline" | "probes" | "train" | "gemmini-dev":
            return j.development(version)
        case "freeze":
            return j.freeze()
        case "parity-train" | "parity-held":
            return j.parity(args.params[0])
        case "gemmini":
            return j.gemmini()
        case "held":
            return j.held_result()
        case "seal":
            return j.seal()
        case "qualify":
            if args.binary is None or args.measure is None:
                raise ValueError("qualify requires --binary and --measure")
            return j.qualify(args.binary, args.measure)
        case _ if version.startswith("version-"):
            return j.version(args.params[0])
        case _:
            require(args.command == "step", "unknown stage")
            return j.step(int(args.params[0]), args.params[1])


def build_result(j: Judge, version: str, summary: Row) -> Row:
    status = 0 if summary.get("ok", True) else 1
    if j.last_start:
        summary["last_start_ns"] = j.last_start
    if j.rows:
        fields = list(dict.fromkeys(f for r in j.rows for f in r))
        j.artifacts["rows.tsv"] = tsv([{k: encode(v) if is_row(v) or is_array(v) else v
                                       for k, v in row.items()} for row in j.rows], fields)
    return dict(summary, stage=version, exit=status, inputs=j.inputs, rows=j.rows,
                  artifacts={k: digest(v.encode()) for k, v in j.artifacts.items()})


def execute(j: Judge, args: Options, version: str) -> Row:
    if version != "legacy":
        j.check_closed(version)
    step = STAGES.get(version)
    covered = j.verify_seals(step) if evidence_root(j.root) == j.origin and step in CHAIN else None
    summary = evaluate(j, args, version)
    if covered is not None:
        j.audit(STAGES[version], covered)
    result = build_result(j, version, summary)
    folder = j.root / "judged" / version
    for file, text in j.artifacts.items():
        preserve(folder / file, text)
    for ref, text in j.outputs.items():
        preserve(j.path(ref), text)
    preserve(folder / "result.json", encode(result) + "\n")
    seal = folder / "seal.json"
    if covered is not None and not seal.exists():
        preserve(seal, encode(j.seal_step(STAGES[version])) + "\n")
    return result


def access(root: Path, args: Options, version: str, result: Row) -> None:
    code = result["exit"]
    row: dict[str, object] = {
        "stage": version, "argv": args.argv, "split": "held" if "held" in version else version,
        "mode": "judge", "verdict": result.get("error", "PASS" if not code else "FAIL"),
        "exit": code, "control": args.control, "output_sha256": digest(encode(result).encode()),
        "input_sha256": digest(encode(result.get("inputs", {})).encode())}
    if not args.control:
        row["null_reasons"] = {"control": "production"}
    with (root / "access.jsonl").open("a", encoding="utf-8") as f:
        _ = f.write(encode(row) + "\n")


def invoke(root: Path, source: Path, args: Options, version: str, *,
           qa_rows: dict[str, Row] | None = None) -> Row:
    j = None
    result: Row
    try:
        parent = args.root if args.control in STEP_CONTROLS[2:] else None
        j = Judge(root, source, control_parent=parent, origin=evidence_root(args.root))
        if qa_rows:
            require(args.control and root != args.root, "QA requires a control replica")
            j.qa_rows = qa_rows
        result = execute(j, args, version)
    except (ValueError, OSError, KeyError, IndexError, TypeError, AttributeError, OverflowError, csv.Error) as e:
        result = {"exit": 2, "stage": version, "error": str(e), "inputs": j.inputs if j else {}}
    access(root, args, version, result)
    return result


CASES = {
    "bad-reference": (7, "reference", ["clock", "silent", "zero", "overwrite"]),
    "wrong-model": (8, "baseline", ["plain", "fast", "clock"]),
    "cancelled-errors": (16, "train", ["pair"]),
    "lost-pass": (16, "gemmini-dev", ["lost"]),
    "unmapped": (16, "freeze", ["leaf"]),
    "one-cycle": (17, "parity-train", ["delta"]),
    "wrong-image": (17, "parity-train", ["byte", "fast", "page"]),
    "swapped-pass": (18, "gemmini", ["swap", "drop"]),
    "ws-os": (18, "gemmini", ["os"]),
    "no-parity": (19, "held", ["missing"]),
    "large-error": (19, "held", ["large"]),
    "changed-split": (19, "seal", ["split"]),
    "stale-build": (19, "qualify", ["binary"]),
}
STEP_CONTROLS = ("lsq-one", "l2-32", "word-for-byte", "separate-div", "single-fmt",
                 "local-only", "stale-packet")


def change(path: Path, **changes: object) -> None:
    data = decode(path.read_bytes())
    data.update(changes)
    _ = path.write_text(encode(data) + "\n")


def retime(j: Judge, ref: str, cycles: int) -> None:
    """Change one observation, keeping its counter, run and printed copies consistent."""
    row = j.obj(ref)
    folder = j.path(string(row["run_ref"])).parent
    output = folder / "stdout.txt"
    text = output.read_text()
    t, m, i = key(row)
    if t in j.kernels:
        text = text.replace(f"CALIB {t} {row['cycles']}", f"CALIB {t} {cycles}")
        row["counter_stop"] = integer(row["counter_start"]) + cycles
    else:
        # Re-parse each prefix so identical CPU/Gemmini values cannot swap.
        lines = text.splitlines(keepends=True)
        for n, line in enumerate(lines):
            if len(parse_output("".join(lines[:n + 1])).get(m, [])) > i:
                lines[n] = re.sub(rf"(?<!\w){row['cycles']}(?!\w)", str(cycles), line, count=1)
                break
        text = "".join(lines)
    _ = output.write_bytes(text.encode())
    change(folder / "run.json", stdout_sha256=digest(output.read_bytes()))
    row["cycles"] = cycles
    _ = j.path(ref).write_text(encode(row) + "\n")


def inject(j: Judge, case: str, result: Row) -> Row | None:
    # Inject semantic controls only into the verified observations. Never
    # rewrite raw simulator output or issue a replacement launch chain.
    def timing(ref: str, cycles: int) -> None:
        j.qa_rows[ref] = {"cycles": cycles}

    candidate = "measure/candidate/"
    train = sorted(j.train)
    se = j.root / candidate / "align-train/se" / train[0]
    first = j.root / "measure/rtl/all/rtl"
    old = j.root / "measure/old/dev/bm"
    rows = [obj(row) for row in array(result["rows"])]
    match case:
        case "clock":
            change((first if result["stage"] == "reference" else old) / "mvin_mvout/run.json",
                   clock_hz=500000000)
        case "silent":
            change(first / "mvin_mvout/run.json", exit=1)
        case "zero":
            change(first / train[0] / "record.json", cycles=0)
        case "overwrite":
            _ = (j.source / "rtl-reference-1ghz.tsv").write_text("conflicting reference\n")
        case "plain":
            path = old / "mvin_mvout/run.json"
            change(path, argv=[v for v in strings(decode(path.read_bytes())["argv"]) if v != "--rocket"])
        case "fast":
            path = (old / "mvin_mvout" if result["stage"] == "baseline" else se) / "run.json"
            change(path, fast_sha256=digest(path.read_bytes()))
        case "pair":
            for r, num, den in zip(rows[:2], (4, 5), (5, 4), strict=True):
                timing(string(r["record_ref"]), max(1, integer(r["rtl"]) * num // den))
        case "lost" | "swap" | "drop":
            before = pass_keys(j.obj("judged/baseline/result.json"))
            gated = [r for r in rows if r["gate"]]
            old_pass = next(r for r in gated if key(r) in before and r["test"] not in WS)
            if case != "lost":
                # At 28/28 a cardinality-preserving swap is impossible.
                # Create a passing 27-row QA reference by dropping a gain,
                # never one of B0's protected keys. Keep the measured rows.
                miss = next((r for r in gated if not r["passed"]), None)
                reference = gated
                if miss is None:
                    miss = next(r for r in gated if key(r) not in before)
                    reference = [ratio(key(r), r["rtl"], integer(r["rtl"]) * 2 if r is miss else r["gem5"], True)
                                 for r in gated]
                proof = j.pass_set(reference, j.obj("judged/baseline/result.json"))
                require(proof["ok"] and proof["passed"] == 27, "invalid swap reference")
                proof["missing_key"] = key(miss)
                value = integer(miss["rtl"]) * (1 if case == "swap" else 2)
                timing(string(miss["record_ref"]), value)
                if miss["test"] in WS:
                    mirror = string(miss["record_ref"]).replace("/gem-train/bm/", "/ws/bm/")
                    timing(mirror, value)
                timing(string(old_pass["record_ref"]), integer(old_pass["rtl"]) * 2)
                return proof
            timing(string(old_pass["record_ref"]), integer(old_pass["rtl"]) * 2)
        case "leaf":
            path = j.root / "task-16/structure.tsv"
            lines = path.read_text().splitlines()
            idx = next(i for i, line in enumerate(lines[1:], 1) if line.split("\t")[1])
            cells = lines[idx].split("\t")
            cells[1] = "/unrelated"
            lines[idx] = "\t".join(cells)
            _ = path.write_text("\n".join(lines) + "\n")
        case "delta":
            ref = f"{candidate}align-train/se/{train[0]}/record.json"
            timing(ref, integer(j.obj(ref)["cycles"]) + 1)
        case "byte":
            j.qa_rows[str((se / "record.json").relative_to(j.root))] = {"roi_sha256": digest(b"changed byte")}
        case "page":
            path = se / "regions.json"
            pages = array(decode(path.read_bytes())["pages"])
            page = array(pages[0])
            page[1] = integer(page[1]) + 4096
            j.qa_rows[str(path.relative_to(j.root))] = {"pages": pages}
        case "os":
            change(j.root / candidate / "ws/se/matmul_ws/commands.json", commands=[["config", ["OS"]]])
        case "large":
            name = min(j.held)
            for mode in ("bm", "se"):
                ref = f"{candidate}held/{mode}/{name}/record.json"
                timing(ref, integer(j.obj(ref)["cycles"]) * 10)
        case "split":
            path = j.source / "kernels/manifest.tsv"
            _ = path.write_text(path.read_text().replace("\theld\t", "\ttrain\t", 1))
        case "missing" | "binary":
            # Missing prerequisite is omitted during copy; stale binary is
            # substituted by the caller, never by the production judge.
            return
        case _:
            raise ValueError("unrecognized injection")


def controls(args: Options, version: str) -> Row:
    root = args.root
    name = string(args.control)
    results: dict[str, Row] = {}
    if name in STEP_CONTROLS:
        number = STEP_CONTROLS.index(name) + 9
        require(version == f"step-{number}", "control stage")
        # q step ran a separate configuration; never forge its signals here.
        folder = root / f"task-{number}/controls" / name
        for replica in sorted(folder.iterdir()):
            require(replica.is_dir() and not replica.is_symlink(), "control directory")
            results[replica.name] = invoke(replica, C, args, version)
    else:
        number, expected, cases = CASES[name]
        require(version == expected, "control stage")
        production = Judge(root, C)
        if name == "unmapped" and not (root / "judged/freeze").exists():
            # Establish a valid, sealed input set without publishing freeze.json.
            production.check_closed(version)
            covered = production.verify_seals(number)
            summary = evaluate(production, args, version)
            production.audit(number, covered)
            result = build_result(production, version, summary)
            require(result["exit"] == 0, "invalid freeze control baseline")
        else:
            result = production.prior(version)
        for case in cases:
            replica = root / f"task-{number}/controls" / name / case
            replica.mkdir(parents=True, exist_ok=False)
            source = replica / "calibration"
            refs = set(obj(result["inputs"])) - {"binary"}
            if version == "seal":
                refs.add("access.jsonl")
            if version == "reference":
                refs.add("@/rtl-reference-1ghz.tsv")
            # Dev judgments read only selected programs, but the set directory
            # still attests to the exact inventory of the original collection.
            inventories: set[Path] = set()
            for ref in sorted(refs):
                if ref.startswith("judged/parity-held/") and case in ("missing", "large"):
                    continue
                dest = source / ref[2:] if ref.startswith("@/") else replica / ref
                dest.parent.mkdir(parents=True, exist_ok=True)
                _ = shutil.copyfile(production.path(ref), dest)
                if ref.startswith("measure/") and ref.endswith("/run.json"):
                    if dest.parent.parent in inventories:
                        continue
                    inventories.add(dest.parent.parent)
                    for program in production.path(ref).parent.parent.iterdir():
                        if program.is_dir():
                            (dest.parent.parent / program.name).mkdir(exist_ok=True)
            j = Judge(replica, source)
            j.manifests_cpu()
            reference = inject(j, case, result)
            local = replace(args)
            if case == "binary":
                local.binary = replica / "stale.fast"
                _ = local.binary.write_bytes(b"stale build")
                local.measure = replica / "measure/candidate"
            if case == "large":
                parity = replace(local, params=["held"])
                require(invoke(replica, source, parity, "parity-held", qa_rows=j.qa_rows)["exit"] == 0, "replica parity")
            results[case] = invoke(replica, source, local, version, qa_rows=j.qa_rows)
            if reference is not None:
                results[case]["qa_reference"] = reference
        for ref, sha in production.inputs.items():
            if ref != "binary":
                # Adopted ancestors may include binary snapshots, not UTF-8.
                _ = production.evidence_file(ref, sha)
    require(results, "missing control cases")
    return {"stage": version, "exit": max(integer(r["exit"]) for r in results.values()),
            "cases": {case: {k: v for k, v in r.items() if k not in ("rows", "inputs")}
                      for case, r in results.items()}}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    _ = parser.add_argument("root", type=Path)
    _ = parser.add_argument("command", choices=("legacy", "reference", "version", "baseline", "step", "probes",
                        "train", "gemmini", "freeze", "parity", "held", "seal", "qualify"))
    _ = parser.add_argument("params", nargs="*")
    _ = parser.add_argument("--control")
    _ = parser.add_argument("--stage", choices=["dev"])
    _ = parser.add_argument("--binary", type=Path)
    _ = parser.add_argument("--measure", type=Path)
    args = parser.parse_args(argv, namespace=Options())
    args.argv = ["compare.py", "--rocket", *argv]
    version = args.command
    if version == "step" and not args.control and args.params[:1] == ["10"]:
        args.params[0] = str(step_number(args.root, 10))
    if ((version == "step" and len(args.params) == 2 and args.params[0] in map(str, STEPS))
            or (version == "parity" and args.params in (["train"], ["held"]))
            or (version == "version" and len(args.params) == 1 and args.params[0] in VERSIONS)):
        version += "-" + args.params[0]
    elif args.params or version in ("parity", "step", "version"):
        parser.error("expected step N GROUP, parity SPLIT or version NAME")
    if args.stage:
        if version != "gemmini":
            parser.error("--stage dev requires gemmini")
        version += "-dev"
    if not args.root.is_dir():
        parser.error("missing evidence root")
    result: Row
    if args.control:
        try:
            result = controls(args, version)
        except (ValueError, OSError, KeyError, IndexError, TypeError, StopIteration) as e:
            result = {"stage": version, "exit": 2, "error": str(e)}
        access(args.root, args, version, result)
    else:
        result = invoke(args.root, C, args, version)
    print(encode({k: v for k, v in result.items() if k not in ("rows", "inputs")}))
    return integer(result["exit"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[2:]))
