"""Minor CPU-side event observer, separate from C12's raw LSQ packet evidence."""

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import groupby
from typing import NamedTuple


class Signal(NamedTuple):
    tick: int
    identity: str
    pc: int
    kind: str


# Execute::handleMemResponse logs the CPU transfer immediately before
# completeAcc. LSQ::recvTimingResp logs *all* packets, including the one
# that wakes a refill; a replayed instruction has a different identity.
CPU_LABELS = {
    "Issuing": "issue",
    "Initiating memRef": "lsq",
    "Rocket miss nack": "nack",
    "Rocket RAW nack": "nack",
    "Rocket grant": "grant",
    "Memory response": "response",
    "Completed": "wb",
    "Discarding": "discard",
    "Marking up": "mark",
}
TRANSPORT_LABELS = {
    "Received response packet": "packet",
    "Rocket release": "release",
}
_LABELS = CPU_LABELS | TRANSPORT_LABELS
_EVENT = re.compile(
    r"^(\d+): (\S+)\.execute(?:\.lsq)?: (" + "|".join(_LABELS) +
    r") inst: (\S+) pc: 0x([0-9a-f]+) "
)
_HANDOFF = re.compile(r"^(\d+): (\S+)\.execute\.lsq: Rocket release accepted$")

# Step 10 rtl.py:65–80 samples these simultaneous wires in source order.
# GrantData and ReleaseAck are mutually exclusive D opcodes. Other signals
# (e.g. MD write ports) retain their own positions and producer order.
_EDGE = {"issue": 0, "lsq": 1, "nack": 2, "grant": 3, "release_ack": 3,
         "response": 4, "wb": 5}


def rtl_edges(events: Iterable[Sequence[object]]) -> list[Sequence[object]]:
    """Present one clock edge at a time. Never move a signal across ticks."""
    result: list[Sequence[object]] = []
    last = -1
    for tick, group in groupby(events, key=lambda item: item[0]):
        if not isinstance(tick, int) or tick < last:
            raise ValueError("invalid or backwards event time")
        last = tick
        edge = list(group)
        slots = [i for i, item in enumerate(edge) if str(item[1]) in _EDGE]
        ordered = sorted((edge[i] for i in slots), key=lambda item: _EDGE[str(item[1])])
        for index, event in zip(slots, ordered, strict=True):
            edge[index] = event
        result.extend(edge)
    return result


def check_instruction(entry: Mapping[str, object], events: Sequence[Sequence[object]], *,
                      refill_packets: bool) -> None:
    """Validate a submitted Rocket instruction, not its absolute time versus the other core."""
    if events != rtl_edges(events):
        raise ValueError("same-cycle event order")
    times: dict[str, list[int]] = defaultdict(list)
    for tick, name, _ in events:
        if type(tick) is not int or not isinstance(name, str):
            raise ValueError("invalid event")
        times[name].append(tick)
    for name, field in (("issue", "issue"), ("response", "memory_response"), ("wb", "wb")):
        value = entry[field]
        if value != (times[name] or None) or (isinstance(value, list) and
                                             any(type(t) is not int for t in value)):
            raise ValueError(f"{field} summary disagrees with events")

    issues, requests = times["issue"], times["lsq"]
    if not issues or len(times["wb"]) != 1 or len(set(issues)) != len(issues):
        raise ValueError("invalid issue/WB summary")
    issue, wb = issues[-1], times["wb"][0]
    # A release or RAW conflict can nack without acquiring a line. Match
    # each actual Grant to its preceding miss, not to nack number N.
    for grant in times["grant"]:
        nack = max((t for t in times["nack"] if t < grant), default=None)
        if nack is None:
            raise ValueError("Grant without preceding nack")
        retry = next((t for t in issues if t > nack), None)
        if retry is None or retry < grant:
            raise ValueError("retry before Grant")

    # RocketCore.scala:495,565-572,964. Killed IDs need not reach EX.
    if len(set(requests)) != len(requests) or any(q - 1 not in issues or q in issues for q in requests):
        raise ValueError("LSQ must follow its issue by one cycle")
    # DCache.scala:159,308,422,925. Only the cold Minor transport view
    # reports an extra packet at Grant. It is never a CPU completion.
    packets = times["grant"] if refill_packets else []
    replies = [t for t in times["response"] if t not in packets]
    if any(t - 2 not in requests or t >= issue for t in times["nack"]):
        raise ValueError("nack must be at LSQ + 2 before retry")
    if requests or replies:
        if requests[-1:] != [issue + 1] or replies != [issue + 3] or wb != issue + 3:
            raise ValueError("CPU response and WB must be at final LSQ + 2")
    if times["load_wb"] and (not replies or times["load_wb"][0] <= replies[0]):
        raise ValueError("FP load write must follow response")

    # RocketCore.scala:482,495,601,677,763. EX and retirement are fixed
    # pipeline stages, even when the result uses a later write port.
    if (times["retire"] or times["wb"]) != [issue + 3] or wb < issue + 3:
        raise ValueError("retirement must be at issue + 3 and no later than WB")
    if times["request"] or times["valid"]:
        request, = times["request"]
        valid, = times["valid"]
        if request != issue + 1 or not request < valid <= wb:
            raise ValueError("invalid MulDiv request/valid/WB order")


def completion(discarded: bool, attempt: Sequence[Sequence[object]]) -> str | None:
    """Classify Minor FU removal, not a new hardware event.

    Execute::commit prints Completed for both retirement and disposal.
    rtl.py emits wb only on wbvalid. A killed ALU operation has an ID
    attempt but no WB; its disposal remains in the raw squash log. Keep
    the LSQ discard required by C12 for an initiated younger access.
    """
    if not discarded:
        return "wb"
    kinds = [event[1] for event in attempt]
    if "nack" in kinds:
        return None
    if "lsq" in kinds:
        return "discard"
    if kinds.count("issue") != 1 or kinds.count("wb") != 1 or any(
            kind not in ("issue", "wb") for kind in kinds):
        raise ValueError("ambiguous squashed ALU attempt")
    return None


def observe(lines: Iterable[str]) -> Iterator[Signal]:
    """Keep producer order, including events on the same clock edge.

    Preserve the transport stream for audit. A one-way classic writeback
    has no D-channel ReleaseAck, so neither enqueue nor handoff is an ack.
    """
    releasing: dict[str, Signal] = {}
    for line in lines:
        match = _EVENT.match(line)
        if match:
            tick, cpu, label, seq, pc = match.groups()
            signal = Signal(int(tick), f"{cpu}:{seq}", int(pc, 16), _LABELS[label])
            if signal.kind == "release":
                if cpu in releasing:
                    raise ValueError("overlapping dirty releases")
                releasing[cpu] = signal
            yield signal
        elif handoff := _HANDOFF.match(line):
            tick, cpu = handoff.groups()
            release = releasing.pop(cpu, None)
            if release is None:
                raise ValueError("unpaired writeback handoff")
            yield Signal(int(tick), release.identity, release.pc, "handoff")


def cpu_labels(labels: dict[str, str]) -> dict[str, str]:
    """Select the CPU source before reducing a trace, never edit reduced events."""
    result = labels.copy()
    if result.pop("Received response packet") != "response":
        raise ValueError("unexpected packet label")
    result["Memory response"] = CPU_LABELS["Memory response"]
    return result
