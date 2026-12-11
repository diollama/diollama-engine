"""Reader, checks, intervals and shard merge of the simulator event file (docs/diollama-sdk.md section 5).

    dio_events.py FILE      parse and validate FILE, print its diagnostics

`diollama-events.tsv` has the header `tick hart kind name value` (tab separated) and one row per event.
parse() rejects what the format forbids; validate() reports what a well-formed file may still get wrong
(span nesting, step/layer order, events outside the ROI); intervals() pairs spans per hart; merge() joins
the shards of a segmented run, each moved to follow the previous one's end, with an epoch row at each seam.
"""

import gzip
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict, namedtuple
from collections.abc import Mapping, Sequence
from itertools import groupby, pairwise
from pathlib import Path
from typing import Literal, NamedTuple

HEADER = "tick\thart\tkind\tname\tvalue"
EVENTS = "diollama-events.tsv"
KINDS = {"version", "roi_begin", "roi_end", "span_begin", "span_end", "step", "layer", "metric", "mark", "counter",
         "sample", "state"}
SAMPLE_DURATION = "dio.sample.duration_ticks"
SAMPLE_INSTS = "dio.sample.insts"
SAMPLE_ACTIVE = "dio.sample.active_ticks"
CoreState = Literal["run", "wait", "idle"]
CORE_STATES: tuple[CoreState, ...] = ("run", "wait", "idle")
STATE_NAMES: dict[str, CoreState] = {"dio.state.run": "run", "dio.state.idle": "idle"}
TEAM_SUFFIX = ".dio.team"
PART_PREFIX = "dio.part."
# Counter protocol control rows (docs/diollama-sdk.md section 5); every other dio.counter.* row is a cumulative value.
COUNTER_PREFIX = "dio.counter."
EPOCH = "dio.counter.epoch"
EPOCH_CPU = "dio.counter.epoch_cpu"
HANDOFF = "dio.counter.handoff"
DETAILED = "dio.counter.detailed"
CLOSE_PREFIX = "dio.counter.close_"
REBASE_PREFIX = "dio.counter.rebase_"
REPLAY_SUFFIX = "_replay"
GROUP = COUNTER_PREFIX + "group"
GROUP_INDEX = COUNTER_PREFIX + "group_index"
GROUP_METADATA = frozenset({GROUP, GROUP_INDEX})
REASON_INCOMPLETE = "incomplete-snapshot"
CoreInterval = tuple[int, int, CoreState]
NAME = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*")
UNSIGNED = re.compile(r"[0-9]+")
SIGNED = re.compile(r"-?[0-9]+")

Row = namedtuple("Row", "tick hart kind name value line scope group_kind members",
                 defaults=("", "", ()))
Span = namedtuple("Span", "name hart begin end step layer")
Window = namedtuple("Window", "step layer begin end")
Activity = namedtuple("Activity", "hart begin end insts active_ticks")
MeasuredLayer = namedtuple("MeasuredLayer", "step layer begin end measured_end end_unknown")
UNKNOWN_LAYER = "unknown"


def counter_control(name):
    """(base name, replay) of a counter protocol control row, None for a cumulative counter value."""
    replay = name.endswith(REPLAY_SUFFIX)
    base = name.removesuffix(REPLAY_SUFFIX)
    if base in (EPOCH, EPOCH_CPU, HANDOFF, DETAILED) or base.startswith((CLOSE_PREFIX, REBASE_PREFIX)):
        return base, replay
    return None


class FormatError(ValueError):
    pass


def event_path(directory: Path) -> Path:
    """Prefer the finalized gzip artifact, falling back to the recorder's plain TSV."""
    plain = directory / EVENTS
    compressed = plain.with_suffix(".tsv.gz")
    return compressed if compressed.is_file() else plain


def parse(path):
    """The rows of an event file; FormatError (with the line number) for anything the format forbids."""
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        lines = stream.read().decode("utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()
    if not lines or lines[0] != HEADER:
        raise FormatError(f"{path}: line 1 is not the header {HEADER!r}")
    rows, last = [], 0
    for n, text in enumerate(lines[1:], 2):
        def bad(why, n=n):
            return FormatError(f"{path}:{n}: {why}")

        fields = text.split("\t")
        if len(fields) < 5:
            raise bad(f"{len(fields)} fields, expected at least 5")
        tick, hart, kind, name, value = fields[:5]
        if not UNSIGNED.fullmatch(tick) or int(tick) >= 1 << 64:
            raise bad(f"tick {tick!r} is not an unsigned 64-bit decimal")
        if not UNSIGNED.fullmatch(hart) or int(hart) >= 1 << 32:
            raise bad(f"hart {hart!r} is not an unsigned 32-bit decimal")
        if kind not in KINDS:
            raise bad(f"unknown kind {kind!r}")
        if not NAME.fullmatch(name) or not 1 <= len(name.encode()) <= 63:
            raise bad(f"bad name {name!r}")
        if not (SIGNED if kind == "metric" else UNSIGNED).fullmatch(value):
            raise bad(f"value {value!r} is not a decimal integer")
        if kind == "sample" and (name not in (SAMPLE_DURATION, SAMPLE_INSTS, SAMPLE_ACTIVE) or int(value) >= 1 << 64):
            raise bad("invalid simulator sample name or value")
        if kind == "state" and (name not in STATE_NAMES or int(value) != 0):
            raise bad("invalid simulator state name or value")
        scope, group_kind, members = "", "", ()
        if kind == "counter" and name in GROUP_METADATA:
            if len(fields) != (8 if name == GROUP else 7):
                raise bad("invalid counter group fields")
            scope, group_kind = fields[5:7]
            if not scope or not NAME.fullmatch(group_kind):
                raise bad("missing counter scope or invalid group kind")
            if name == GROUP and fields[7]:
                pairs = [key.split("@") for key in fields[7].split(",")]
                if any(len(pair) != 2 or not NAME.fullmatch(pair[0]) or not UNSIGNED.fullmatch(pair[1])
                       for pair in pairs):
                    raise bad("invalid counter group member")
                members = tuple((name, int(hart)) for name, hart in pairs)
        elif len(fields) == 6 and kind == "counter" and fields[5]:
            scope = fields[5]
        elif len(fields) != 5:
            raise bad("unexpected event fields")
        if int(tick) < last:
            raise bad(f"tick {tick} goes back from {last}")
        last = int(tick)
        rows.append(Row(last, int(hart), kind, name, int(value), n, scope, group_kind, members))
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write(HEADER + "\n")
        out.writelines(format_row(r) for r in rows)


def format_row(row: Row) -> str:
    text = f"{row.tick}\t{row.hart}\t{row.kind}\t{row.name}\t{row.value}"
    if row.scope:
        text += f"\t{row.scope}"
    if row.name in GROUP_METADATA:
        text += f"\t{row.group_kind}"
        if row.name == GROUP:
            text += "\t" + ",".join(f"{name}@{hart}" for name, hart in row.members)
    return text + "\n"


def member_key(row: Row) -> tuple[str, int]:
    return row.name.removeprefix(COUNTER_PREFIX), row.hart


def group_end(tick: int, scope: str, seq: int, role: str,
              members: tuple[tuple[str, int], ...]) -> tuple[Row, Row]:
    return (Row(tick, 0, "counter", GROUP_INDEX, seq, 0, scope, role),
            Row(tick, 0, "counter", GROUP, seq, 0, scope, role, members))


def group_rows(rows: Sequence[Row], scope: str, role: str, seq: int = 0) -> list[Row]:
    """Close a post-processor group without changing existing member order."""
    return [*(r._replace(scope=scope) for r in rows),
            *group_end(rows[0].tick, scope, seq, role, tuple(map(member_key, rows)))]


def manifested(rows: Sequence[Row]) -> bool:
    return any(r.name in GROUP_METADATA for r in rows)


class SnapshotDamage(NamedTuple):
    begin: tuple[int, int]
    end: tuple[int, int]
    scope: str
    role: str


def snapshot_damage(rows: Sequence[Row]) -> tuple[str, list[SnapshotDamage]]:
    """Return status and damaged intervals in (tick, file position) order, per scope."""
    if not manifested(rows):
        return "unverified", []
    members, metadata, order = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        if r.kind != "counter":
            continue
        key = r.scope, r.tick
        if r.name in GROUP_METADATA:
            metadata[key].append((i, r))
        else:
            members[key].append((i, member_key(r)))
    damage = []
    for scope, tick in metadata.keys() | members.keys():
        entries = metadata[scope, tick]
        trailer = [(i, r) for i, r in entries if r.name == GROUP]
        index = [(i, r) for i, r in entries if r.name == GROUP_INDEX]
        role = (trailer or index)[0][1].group_kind if entries else "settle" if scope.endswith("/settle") else ""
        actual = members[scope, tick]
        # Prefer payload positions: a manifest does not itself participate in a reset.
        positions = actual or entries
        begin, end = (tick, positions[0][0]), (tick, positions[-1][0])
        if entries:
            i, descriptor = (trailer or index)[0]
            order[scope].append((i, descriptor.value, begin, end))
        if (len(trailer) != 1 or len(index) != 1
                or trailer[0][1].value != index[0][1].value
                or trailer[0][1].group_kind != index[0][1].group_kind
                or any(i >= trailer[0][0] for i, _ in actual)
                or Counter(k for _, k in actual) != Counter(trailer[0][1].members)):
            damage.append(SnapshotDamage(begin, end, scope, role))
    for scope, entries in order.items():
        previous, expected = (0, -1), 0
        for _, seq, begin, end in sorted(entries):
            if seq != expected:
                damage.append(SnapshotDamage(previous, end, scope,
                                             "settle" if scope.endswith("/settle") else ""))
            previous, expected = begin, seq + 1
    return ("incomplete" if damage else "verified"), sorted(damage)


def validate(rows):
    """Diagnostics (strings, each with its line) of a parsed file; an empty list means it is consistent."""
    found, stacks, in_roi = [], {}, False
    step = layer = roi_begin = None
    previous_sample = 0
    for r in rows:
        if r.name in GROUP_METADATA:
            continue  # A manifest may follow the ROI-end marker at the same tick.
        def say(why, r=r):
            found.append(f"line {r.line}: {why}")

        if r.kind == "roi_begin":
            in_roi = True
            roi_begin = r.tick
        elif r.kind != "version" and not in_roi:
            say(f"{r.kind} {r.name} outside the ROI")
        if r.kind == "sample" and r.name == SAMPLE_DURATION and roi_begin is not None:
            if r.tick - r.value < max(roi_begin, previous_sample):
                say("sample window starts before the ROI or overlaps the previous sample")
            previous_sample = r.tick
        if r.kind == "span_begin":
            stacks.setdefault(r.hart, []).append(r)
        elif r.kind == "span_end":
            stack = stacks.get(r.hart)
            if not stack:
                say(f"span_end {r.name} on hart {r.hart} with no open span")
            elif stack[-1].name != r.name:
                say(f"span_end {r.name} on hart {r.hart} does not match open {stack[-1].name} (line {stack[-1].line})")
            else:
                stack.pop()
        elif r.kind == "step":
            if step is not None and r.value <= step:
                say(f"step {r.value} does not exceed {step}")
            step, layer = r.value, None
        elif r.kind == "layer":
            if step is None:
                say(f"layer {r.value} before any step")
            if layer is not None and r.value <= layer:
                say(f"layer {r.value} does not exceed {layer}")
            layer = r.value
        elif r.kind == "roi_end":
            for hart, stack in sorted(stacks.items()):
                found.extend(f"line {s.line}: span {s.name} on hart {hart} unclosed at roi_end" for s in stack)
            stacks = {}
            in_roi = False
    try:
        for _ in activity(rows):
            pass
    except FormatError as error:
        found.append(str(error))
    return found


def activity(rows):
    """Decode complete per-hart activity buckets, without consulting guest annotations."""
    for end, group in groupby((r for r in rows if r.kind == "sample"), key=lambda r: r.tick):
        first, *rest = group
        duration = first.value
        values = {}
        for row in rest:
            key = row.hart, row.name
            if row.name == SAMPLE_DURATION or key in values:
                raise FormatError(f"line {row.line}: duplicate sample field")
            values[key] = row.value
        if first.name != SAMPLE_DURATION or first.hart != 0 or not 0 < duration <= end or not values:
            raise FormatError(f"line {first.line}: invalid sample window")
        for hart in dict.fromkeys(h for h, _ in values):
            insts = values.get((hart, SAMPLE_INSTS))
            active = values.get((hart, SAMPLE_ACTIVE))
            if insts is None or active is None or not 0 <= active <= duration:
                raise FormatError(f"line {first.line}: invalid or incomplete sample for hart {hart}")
            yield Activity(hart, end - duration, end, insts, active)


def core_intervals(
    rows: Sequence[Row], bounds: tuple[int, int],
    waits: Mapping[str, Sequence[tuple[int, int]]],
) -> dict[str, list[CoreInterval]]:
    """Overlay each hart's unioned wait ticks on both run and idle."""
    begin, end = bounds
    observations: dict[str, dict[int, CoreState]] = {}
    for row in rows:
        if row.kind == "state" and begin <= row.tick < end:
            observations.setdefault(str(row.hart), {})[row.tick] = STATE_NAMES[row.name]

    cores: dict[str, list[CoreInterval]] = {}
    for hart, events in observations.items():
        lane: list[CoreInterval] = []

        def emit(a: int, b: int, state: CoreState, lane: list[CoreInterval] = lane) -> None:
            if a >= b:
                return
            if lane and lane[-1][1:] == (a, state):
                lane[-1] = (lane[-1][0], b, state)
            else:
                lane.append((a, b, state))

        hart_waits = waits.get(hart, ())
        ticks = [*events, end]
        for a, b in pairwise(ticks):
            state = events[a]
            i = bisect_right(hart_waits, a, key=lambda span: span[1])
            while i < len(hart_waits) and hart_waits[i][0] < b:
                w, stop = hart_waits[i]
                emit(a, w, state)
                emit(max(a, w), min(b, stop), "wait")
                a = min(b, stop)
                i += 1
            emit(a, b, state)
        cores[hart] = lane
    return cores


def roi_bounds(rows: Sequence[Row]) -> tuple[int, int]:
    begin = next((r.tick for r in rows if r.kind == "roi_begin"), rows[0].tick if rows else 0)
    end = next((r.tick for r in reversed(rows) if r.kind == "roi_end"), rows[-1].tick if rows else 0)
    return begin, end


def intervals(rows):
    """(spans, steps, layers): the closed spans (end order) with the step and layer current at their begin,
    and the windows of each step and layer (to the next step or layer, else the ROI end or the last row).
    Team activity spans are not logical spans. A span_end that matches nothing and a span never
    closed give no span (validate() names them)."""
    spans, stacks = [], {}
    steps, layers = [], []
    step = layer = None
    step_at = layer_at = None
    end = rows[-1].tick if rows else 0

    def close_layer(tick):
        if layer is not None:
            layers.append(Window(step, layer, layer_at, tick))

    def close_step(tick):
        if step is not None:
            steps.append(Window(step, None, step_at, tick))

    for r in rows:
        if r.kind == "span_begin":
            stacks.setdefault(r.hart, []).append((r, step, layer))
        elif r.kind == "span_end":
            stack = stacks.get(r.hart)
            if stack and stack[-1][0].name == r.name:
                b, s, l = stack.pop()
                if not r.name.endswith(TEAM_SUFFIX):
                    spans.append(Span(r.name, r.hart, b.tick, r.tick, s, l))
        elif r.kind == "step":
            close_layer(r.tick)
            close_step(r.tick)
            step, step_at, layer = r.value, r.tick, None
        elif r.kind == "layer":
            close_layer(r.tick)
            layer, layer_at = r.value, r.tick
        elif r.kind == "roi_end":
            close_layer(r.tick)
            close_step(r.tick)
            step = layer = None
    close_layer(end)
    close_step(end)
    return spans, steps, layers


def measured_layers(parts, layers):
    """Where each layer's own work ends, from the hart-0 `dio.part.*` spans `parts` and the layer windows of
    intervals(). A part name that occurs in two layers of one step repeats; a layer window that also holds a
    non-repeating part (e.g. an output head) ends with its last repeating part, otherwise at the next marker.
    The last layer of a step that holds parts but no repeating one cannot be told apart from a following
    tail: its end is unknown. Returns (one MeasuredLayer per window, the layer of each part: the measured
    window holding its begin, None outside every layer, UNKNOWN_LAYER inside a layer whose end is unknown)."""
    by_step = {}
    for p in parts:
        by_step.setdefault(p.step, []).append(p)
    repeating = {}
    for step, group in by_step.items():
        seen = {}
        for p in group:
            if p.layer is not None:
                seen.setdefault(p.name, set()).add(p.layer)
        repeating[step] = {name for name, in_layers in seen.items() if len(in_layers) > 1}
    last = {w.step: i for i, w in enumerate(layers)}
    measured = []
    for i, w in enumerate(layers):
        group = by_step.get(w.step, [])
        inside = [p for p in group if w.begin <= p.begin < w.end]
        own = [p.end for p in inside if p.name in repeating[w.step]]
        end = max(own) if own and len(own) < len(inside) else w.end
        measured.append(MeasuredLayer(w.step, w.layer, w.begin, w.end, end,
                                      last[w.step] == i and bool(group) and not own))
    owners = []
    for p in parts:
        owner = None
        for m in measured:
            if m.step == p.step and m.begin <= p.begin < (m.end if m.end_unknown else m.measured_end):
                owner = UNKNOWN_LAYER if m.end_unknown else m.layer
        owners.append(owner)
    return measured, owners


def merge(shards):
    """Rows of one run from shards [(path, a, b)] in logical order: each shard's rows with a <= tick <= b,
    ticks moved by t -> base + (t - a), the first base being a and each next base advancing by b - a.
    The boundary marker belongs to the right shard: the left shard's last row at tick b is dropped when it
    is the same marker as the right shard's first row. Every counter may jump at a seam, so an epoch row
    separates the left shard's rows from the right shard's; a close row's value is a tick and moves with it."""
    rows, base, left = [], None, 0
    indexed, seam_seq = False, 0
    for seam, (path, a, b) in enumerate(shards):
        if b < a:
            raise FormatError(f"{path}: exit tick {b} is before entry tick {a}")
        if base is None:
            base = a
        source = parse(path)
        indexed = indexed or manifested(source)
        # Rebase metadata sequences after intentional cropping, not after loss.
        first = {}
        for r in source:
            if r.tick >= a and r.name in GROUP_METADATA:
                first.setdefault(r.scope, r.value)
        # Keep whole sample windows only. A delta spanning warm-up and measured
        # time cannot be clipped like geometry or assigned wholly to either side.
        measured_samples = {r.tick for r in source if r.kind == "sample" and r.name == SAMPLE_DURATION
                            and a <= r.tick - r.value < r.tick <= b}
        kept = []
        for r in source:
            if a <= r.tick <= b:
                if r.kind == "sample" and r.tick not in measured_samples:
                    continue
                if base + r.tick - a >= 1 << 64:
                    raise FormatError(f"{path}:{r.line}: shifted tick overflows 64 bits")
                r = r._replace(tick=base + r.tick - a)
                if r.scope:
                    r = r._replace(scope=f"shard{seam}/{r.scope}")
                if r.name in GROUP_METADATA:
                    original_scope = r.scope.split("/", 1)[1]
                    r = r._replace(value=r.value - first[original_scope])
                control = counter_control(r.name) if r.kind == "counter" else None
                if control and control[0].startswith(CLOSE_PREFIX):
                    if not 0 <= base + r.value - a < 1 << 64:
                        raise FormatError(f"{path}:{r.line}: close tick {r.value} leaves the merged run")
                    r = r._replace(value=base + r.value - a)
                kept.append(r)
        boundary = next((r for r in kept if r.kind != "state" and r.name not in GROUP_METADATA), None)
        if boundary is not None and boundary.tick == base:
            same = boundary[1:5]
            for i in range(len(rows) - 1, left - 1, -1):
                if rows[i].tick != base:
                    break
                if rows[i].kind != "sample" and rows[i][1:5] == same:
                    del rows[i]
                    break
        if seam:
            epoch = Row(base, 0, "counter", EPOCH, seam, 0)
            if indexed:
                # Each seam is its own stream; several zero-length shards may meet at one tick.
                rows.extend(group_rows([epoch], f"seam{seam_seq}", "epoch"))
                seam_seq += 1
            else:
                rows.append(epoch)
        left = len(rows)
        rows.extend(kept)
        base += b - a
    return rows


def main(argv):
    if len(argv) != 1:
        raise SystemExit(__doc__)
    problems = validate(parse(argv[0]))
    print("\n".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
