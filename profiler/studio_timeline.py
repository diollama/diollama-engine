"""Publish a small drawing overview and an exact, independently readable timeline index."""

import gzip
import json
from collections import defaultdict
from itertools import groupby
from math import ceil, floor, fsum
from uuid import uuid4

from dio_events import CORE_STATES, CoreState
from npu_stream import Columns

CoreRow = tuple[float, float, CoreState]

def coalesce(intervals, gap):
    """Join intervals for drawing, not measurement. Exact threshold gaps remain separate."""
    return list(joined_rows(intervals, gap))


def joined_rows(intervals, gap):
    pending = None
    for a, b in intervals:
        if pending and a - pending[1] < gap:
            pending[1] = max(pending[1], b)
        else:
            if pending:
                yield pending
            pending = [a, b]
    if pending:
        yield pending


def _joined_counts(rows, joined, counts):
    """`counts`, one per interval of `rows`, summed over the intervals each of `joined` (coalesce(rows)) is made of."""
    sums, at = [0] * len(joined), 0
    for (a, _), count in zip(rows, counts, strict=True):
        while joined[at][1] < a:
            at += 1
        sums[at] += count
    return sums


def _lane_profile(rows, joined, width):
    """The busy time of `rows` in every overview cell each interval of `joined` (coalesce(rows)) overlaps."""
    cells = [[0.0] * (ceil(b / width) - floor(a / width)) for a, b in joined]
    at = 0
    for a, b in rows:
        while joined[at][1] < a:
            at += 1
        first = floor(joined[at][0] / width)
        for index in range(floor(a / width), ceil(b / width)):
            lo, hi = max(a, index * width), min(b, (index + 1) * width)
            if hi > lo:
                cells[at][index - first] += hi - lo
    return [[round(us, 3) for us in sums] for sums in cells]


def rebin(bins, factor):
    return list(rebinned(bins, factor))


def rebinned(bins, factor):
    for index, group in groupby(bins, lambda row: row[0] // factor):
        yield [index, sum(size for _, size in group)]


def _hart_overview(rows, width):
    """Average adjoining samples on the overview grid, preserving unmeasured gaps."""
    out = []
    for _, group in groupby(rows, lambda row: floor(row[0] / width)):
        (begin, end, busy), *rest = group
        busy *= end - begin
        for a, b, fraction in rest:
            if a != end:
                out.append([begin, end, busy / (end - begin)])
                begin, busy = a, 0
            busy += (b - a) * fraction
            end = b
        out.append([begin, end, busy / (end - begin)])
    return out


def _core_overview(rows: list[CoreRow], width: float) -> list[CoreRow]:
    """Draw the dominant state of each occupied grid cell without changing exact totals."""
    cells: dict[int, tuple[float, float, dict[CoreState, float]]] = {}
    for a, b, state in rows:
        for index in range(floor(a / width), ceil(b / width)):
            lo, hi = max(a, index * width), min(b, (index + 1) * width)
            if hi <= lo:
                continue
            begin, _, totals = cells.get(index, (lo, hi, {}))
            totals[state] = totals.get(state, 0) + hi - lo
            cells[index] = begin, hi, totals
    out: list[CoreRow] = []
    for a, b, totals in cells.values():
        state = max(totals, key=totals.__getitem__)
        if out and out[-1][1:] == (a, state):
            out[-1] = out[-1][0], b, state
        else:
            out.append((a, b, state))
    return out


def _nodes(nodes, gap):
    out = []
    for a, b, kind, name, busy, *label in nodes:
        if out and out[-1][2:4] == [kind, name] and out[-1][5:] == label and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
            out[-1][4] += busy
        else:
            out.append([a, b, kind, name, busy, *label])
    return out


def _spans(spans, gap):
    tracks = defaultdict(list)
    exact = []
    for row in spans:
        name = row["name"]
        # Retain the endpoints the named-span UI uses to match node and quantize tracks.
        if name.startswith(("op.", "quant.")):
            exact.append(row)
        else:
            tracks[name, row["hart"], row["depth"]].append((row["begin_us"], row["end_us"]))
    return sorted([
        *exact,
        *({"name": name, "hart": hart, "depth": depth, "begin_us": a, "end_us": b}
          for (name, hart, depth), track in tracks.items() for a, b in coalesce(track, gap)),
    ], key=lambda row: row["begin_us"])


def _open_spans(spans):
    """One hart's time under its spans as (begin, end, names) stretches, the outermost name first."""
    edges = []
    for row in spans:
        a, b = row["begin_us"], row["end_us"]
        if a < b:
            edges += [(a, 1, row["depth"], row["name"]), (b, 0, -row["depth"], row["name"])]
    # Spans nest on a hart: at one time ends sort before begins, deeper ends and shallower begins first.
    edges.sort()
    out, names, at = [], [], 0.0
    for time, begins, _, name in edges:
        if names and time > at:
            out.append((at, time, tuple(names)))
        at = time
        if begins:
            names.append(name)
        else:
            names.pop()
    return out


def _core_profile(cores, spans, width):
    """Split each span-emitting core's exact time per overview cell by its state and open spans.

    A stack is [state, *open span names from the outermost in]; a cell is [index, {stack index: us}].
    The overview's core rows keep one state per cell, so this is what its shares can be read from.
    """
    by_hart = defaultdict(list)
    for row in spans:
        by_hart[str(row["hart"])].append(row)
    stacks, profile = {}, {}
    for hart, rows in cores.items():
        if hart not in by_hart:
            continue
        stretches = _open_spans(by_hart[hart])
        cells = defaultdict(lambda: defaultdict(float))
        first = 0
        for a, b, state in rows:
            while first < len(stretches) and stretches[first][1] <= a:
                first += 1
            at, i = a, first
            while at < b:
                if i < len(stretches) and stretches[i][0] <= at:
                    stop, names = min(b, stretches[i][1]), stretches[i][2]
                    i += 1
                else:
                    stop, names = (min(b, stretches[i][0]) if i < len(stretches) else b), ()
                stack = stacks.setdefault((state, *names), len(stacks))
                for index in range(floor(at / width), ceil(stop / width)):
                    lo, hi = max(at, index * width), min(stop, (index + 1) * width)
                    if hi > lo:
                        cells[index][stack] += hi - lo
                at = stop
        profile[hart] = [
            [index, {stack: us for stack, total in sums.items() if (us := round(total, 3))}]
            for index, sums in sorted(cells.items())
        ]
    return {"stacks": [list(stack) for stack in stacks], "cell_us": width, "cores": profile}


def write_timeline(run, timeline):
    """Store each interval intact in every chunk it overlaps, in source order."""
    width = 10_000  # us
    gap = max(0.001, timeline["end"] / 4000)
    dma_width = timeline["dma_bin_us"]
    factor = max(1, ceil(gap / dma_width))
    chunks = defaultdict(dict)

    def add(group, rows, bounds, name=None, values=None):
        if isinstance(rows, Columns):
            # Sorted, disjoint lanes: each chunk intersects a contiguous slice.
            # Keep only offsets until encoding that chunk, including both seam copies.
            source = rows if values is None else values
            for i, row in enumerate(rows):
                a, b = bounds(row)
                first = floor(a / width)
                for index in range(first, max(first + 1, ceil(b / width))):
                    target = chunks[index].setdefault(group, {})
                    target.setdefault(name, [source, i, i])[2] = i + 1
            return
        for row, value in zip(rows, rows if values is None else values, strict=True):
            a, b = bounds(row)
            first = floor(a / width)
            last = max(first, ceil(b / width) - 1)
            for index in range(first, last + 1):
                target = chunks[index]
                if name is not None:
                    target = target.setdefault(group, {})
                target.setdefault(name if name is not None else group, []).append(value)

    def pair(row):
        return row[0], row[1]

    def dma_bin(row):
        return row[0] * dma_width, (row[0] + 1) * dma_width

    lanes = {key: rows for key, rows in timeline["lanes"].items() if key not in ("harts", "cores")}
    harts = timeline["lanes"].get("harts", {})
    cores = timeline["lanes"].get("cores", {})
    counts = timeline.get("lane_commands", {})
    for name, rows in lanes.items():
        add("lanes", rows, pair, name)
    # A unit's commands per interval go where its intervals go, in their order.
    for name, sums in counts.items():
        add("lane_commands", lanes[name], pair, name, sums)
    for name, rows in harts.items():
        add("harts", rows, pair, name)
    for name, rows in cores.items():
        add("cores", rows, pair, name)
    add("dma", timeline["dma"], dma_bin)
    add("dma_write", timeline.get("dma_write", []), dma_bin)
    add("nodes", timeline["nodes"], pair)
    add("spans", timeline.get("spans", []), lambda row: (row["begin_us"], row["end_us"]))

    # Publish the index last; an interrupted rebuild cannot replace referenced chunks.
    directory = run / f"timeline-detail-{uuid4().hex}"
    directory.mkdir()
    for index, content in chunks.items():
        for group in ("lanes", "lane_commands"):
            for name, rows in content.get(group, {}).items():
                if isinstance(lanes[name], Columns):
                    source, start, stop = rows
                    content[group][name] = list(source[start:stop])
        (directory / f"{index}.json.gz").write_bytes(
            gzip.compress(json.dumps(content, separators=(",", ":")).encode(), compresslevel=1),
        )
        content.clear()
    joined = {key: coalesce(rows, gap) for key, rows in lanes.items()}
    # Stages and parts, like steps and layers, are whole in the index and need no per-window chunk copies.
    overview = {
        **timeline,
        "lanes": dict(joined),
        "lane_busy_us": {key: fsum(b - a for a, b in rows) for key, rows in lanes.items()},
        "dma": rebin(timeline["dma"], factor),
        "dma_bin_us": dma_width * factor,
        "nodes": _nodes(timeline["nodes"], gap),
        "lod": {"version": 1, "overview_gap_us": gap, "detail_dma_bin_us": dma_width,
                "chunk_us": width, "directory": directory.name, "chunks": sorted(chunks)},
    }
    if "dma_write" in timeline:
        overview["dma_write"] = rebin(timeline["dma_write"], factor)
    if counts:
        overview["lane_commands"] = {
            name: _joined_counts(lanes[name], joined[name], rows) for name, rows in counts.items()
        }
    # An interval the overview joined is not busy for all of its length: its cells say how busy it was.
    profile = {
        key: _lane_profile(rows, joined[key], gap) for key, rows in lanes.items() if len(joined[key]) < len(rows)
    }
    if profile:
        overview["lane_profile"] = {"cell_us": gap, "lanes": profile}
    if harts:
        overview["lanes"]["harts"] = {key: _hart_overview(rows, gap) for key, rows in harts.items()}
        overview["lane_busy_us"]["harts"] = {key: fsum((b - a) * f for a, b, f in rows) for key, rows in harts.items()}
    if cores:
        overview["lanes"]["cores"] = {key: _core_overview(rows, gap) for key, rows in cores.items()}
        overview["lane_busy_us"]["cores"] = {
            key: {state: fsum(b - a for a, b, s in rows if s == state) for state in CORE_STATES}
            for key, rows in cores.items()
        }
        profile = _core_profile(cores, timeline.get("spans", []), gap)
        if profile["cores"]:
            overview["core_profile"] = profile
    if "spans" in timeline:
        overview["spans"] = _spans(timeline["spans"], gap)
    path = run / "timeline.json.tmp"
    path.write_text(json.dumps(overview, separators=(",", ":")) + "\n")
    path.replace(run / "timeline.json")
