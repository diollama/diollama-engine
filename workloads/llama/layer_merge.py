"""Rebuild the SDK stream with target payloads and representative event offsets."""

import csv
import json
import re
import shutil
from collections import defaultdict
from functools import lru_cache
from itertools import groupby, islice

import dio_events
import npu_summary
from segments import counters_off, stat, stats_blocks


class Unreconciled(RuntimeError):
    """The observed window has no matching measured boundary or SDK event sequence."""


# Counters a reconstruction takes from the donor's own snapshots (docs/diollama-sdk.md section 5). The target's
# `insts` and `gemmini_commands` are written from the layer pass instead; `cycles` is not reconstructed.
DONOR_COUNTERS = re.compile(r"dio\.counter\.(gemmini_macs|gemmini_(spad|acc)_(read|write)_rows|dram_rank[0-9]+_energy_pj)")
WIRED_MARKERS = frozenset({"roi_begin", "roi_end", "step", "layer", "span_begin", "span_end"})
MISMATCH = "donor-boundary-mismatch"


def _marker_kind(cut, roi):
    return roi if cut is None else "layer" if "." in cut else "step"


def _marker(row, cut, roi):
    if row.hart:
        return False
    if cut is None:
        return row.kind == roi
    kind = "layer" if "." in cut else "step"
    return row.kind == kind and row.value == int(cut.partition("@")[0].split(".")[-1])


def _slice(work, w, source=None):
    if source is None:
        source = dio_events.parse(work / dio_events.EVENTS)
    rows = [r for r in source if r.name not in dio_events.GROUP_METADATA]
    start = next((i for i, r in enumerate(rows) if _marker(r, w["cut"], "roi_begin")), None)
    if start is None:
        raise Unreconciled(f"{work}: no detailed start at {w['cut']}")
    # A qualified exit counts from restore, including a same-valued opening layer.
    skip = int(w["end"].split("@")[1]) - 1 if w["end"] and "@" in w["end"] else 0
    matches = (i for i in range(0 if skip else start + 1, len(rows)) if _marker(rows[i], w["end"], "roi_end"))
    end = next(islice(matches, skip, None), None)
    if end is None or rows[end].tick <= rows[start].tick:
        raise Unreconciled(f"{work}: no detailed end at {w['end']}")
    if w["end"] is None and any(r.kind == "roi_begin" for r in rows[end + 1:]):
        raise Unreconciled(f"{work}: a second ROI follows the final layer")
    lo, hi = rows[start].tick, rows[end].tick
    # Initial hart states may precede the cut marker at the switch tick.
    kept = [r for r in rows[:start] if r.kind == "state" and r.tick == lo]
    samples = {r.tick for r in rows[start:end] if r.name == dio_events.SAMPLE_DURATION and r.tick - r.value >= lo}
    kept.extend(r for r in rows[start:end + int(w["end"] is None)] if r.kind != "counter" and
                (r.kind != "sample" or r.tick in samples))
    # The counter slice runs from the opening marker's snapshot through the rows written after the closing
    # marker (its in-event snapshot and the closing rows a dio_exit appends), skipping other activity rows.
    counters = [r for r in rows[start + 1:end] if r.kind == "counter"]
    if rows[end].kind != "roi_end":
        for r in rows[end + 1:]:
            if r.tick != hi or (r.hart == 0 and r.kind in WIRED_MARKERS) or (
                    r.kind == "counter" and r.name == dio_events.EPOCH):
                break
            if r.kind == "counter":
                counters.append(r)
    return lo, hi, kept, counters


def measured_bounds(work, w):
    lo, hi, _, _ = _slice(work, w)
    return lo, hi


def _replay(counters, running):
    """Donor-derived counter rows of a counter slice as [(row, name, value, extra rows)]: control rows under
    their replay names, values offset per epoch segment to continue from `running` (the reconstruction's last
    value per (name, hart), updated in place). A value an offset would make negative (a damaged donor decreasing
    without an epoch) gets the donor's own values from there: the decreasing pair's first endpoint is followed
    by a rebase row and that endpoint again at its donor value, after the rest of its snapshot."""
    if not any(DONOR_COUNTERS.fullmatch(r.name) for r in counters):
        return []
    out, offset, last = [], {}, {}
    for r in counters:
        control = dio_events.counter_control(r.name)
        if control:
            base, replay = control
            if replay or base.startswith(dio_events.REBASE_PREFIX):
                continue
            if base == dio_events.EPOCH:
                offset.clear()
            out.append([r, base + dio_events.REPLAY_SUFFIX, r.value, []])
            continue
        if not DONOR_COUNTERS.fullmatch(r.name):
            continue
        key = r.name, r.hart
        if key not in offset:
            offset[key] = running[key] - r.value if key in running else 0
        value = r.value + offset[key]
        if value < 0:
            i, prev = last[key]
            while i + 1 < len(out) and out[i + 1][0].tick == prev.tick and (
                    not dio_events.counter_control(out[i + 1][0].name) or
                    out[i + 1][1] == dio_events.DETAILED + dio_events.REPLAY_SUFFIX):
                i += 1
            rebase = dio_events.REBASE_PREFIX + prev.name.removeprefix(dio_events.COUNTER_PREFIX)
            out[i][3] += [(prev.tick, prev.hart, rebase, prev.value), (prev.tick, prev.hart, prev.name, prev.value)]
            offset[key] = 0
            value = r.value
        last[key] = len(out), r
        running[key] = value
        out.append([r, r.name, value, []])
    return out


def reconstruct(out, windows, ticks):
    seg = out / "seg"
    by_key = {w["key"]: w for w in windows}
    sources, missing = [], []
    intervals = []
    cursor = None
    cumulative = [0] * len(windows[0]["instructions"])
    commands = 0
    step_stats = defaultdict(lambda: [0, 0, 0])
    running = {}
    # Replayed donor rows wait here until a non-donor row is written: those at a step row's tick follow it, so
    # only the target-derived counts sit before step rows (how dio_report tells a reconstruction).
    pending = []
    output_damage = defaultdict(set)

    @lru_cache(maxsize=4)
    def shard(key):
        source = dio_events.parse(seg / key / dio_events.EVENTS)
        return (*_slice(seg / key, by_key[key], source), *dio_events.snapshot_damage(source))

    last = seg / windows[-1]["key"]
    # Measured shards share the runner settings; the final run inherits this shard's config.
    record_counters = not counters_off(last)
    period = int(stat(stats_blocks(last / "stats.txt")[0], "clk_domain.clock") or 1000)
    with (out / dio_events.EVENTS).open("w") as stream:
        def put(text, tick=None, step=False):
            if step:
                later = [p for p in pending if p[0] == tick]
                stream.writelines(p[1] for p in pending if p[0] != tick)
                stream.write(text)
                stream.writelines(p[1] for p in later)
            else:
                stream.writelines(p[1] for p in pending)
                stream.write(text)
            pending.clear()

        put(dio_events.HEADER + "\n")
        for w in windows:
            key = w["key"]
            anchors = w.get("anchors") if key not in ticks else None
            source = anchors[0] if anchors else w["source"]
            role = "detailed" if key in ticks else "modeled" if anchors else "reused"
            lo, hi, kept, counters, integrity, damage = shard(source)
            duration = w["duration"] if anchors else ticks[source]
            if cursor is None:
                cursor = lo
            begin, end = cursor, cursor + duration

            def place(t, begin=begin, lo=lo, hi=hi, duration=duration, anchors=anchors):
                return begin + (round((t - lo) * duration / (hi - lo)) if anchors else t - lo)

            replayed = _replay(counters, running) if record_counters else []
            replay_scope = f"replay/{key}/{source}" if integrity != "unverified" else ""
            if record_counters and replay_scope:
                for (a, _), (b, _), damaged_scope, _ in damage:
                    if max(a, lo) <= min(b, hi):
                        damaged = place(max(a, lo)), place(min(b, hi))
                        scope = f"{replay_scope}/{damaged_scope}"
                        output_damage[scope].add(damaged)
            edges = {lo: (_marker_kind(w["cut"], "roi_begin"), begin), hi: (_marker_kind(w["end"], "roi_end"), end)}
            mismatch = []
            payload = defaultdict(list)
            if role != "detailed":
                for hart, kind, name, value in json.loads((seg / "layers" / f"{key}.events").read_text()):
                    payload[hart].append((kind, name, value))
                for queue in payload.values():
                    queue.reverse()
            snapshots = bool(replayed)
            replayed.reverse()
            for row in kept:
                while replayed and replayed[-1][0].line < row.line:
                    _put_replayed(pending, replayed.pop(), place, edges, replay_scope)
                tick = place(row.tick)
                kind, name, value = row.kind, row.name, row.value
                if role != "detailed" and kind not in ("sample", "state"):
                    queue = payload[row.hart]
                    if not queue or queue[-1][0] != kind:
                        raise Unreconciled(f"{key}: hart {row.hart} event stream differs from {source}")
                    _, name, value = queue.pop()
                    # Snapshots are replayed only where the donor took them: at hart-0 dio.part.* span edges.
                    if (snapshots and row.hart == 0 and kind in ("span_begin", "span_end")
                            and name.startswith(dio_events.PART_PREFIX)
                            and not row.name.startswith(dio_events.PART_PREFIX)):
                        mismatch.append(tick)
                if anchors and kind == "sample":
                    # Activity buckets are observations, not modeled samples.
                    continue
                text = ""
                if record_counters and kind in ("step", "roi_end"):
                    closing = kind == "roi_end"
                    counts = [a + b for a, b in zip(cumulative, w["instructions"])] if closing else cumulative
                    scope = f"\ttarget/{key}" if replay_scope else ""
                    for hart, n in enumerate(counts):
                        text += f"{tick}\t{hart}\tcounter\tdio.counter.insts\t{n}{scope}\n"
                    text += (f"{tick}\t0\tcounter\tdio.counter.gemmini_commands\t"
                             f"{commands + (w['rocc'] if closing else 0)}{scope}\n")
                put(text + f"{tick}\t{row.hart}\t{kind}\t{name}\t{value}\n", tick, kind == "step")
            while replayed:
                _put_replayed(pending, replayed.pop(), place, edges, replay_scope)
            if any(payload.values()):
                raise Unreconciled(f"{key}: unmatched target SDK events")
            intervals.append((begin, end, w["step"], w["layer"], role, ":".join(anchors) if anchors else source,
                              hi - lo, MISMATCH if mismatch else "", ",".join(map(str, mismatch)),
                              _baseline(w.get("step0_baseline")) if record_counters else ""))
            commands += w["rocc"]
            cumulative = [a + b for a, b in zip(cumulative, w["instructions"], strict=True)]
            stats = step_stats[w["step"]]
            stats[0] += duration
            stats[1] = end
            stats[2] += w["rocc"]
            summary = seg / source / npu_summary.FILENAME
            if summary.is_file():
                sources.append((summary, begin - lo, lo, duration / (hi - lo)))
            else:
                missing.append((begin / 1e6, end / 1e6))
            cursor = end
        put("")
    event_path = out / dio_events.EVENTS
    rows = dio_events.parse(event_path)
    if output_damage or any(row.scope for row in rows):
        dio_events.write(event_path, _declare_replay(rows, output_damage))
    npu_summary.merge_summaries(out / npu_summary.FILENAME, sources, missing=missing)
    # source_ticks: the source window's measured length (a sub-window's source length is its reconstructed length
    # x source_ticks / (end - begin)); reason/mismatch_ticks: reconstructed ticks of target part edges with no
    # donor snapshot; step0_baseline: the target's counts from roi_begin to the first step (first window only).
    with (out / "diollama-intervals.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("begin", "end", "step", "layer", "kind", "source", "source_ticks", "reason",
                         "mismatch_ticks", "step0_baseline"))
        writer.writerows(intervals)
    with (out / "stats.txt").open("w") as stream:
        for duration, end, count in [(0, 0, 0), *step_stats.values()]:
            stream.write(f"\n---------- Begin Simulation Statistics ----------\nsimFreq 1000000000000\n"
                         f"system.clk_domain.clock {period}\nsimTicks {duration}\nfinalTick {end}\n"
                         f"system.gemmini.commands {count}\nsystem.gemmini.modelFaults 0\n"
                         "---------- End Simulation Statistics   ----------\n")
    for name in ("simout.txt", "simerr.txt", "config.json", "config.ini"):
        shutil.copyfile(last / name, out / name)


def _put_replayed(pending, item, place, edges, scope):
    """Queue one replayed row (and its rebase rows) at reconstructed ticks. A close row is rebound to the
    target marker at the window edge it closes, whose kind may differ from the donor's."""
    row, name, value, extra = item
    tick = place(row.tick)
    if name.startswith(dio_events.CLOSE_PREFIX):
        kind, value = edges[row.value] if row.value in edges else (
            name.removeprefix(dio_events.CLOSE_PREFIX).removesuffix(dio_events.REPLAY_SUFFIX), place(row.value))
        name = f"{dio_events.CLOSE_PREFIX}{kind}{dio_events.REPLAY_SUFFIX}"
    scope = f"\t{scope}/{row.scope}" if scope and row.scope else ""
    pending.append((tick, f"{tick}\t{row.hart}\tcounter\t{name}\t{value}{scope}\n"))
    pending.extend((place(t), f"{place(t)}\t{h}\tcounter\t{n}\t{v}{scope}\n") for t, h, n, v in extra)


def _declare_replay(rows, damage):
    """Seal emitted groups after retiming, when multiple ticks can collapse onto one tick."""
    seq = defaultdict(int)
    orphan_ticks = defaultdict(set)
    for scope, ranges in damage.items():
        for a, b in ranges:
            orphan_ticks[a].add(scope)
            orphan_ticks[b].add(scope)
    buckets = {tick: list(group) for tick, group in groupby(rows, key=lambda row: row.tick)}
    for tick in sorted(buckets.keys() | orphan_ticks.keys()):
        scopes = defaultdict(list)
        for row in buckets.get(tick, ()):
            if row.scope:
                scopes[row.scope].append(dio_events.member_key(row))
            yield row
        for scope in sorted(scopes.keys() | orphan_ticks.get(tick, set())):
            role = "settle" if scope.endswith("/settle") else "replay"
            index, manifest = dio_events.group_end(tick, scope, seq[scope], role, tuple(scopes[scope]))
            seq[scope] += 1
            yield index
            if not any(a <= tick <= b for a, b in damage.get(scope, ())):
                yield manifest


def _baseline(counts):
    """The layer pass's step0_baseline as dio_report's {counter: {hart: count}}, JSON for the sidecar."""
    if not counts:
        return ""
    return json.dumps({"dio.counter.insts": dict(enumerate(counts["instructions"])),
                       "dio.counter.gemmini_commands": {0: counts["rocc"]}}, separators=(",", ":"))
