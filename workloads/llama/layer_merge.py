"""Rebuild the SDK stream with target payloads and representative event offsets."""

import csv
import json
import shutil
from collections import defaultdict
from functools import lru_cache

import dio_events
import npu_summary
from segments import stat, stats_blocks


class Unreconciled(RuntimeError):
    """The observed window has no matching measured boundary or SDK event sequence."""


def _marker(row, cut, roi):
    if row.hart:
        return False
    if cut is None:
        return row.kind == roi
    kind = "layer" if "." in cut else "step"
    return row.kind == kind and row.value == int(cut.split(".")[-1])


def _slice(work, w):
    rows = dio_events.parse(work / dio_events.EVENTS)
    start = next((i for i, r in enumerate(rows) if _marker(r, w["cut"], "roi_begin")), None)
    if start is None:
        raise Unreconciled(f"{work}: no detailed start at {w['cut']}")
    end = next((i for i in range(start + 1, len(rows)) if _marker(rows[i], w["end"], "roi_end")), None)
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
    return lo, hi, kept


def measured_bounds(work, w):
    lo, hi, _ = _slice(work, w)
    return lo, hi


def reconstruct(out, windows, ticks):
    seg = out / "seg"
    by_key = {w["key"]: w for w in windows}
    sources, missing = [], []
    intervals = []
    cursor = None
    cumulative = [0] * len(windows[0]["instructions"])
    commands = 0
    step_stats = defaultdict(lambda: [0, 0, 0])

    @lru_cache(maxsize=4)
    def shard(key):
        return _slice(seg / key, by_key[key])

    last = seg / windows[-1]["key"]
    period = int(stat(stats_blocks(last / "stats.txt")[0], "clk_domain.clock") or 1000)
    with (out / dio_events.EVENTS).open("w") as stream:
        stream.write(dio_events.HEADER + "\n")
        for w in windows:
            key = w["key"]
            anchors = w.get("anchors") if key not in ticks else None
            source = anchors[0] if anchors else w["source"]
            role = "detailed" if key in ticks else "modeled" if anchors else "reused"
            lo, hi, kept = shard(source)
            duration = w["duration"] if anchors else ticks[source]
            if cursor is None:
                cursor = lo
            begin, end = cursor, cursor + duration
            intervals.append((begin, end, w["step"], w["layer"], role, ":".join(anchors) if anchors else source))
            payload = defaultdict(list)
            if role != "detailed":
                for hart, kind, name, value in json.loads((seg / "layers" / f"{key}.events").read_text()):
                    payload[hart].append((kind, name, value))
                for queue in payload.values():
                    queue.reverse()
            for row in kept:
                offset = row.tick - lo
                tick = begin + (round(offset * duration / (hi - lo)) if anchors else offset)
                kind, name, value = row.kind, row.name, row.value
                if role != "detailed" and kind not in ("sample", "state"):
                    queue = payload[row.hart]
                    if not queue or queue[-1][0] != kind:
                        raise Unreconciled(f"{key}: hart {row.hart} event stream differs from {source}")
                    _, name, value = queue.pop()
                if anchors and kind == "sample":
                    # Activity buckets are observations, not modeled samples.
                    continue
                if kind in ("step", "roi_end"):
                    closing = kind == "roi_end"
                    counts = [a + b for a, b in zip(cumulative, w["instructions"])] if closing else cumulative
                    for hart, n in enumerate(counts):
                        stream.write(f"{tick}\t{hart}\tcounter\tdio.counter.insts\t{n}\n")
                    stream.write(f"{tick}\t0\tcounter\tdio.counter.gemmini_commands\t"
                                 f"{commands + (w['rocc'] if closing else 0)}\n")
                stream.write(f"{tick}\t{row.hart}\t{kind}\t{name}\t{value}\n")
            if any(payload.values()):
                raise Unreconciled(f"{key}: unmatched target SDK events")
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
    npu_summary.merge_summaries(out / npu_summary.FILENAME, sources, missing=missing)
    with (out / "diollama-intervals.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("begin", "end", "step", "layer", "kind", "source"))
        writer.writerows(intervals)
    with (out / "stats.txt").open("w") as stream:
        for duration, end, count in [(0, 0, 0), *step_stats.values()]:
            stream.write(f"\n---------- Begin Simulation Statistics ----------\nsimFreq 1000000000000\n"
                         f"system.clk_domain.clock {period}\nsimTicks {duration}\nfinalTick {end}\n"
                         f"system.gemmini.commands {count}\nsystem.gemmini.modelFaults 0\n"
                         "---------- End Simulation Statistics   ----------\n")
    for name in ("simout.txt", "simerr.txt", "config.json", "config.ini"):
        shutil.copyfile(last / name, out / name)
