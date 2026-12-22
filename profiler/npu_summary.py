"""Reduce gem5's Chrome trace to the inputs used by the llama report."""

import json
from array import array
from collections import defaultdict
from heapq import merge
from pathlib import Path
from typing import TypedDict

from analyze import HART_TID_BASE, LOOP_NAMES, UNIT_TRACKS, CommandRecords, Tracks
from npu_stream import Columns, Window, compact, compact_times, read_view, union_sorted, write_array, write_channels

FILENAME = "npu-view.json"
UNITS = ("LOAD", "EXECUTE", "STORE")
DMA_OPS = ("DMA_READ", "DMA_WRITE")


class NpuView(TypedDict):
    generated: dict
    busy: list[list[float]] | Columns
    LOAD: dict
    EXECUTE: dict
    STORE: dict
    DMA_READ: dict
    DMA_WRITE: dict
    waits: dict[str, list[list[float]]]
    waits_by_hart: dict[str, list[list[float]]]
    commands: list[float] | array
    kernels: list  # LOOP_WS rows, see CommandRecords.result
    conv: list
    work: list
    posts: list
    placeholders: list
    counts_recorded: bool
    counts_missing: list  # [begin_us, end_us, reason]: counts unknown there
    trace_missing: list  # [begin_us, end_us, reason]: no trace at all there


def trace_input(run: Path) -> Path | None:
    return next((run / name for name in (FILENAME, "trace.json") if (run / name).is_file()), None)


def _events(path):
    # ChromeTraceWriter emits one event per line. Only non-native formatting needs a full parse.
    with path.open() as src:
        if src.readline().strip() == "[":
            for line in src:
                text = line.strip()
                if text == "]":
                    return
                yield json.loads(text.removesuffix(","))
            raise ValueError(f"incomplete Gemmini trace: {path}")
    yield from json.loads(path.read_text())


def _local_union(spans):
    """Keep the winning end as (timestamp, duration) to shift before adding duration."""
    merged = []
    end = float("-inf")
    for start, ts, dur in sorted(spans):
        stop = ts + dur
        # Touching endpoints can split after shifting: raw computes (ts + shift) + dur.
        # Only join here if the overlap exceeds half a tick (well above float noise).
        if end - start > 0.5e-6:
            if stop > end:
                merged[-1][1:] = ts, dur
                end = stop
        else:
            merged.append([start, ts, dur])
            end = stop
    return merged


def reduce_trace(path: Path, window: tuple[float, float]) -> None:
    """Keep work issued in the measured tick window, trimming tails at its end."""
    lo, hi = window
    hi_us = hi / 1e6
    pending = {}
    starts = {name: [] for name in UNIT_TRACKS}
    busy = {name: [] for name in UNITS}
    dma = {name: [] for name in DMA_OPS}
    waits = defaultdict(list)
    waits_by_hart = defaultdict(list)
    records = CommandRecords()
    tracks = records.tracks
    for e in _events(path):
        phase = e["ph"]
        if phase == "M":
            if e["name"] == "thread_name":
                tracks.register(e["tid"], e["args"])
                unit = tracks[e["tid"]]
                if unit in tracks.extra:
                    starts[unit] = []
                    busy[unit] = []
            else:
                records.metadata(e)
            continue
        ts = e["ts"]
        if phase == "e":
            if (opened := pending.pop(e["id"], None)) is not None:
                name, start, size, requests, command = opened
                dma[name].append([start, min(ts, hi_us), size, requests])
                records.dma(command, name, start, min(ts, hi_us), size)
            continue
        if not lo <= ts * 1e6 <= hi:
            continue
        if phase == "i" and e["name"] == "diollama_unfinished":
            records.unfinished(e)
        elif phase == "b" and e["name"] in dma:
            args = e["args"]
            pending[e["id"]] = e["name"], ts, args["bytes"], args.get("requests", 1), args.get("command_id")
        elif phase == "X":
            dur = e["dur"]
            end = (hi_us, 0) if (ts + dur) * 1e6 > hi + 0.01 else (ts, dur)
            if tracks.hart(e["tid"]):
                waits[e["name"]].append((ts, *end))
                waits_by_hart[str(e["tid"] - HART_TID_BASE)].append((ts, *end))
                continue
            unit = tracks.get(e["tid"])
            records.slice(e, unit, end[0] + end[1])
            if unit in starts and (unit in tracks.extra or e["name"] not in LOOP_NAMES):
                starts[unit].append(ts)
                if unit in busy:
                    busy[unit].append((ts, *end))
    data = {"busy": {k: _local_union(v) for k, v in busy.items()},
            "starts": {k: sorted(v) for k, v in starts.items()},
            "dma": {k: sorted(v) for k, v in dma.items()},
            "waits": {k: _local_union(v) for k, v in waits.items()},
            "waits_by_hart": {k: _local_union(v) for k, v in waits_by_hart.items()},
            **records.result(hi_us), "window": [lo / 1e6, hi_us]}
    if tracks.extra:
        data["npu_tracks"] = tracks.extra
    path.with_name(FILENAME).write_text(json.dumps(data, separators=(",", ":")))
    path.unlink()


RECORD_LISTS = ("kernels", "conv", "work", "posts", "placeholders")


def _timestamp(row):
    return row["ts"] if isinstance(row, dict) else row[0]


def merge_summaries(out: Path, shards, missing=()) -> None:
    """Stitch windowed projections; coalesce busy intervals that meet at a seam.

    missing: merged-time [begin_us, end_us] ranges of expected shards that have no summary at all.
    """
    interval_keys = ("busy", "waits", "waits_by_hart")
    merged = {key: defaultdict(list) for key in (*interval_keys, "starts", "dma")}
    records = {key: [] for key in RECORD_LISTS}
    counts_missing = [[a, b, "shard-missing"] for a, b in missing]
    trace_missing = [list(row) for row in counts_missing]
    all_counts = True
    donors = {}
    tracks = Tracks()
    for path, shift_ticks, *model in shards:
        if path not in donors:
            donors[path] = read_view(path, donor=True)
            for name, spec in donors[path].get("npu_tracks", {}).items():
                if tracks.extra.get(name) != spec:
                    tracks.register(spec["tid"], dict(spec, name=name))
            for key in RECORD_LISTS:
                donors[path].get(key, []).sort(key=_timestamp)
        data = donors[path]
        window = Window(shift_ticks, model)
        for key in RECORD_LISTS:
            records[key].append(window.records(key, data.get(key, ())))
        if not data.get("counts"):
            all_counts = False
            if "window" in data:
                counts_missing.append([*map(window.at, data["window"]), "no-counts-metadata"])
        for a, b, reason in data.get("missing", []):
            row = [window.at(a), window.at(b), reason]
            counts_missing.append(row)
            trace_missing.append(list(row))
        for key in merged:
            for name, values in data.get(key, {}).items():
                merged[key][name].append(window.channel(key, values))
    if not donors:
        return
    pending = out.with_suffix(".json.tmp")
    with pending.open("w") as stream:
        stream.write("{")
        write_channels(stream, merged)
        if tracks.extra:
            stream.write('"npu_tracks":' + json.dumps(tracks.extra, separators=(",", ":")) + ",")
        stream.write('"counts_recorded":' + json.dumps(all_counts and not counts_missing))
        for key, rows in (("counts_missing", counts_missing), ("trace_missing", trace_missing)):
            stream.write(f',"{key}":')
            write_array(stream, sorted(rows))
        for key, sources in records.items():
            stream.write(f',"{key}":')
            write_array(stream, merge(*sources, key=_timestamp))
        stream.write("}")
    pending.replace(out)


def load_view(path: Path) -> NpuView:
    data = read_view(path)
    busy, starts, dma = (data[k] for k in ("busy", "starts", "dma"))
    tracks = data.get("npu_tracks", {})
    lanes = {name: {"busy": busy[name], "starts": starts[name]} for name in (*UNITS, *tracks)}
    for name in DMA_OPS:
        spans = dma[name]
        lanes[name] = {"busy": compact("dd", union_sorted((a, b) for a, b, *_ in spans)),
                       "starts": spans.columns[0] if isinstance(spans, Columns) else [a for a, *_ in spans],
                       "spans": spans}
    ordered = merge(*(lane["busy"] for lane in lanes.values()), key=lambda row: row[0])
    return {
        "LOAD": lanes["LOAD"],
        "EXECUTE": lanes["EXECUTE"],
        "STORE": lanes["STORE"],
        "DMA_READ": lanes["DMA_READ"],
        "DMA_WRITE": lanes["DMA_WRITE"],
        "generated": {name: {**lanes[name], "track": spec} for name, spec in tracks.items()},
        "busy": compact("dd", union_sorted(ordered)),
        "commands": compact_times(merge(*(rows for name, rows in starts.items()
                                         if name not in tracks or tracks[name]["kind"] == "command"))),
        "waits": data["waits"],
        "waits_by_hart": data.get("waits_by_hart", {}),
        "kernels": data.get("kernels", []),
        "conv": data.get("conv", []),
        "work": data.get("work", []),
        "posts": data.get("posts", []),
        "placeholders": data.get("placeholders", []),
        "counts_recorded": data.get("counts_recorded", False),
        "counts_missing": data.get("counts_missing", []),
        "trace_missing": data.get("trace_missing", []),
    }
