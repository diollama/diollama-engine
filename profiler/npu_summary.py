"""Reduce gem5's Chrome trace to the inputs used by the llama report."""

import json
from collections import defaultdict
from pathlib import Path
from typing import TypedDict

from analyze import HART_TID_BASE, LOOP_NAMES, UNIT_TRACKS, union

FILENAME = "npu-view.json"
UNITS = ("LOAD", "EXECUTE", "STORE")
DMA_OPS = ("DMA_READ", "DMA_WRITE")


class NpuView(TypedDict):
    busy: list[list[float]]
    LOAD: dict
    EXECUTE: dict
    STORE: dict
    DMA_READ: dict
    DMA_WRITE: dict
    waits: dict[str, list[list[float]]]
    waits_by_hart: dict[str, list[list[float]]]
    commands: list[float]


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
    tracks, pending = {}, {}
    starts = {name: [] for name in UNIT_TRACKS}
    busy = {name: [] for name in UNITS}
    dma = {name: [] for name in DMA_OPS}
    waits = defaultdict(list)
    waits_by_hart = defaultdict(list)
    for e in _events(path):
        phase = e["ph"]
        if phase == "M":
            if e["name"] == "thread_name":
                tracks[e["tid"]] = e["args"]["name"]
            continue
        ts = e["ts"]
        if phase == "e":
            if (opened := pending.pop(e["id"], None)) is not None:
                name, start, size, requests = opened
                dma[name].append([start, min(ts, hi_us), size, requests])
            continue
        if not lo <= ts * 1e6 <= hi:
            continue
        if phase == "b" and e["name"] in dma:
            args = e["args"]
            pending[e["id"]] = e["name"], ts, args["bytes"], args.get("requests", 1)
        elif phase == "X":
            dur = e["dur"]
            end = (hi_us, 0) if (ts + dur) * 1e6 > hi + 0.01 else (ts, dur)
            if e["tid"] >= HART_TID_BASE:
                waits[e["name"]].append((ts, *end))
                waits_by_hart[str(e["tid"] - HART_TID_BASE)].append((ts, *end))
            elif e["name"] not in LOOP_NAMES and (unit := tracks.get(e["tid"])) in starts:
                starts[unit].append(ts)
                if unit in busy:
                    busy[unit].append((ts, *end))
    data = {"busy": {k: _local_union(v) for k, v in busy.items()},
            "starts": {k: sorted(v) for k, v in starts.items()},
            "dma": {k: sorted(v) for k, v in dma.items()},
            "waits": {k: _local_union(v) for k, v in waits.items()},
            "waits_by_hart": {k: _local_union(v) for k, v in waits_by_hart.items()}}
    path.with_name(FILENAME).write_text(json.dumps(data, separators=(",", ":")))
    path.unlink()


def merge_summaries(out: Path, shards) -> None:
    """Stitch windowed projections; coalesce busy intervals that meet at a seam."""
    interval_keys = ("busy", "waits", "waits_by_hart")
    merged = {key: defaultdict(list) for key in (*interval_keys, "starts", "dma")}
    found = False
    for path, shift_ticks, *model in shards:
        found = True
        shift = shift_ticks / 1e6
        data = json.loads(path.read_text())
        if model and model[1] != 1:
            origin, scale = model[0] / 1e6, model[1]
            def at(t):
                return origin + (t - origin) * scale
            for key in interval_keys:
                for spans in data[key].values():
                    for item in spans:
                        item[:] = [at(item[0]), at(item[1]), item[2] * scale]
            for values in data["starts"].values():
                values[:] = [at(t) for t in values]
            for spans in data["dma"].values():
                for item in spans:
                    item[:2] = [at(t) for t in item[:2]]
        for key in interval_keys:
            for name, spans in data.get(key, {}).items():
                merged[key][name].extend([a + shift, (ts + shift) + d] for a, ts, d in spans)
        for name, starts in data["starts"].items():
            merged["starts"][name].extend(s + shift for s in starts)
        for name, spans in data["dma"].items():
            merged["dma"][name].extend([a + shift, b + shift, size, n] for a, b, size, n in spans)
    if not found:
        return
    for key in interval_keys:
        for name, spans in merged[key].items():
            merged[key][name] = union(spans)
    for key in ("starts", "dma"):
        for values in merged[key].values():
            values.sort()
    out.write_text(json.dumps(merged, separators=(",", ":")))


def load_view(path: Path) -> NpuView:
    data = json.loads(path.read_text())
    busy, starts, dma = (data[k] for k in ("busy", "starts", "dma"))
    lanes = {name: {"busy": busy[name], "starts": starts[name]} for name in UNITS}
    for name in DMA_OPS:
        spans = [tuple(span) for span in dma[name]]
        lanes[name] = {"busy": union([(a, b) for a, b, *_ in spans]),
                       "starts": [a for a, *_ in spans], "spans": spans}
    return {
        "LOAD": lanes["LOAD"],
        "EXECUTE": lanes["EXECUTE"],
        "STORE": lanes["STORE"],
        "DMA_READ": lanes["DMA_READ"],
        "DMA_WRITE": lanes["DMA_WRITE"],
        "busy": union([span for lane in lanes.values() for span in lane["busy"]]),
        "commands": sorted(s for values in starts.values() for s in values),
        "waits": data["waits"],
        "waits_by_hart": data.get("waits_by_hart", {}),
    }
