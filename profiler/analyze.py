#!/usr/bin/env python3
"""SoC breakdown of one DioLlama gem5 run.

    analyze.py <gem5 outdir> [--trace trace.json] [--stats stats.txt] [--json]
               [--block N]

The window is the chosen stats dump, [finalTick - simTicks, finalTick]:
the whole run in SE / bare metal, one test in an FS run that resets and
dumps stats around each binary (--block 0 is the first test).

Reads the Chrome/Perfetto trace written with --trace and gem5's stats.txt
and reports, over the simulated time:

  time       how much the core ran alone, the NPU ran alone, both overlapped,
             or neither (core parked while the NPU idles)
  units      per NPU controller (LOAD / EXECUTE / STORE / CONFIG): commands,
             busy time (union of command slices, Issued -> Retired),
             utilization over the whole run and over the NPU's active span
             (first LOAD/EXECUTE/STORE or DMA start to last end; CONFIG
             commands at program start would stretch it), mean RS queue wait
  dma        requests, bytes, achieved bandwidth, request latency
  waits      core time parked per reason (FENCE_WAIT, RS_FULL, RD_WAIT)

Only the Python standard library is used.
"""

import argparse
import json
import sys
from pathlib import Path

HART_TID_BASE = 16
UNIT_TRACKS = ("LOAD", "EXECUTE", "STORE", "CONFIG")
LOOP_NAMES = ("LOOP_WS",)  # spans its generated commands; not unit work


def union(intervals):
    """Merge [start, end) intervals into a sorted, disjoint list."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def length(intervals):
    return sum(end - start for start, end in intervals)


def intersect(a, b):
    """Intersection of two disjoint sorted interval lists."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if start < end:
            out.append([start, end])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def weighted_percentile(pairs, p):
    """Percentile of (value, weight) pairs; a per-command DMA span weighs its requests."""
    if not pairs:
        return 0.0
    ordered = sorted(pairs)
    target, seen = p / 100 * sum(w for _, w in ordered), 0
    for value, weight in ordered:
        seen += weight
        if seen >= target:
            return value
    return ordered[-1][0]


def load_trace(path):
    events = json.loads(Path(path).read_text())
    track = {}
    for e in events:
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            track[e["tid"]] = e["args"]["name"]

    units = {name: [] for name in UNIT_TRACKS}
    loops, waits, dma_open, dma = [], [], {}, []
    for e in events:
        ph = e.get("ph")
        if ph == "X":
            span = (e["ts"], e["ts"] + e["dur"])
            if e["tid"] >= HART_TID_BASE:
                waits.append((e["tid"] - HART_TID_BASE, e["name"], span))
            elif e["name"] in LOOP_NAMES:
                loops.append(span)
            elif track.get(e["tid"]) in units:
                units[track[e["tid"]]].append((span, {**e.get("args", {}), "name": e["name"]}))
        elif ph == "b":
            dma_open[e["id"]] = e
        elif ph == "e" and e["id"] in dma_open:
            begin = dma_open.pop(e["id"])
            args = begin["args"]
            # One request, or a per-command span summarising `requests` of them.
            requests = args.get("requests", 1)
            latency = args.get("mean_latency_us", e["ts"] - begin["ts"])
            dma.append((begin["name"], begin["ts"], e["ts"], args["bytes"], requests, latency))
    return units, loops, waits, dma


def load_stats(path):
    """One dict per stats dump (a run with m5 dumpstats has several)."""
    blocks, stats = [], None
    for line in Path(path).read_text().splitlines():
        if "Begin Simulation Statistics" in line:
            stats = {}
            blocks.append(stats)
            continue
        parts = line.split()
        if stats is not None and len(parts) >= 2 and not line.startswith("-"):
            try:
                stats[parts[0]] = float(parts[1])
            except ValueError:
                pass
    if not blocks:                                   # no dump header: one block
        stats = {}
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                try:
                    stats[parts[0]] = float(parts[1])
                except ValueError:
                    pass
        blocks.append(stats)
    return blocks


def stat(stats, suffix):
    """Value of the stat named @suffix under any root (system., board.)."""
    for key, value in stats.items():
        if key == suffix or key.endswith("." + suffix):
            return value
    return 0.0


def busiest_core(stats):
    """(cycles, ipc) of the core with the most cycles (FS has a boot core)."""
    cores = [(v, k) for k, v in stats.items() if k.endswith(".numCycles")]
    if not cores:
        return 0.0, 0.0
    cycles, key = max(cores)
    return cycles, stats.get(key[: -len("numCycles")] + "ipc", 0.0)


def analyze(trace_path, stats_path, block=-1):
    units, loops, waits, dma = load_trace(trace_path)
    stats = load_stats(stats_path)[block]
    freq = stat(stats, "simFreq")                    # ticks per second
    to_us = 1e6 / freq if freq else 0.0
    end_us = stat(stats, "finalTick") * to_us        # dumps cover
    sim_us = stat(stats, "simTicks") * to_us         # [final - sim, final]
    start_us = end_us - sim_us
    window = [[start_us, end_us]]

    def inside(span):
        return span[0] < end_us and span[1] > start_us

    units = {n: [(sp, a) for sp, a in sl if inside(sp)] for n, sl in units.items()}
    loops = [sp for sp in loops if inside(sp)]
    waits = [w for w in waits if inside(w[2])]
    dma = [d for d in dma if inside((d[1], d[2]))]

    every = [span for name, slices in units.items() if name != "CONFIG"
             for span, _ in slices]
    every += [(start, end) for _, start, end, *_ in dma]
    active = (min(end_us, max(e for _, e in every)) -
              max(start_us, min(s for s, _ in every))) if every else 0.0

    unit_report = {}
    npu_spans = []
    for name, slices in units.items():
        spans = [span for span, _ in slices]
        npu_spans += spans
        busy = length(intersect(union(spans), window))
        queue = [a.get("queue_wait_us", 0.0) for _, a in slices]
        unit_report[name] = {
            "commands": len(slices),
            "busy_us": busy,
            "utilization": busy / sim_us if sim_us else 0.0,
            "utilization_active": busy / active if active else 0.0,
            "mean_queue_wait_us": sum(queue) / len(queue) if queue else 0.0,
        }
    npu_spans += [(start, end) for _, start, end, *_ in dma]
    npu_busy = intersect(union(npu_spans), window)

    parked = intersect(union([span for _, _, span in waits]), window)
    core_running = complement(parked, start_us, end_us)
    both = length(intersect(core_running, npu_busy))
    npu_only = length(intersect(parked, npu_busy))
    time = {
        "sim_us": sim_us,
        "npu_active_span_us": active,
        "core_only_us": length(core_running) - both,
        "npu_only_us": npu_only,
        "overlap_us": both,
        "neither_us": length(parked) - npu_only,
    }

    wait_report = {}
    for _, kind, span in waits:
        entry = wait_report.setdefault(kind, {"count": 0, "us": 0.0})
        entry["count"] += 1
        entry["us"] += length(intersect([list(span)], window))

    dma_report = {}
    for op in ("DMA_READ", "DMA_WRITE"):
        spans = [d for d in dma if d[0] == op]
        requests = sum(d[4] for d in spans)
        total = sum(d[3] for d in spans)
        lat = [(d[5], d[4]) for d in spans]     # (mean latency, requests)
        busy = length(union([(d[1], d[2]) for d in spans]))
        dma_report[op] = {
            "requests": requests,
            "bytes": total,
            "bandwidth_gbps_over_sim": total / sim_us / 1e3 if sim_us else 0.0,
            "bandwidth_gbps_while_active": total / busy / 1e3 if busy else 0.0,
            "mean_latency_ns": 1e3 * sum(m * n for m, n in lat) / requests if requests else 0.0,
            "p95_latency_ns": 1e3 * weighted_percentile(lat, 95),
        }

    cycles, ipc = busiest_core(stats)
    core = {
        "cycles": cycles,
        "ipc": ipc,
        "gemmini_commands": stat(stats, "gemmini.commands"),
        "loops": len(loops),
        "model_faults": stat(stats, "gemmini.modelFaults"),
    }
    return {"core": core, "time": time, "units": unit_report,
            "dma": dma_report, "waits": wait_report}


def complement(intervals, start, end):
    """[start, end) minus a disjoint sorted interval list."""
    out, cursor = [], start
    for s, e in intervals:
        if s > cursor:
            out.append([cursor, s])
        cursor = max(cursor, e)
    if cursor < end:
        out.append([cursor, end])
    return out


def markdown(r):
    t, c = r["time"], r["core"]
    pct = lambda us: 100 * us / t["sim_us"] if t["sim_us"] else 0.0
    lines = [
        "# DioLlama breakdown",
        "",
        (
            f"sim {t['sim_us']:.3f} us, core {c['cycles']:.0f} cycles "
            f"(IPC {c['ipc']:.3f}), {c['gemmini_commands']:.0f} RoCC commands, "
            f"{c['loops']} LOOP_WS, {c['model_faults']:.0f} model faults; "
            f"NPU active span {t['npu_active_span_us']:.3f} us"
        ),
        "",
        "## Time",
        "",
        "| | us | % of sim |",
        "|---|---:|---:|",
    ]
    for key, label in (("core_only_us", "core only"), ("overlap_us", "core + NPU"),
                       ("npu_only_us", "NPU only (core parked)"),
                       ("neither_us", "neither (core parked, NPU idle)")):
        lines.append(f"| {label} | {t[key]:.3f} | {pct(t[key]):.1f} |")

    lines += ["", "## NPU units", "",
              "| unit | commands | busy us | util (run) | util (NPU span) | mean queue wait us |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, u in r["units"].items():
        lines.append(f"| {name} | {u['commands']} | {u['busy_us']:.3f} | "
                     f"{100 * u['utilization']:.1f}% | {100 * u['utilization_active']:.1f}% | "
                     f"{u['mean_queue_wait_us']:.3f} |")

    lines += ["", "## DMA", "",
              ("| | requests | bytes | GB/s over sim | GB/s while active | "
               "mean latency ns | p95 latency ns |"),
              "|---|---:|---:|---:|---:|---:|---:|"]
    for op, d in r["dma"].items():
        lines.append(f"| {op} | {d['requests']} | {d['bytes']} | "
                     f"{d['bandwidth_gbps_over_sim']:.3f} | "
                     f"{d['bandwidth_gbps_while_active']:.3f} | "
                     f"{d['mean_latency_ns']:.1f} | {d['p95_latency_ns']:.1f} |")

    lines += ["", "## Core waits", "", "| reason | count | us | % of sim |",
              "|---|---:|---:|---:|"]
    for kind, w in sorted(r["waits"].items()):
        lines.append(f"| {kind} | {w['count']} | {w['us']:.3f} | {pct(w['us']):.1f} |")
    if not r["waits"]:
        lines.append("| (none) | 0 | 0 | 0 |")
    return "\n".join(lines) + "\n"


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("outdir", type=Path)
    p.add_argument("--trace", default="trace.json")
    p.add_argument("--stats", default="stats.txt")
    p.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    p.add_argument("--block", type=int, default=-1,
                   help="stats dump to analyze (FS runs dump one per test; default last)")
    args = p.parse_args(argv)

    report = analyze(args.outdir / args.trace, args.outdir / args.stats, args.block)
    print(json.dumps(report, indent=2) if args.json else markdown(report), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
