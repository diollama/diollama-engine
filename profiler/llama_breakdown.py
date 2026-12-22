#!/usr/bin/env python3
"""End-to-end breakdown of one diollama-bench run on DioLlama.

    llama_breakdown.py <gem5 outdir> [--records diollama_records.tsv]
                       [--trace trace.json] [--stats stats.txt]
                       [--json] [--perfetto OUT.json]

Inputs are the records file written by workloads/llama/diollama_bench
(one S/E pair per step, one N per ggml graph node with --ops, one T per
sampled token, each stamped with rdcycle/rdinstret) and gem5's stats.txt,
where the ROI start dumps one pre-ROI block and every step dumps one
block. Optionally the Gemmini trace (--trace) splits each node's time into
NPU-busy (LOAD/EXECUTE/STORE commands and DMA) and core-parked time per
wait reason.

Report, over the ROI:

  steps    per step (step 0 = prompt prefill, then one per token): time,
           instructions, IPC, Gemmini commands, sampled token, and how
           closely the records' cycles match gem5's block
  ops      time per ggml op (MUL_MAT, RMS_NORM, ...; SAMPLE is sampling
           plus detokenizing after the graph), prefill and decode mean
  kinds    time per node kind (tensor name without its layer suffix, e.g.
           ffn_up, result_output; unnamed nodes as OP@backend)
  layers   time per transformer layer (from the node name's -N suffix)
  nodes    slowest nodes of the first decode step

Node time is the interval since the previous record, so per step the
node times add up to the step exactly. Only the Python standard library
is used.
"""

import argparse
import json
import re
import sys
from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict
from heapq import merge
from itertools import chain, pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import UNIT_TRACKS, CommandRecords, load_stats, load_trace, stat, union
from npu_stream import Columns, compact, union_sorted, write_array
from npu_summary import DMA_OPS, FILENAME, RECORD_LISTS, UNITS, NpuView, load_view, trace_input

LAYER_SUFFIX = re.compile(r"^(.*?)(?:-|_l)(\d+)$")
BLOCK_MATCH = 0.01


def unescape(field):
    return re.sub(r"\\(.)", lambda m: {"t": "\t", "n": "\n"}.get(m.group(1), m.group(1)), field)


def load_records(path):
    """meta dict and one dict per step with its nodes, in record order."""
    meta, steps = {}, {}
    for line in Path(path).read_text().splitlines():
        if not line:
            continue
        kind, step, node, cycle, instret, op, backend, shape, name = line.split("\t", 8)
        name = unescape(name)
        if kind == "M":
            key, _, value = name.partition("=")
            meta[key] = value
            continue
        st = steps.setdefault(int(step), {"step": int(step), "nodes": [], "token": None})
        mark = (int(cycle), int(instret))
        if kind == "S":
            st["start"] = mark
        elif kind == "E":
            st["end"] = mark
        elif kind == "T":
            st["token"] = (int(node), name)
        elif kind == "N":
            st["nodes"].append({"node": int(node), "name": name, "op": op, "backend": backend,
                                "shape": shape, "mark": mark})
    return meta, [steps[k] for k in sorted(steps)]


def node_intervals(step):
    """Graph nodes plus the SAMPLE tail, each with the interval it closes."""
    rows, prev, layer = [], step["start"], None
    for n in step["nodes"]:
        base = n["name"].split(" (")[0]
        m = LAYER_SUFFIX.match(base)
        if m:
            kind, layer = m.group(1), int(m.group(2))
        elif base.startswith("node_") or base == "-":
            kind = f'{n["op"]}@{n["backend"]}'
        else:
            kind = base
        rows.append(dict(n, kind=kind, layer=layer if m or kind.endswith(n["backend"]) else None,
                         c0=prev[0], c1=n["mark"][0], insts=n["mark"][1] - prev[1]))
        prev = n["mark"]
    rows.append({"node": -1, "name": "(sample + detokenize)", "op": "SAMPLE", "backend": "CPU", "shape": "-",
                 "kind": "SAMPLE", "layer": None, "c0": prev[0], "c1": step["end"][0],
                 "insts": step["end"][1] - prev[1]})
    for r in rows:
        r["cycles"] = r["c1"] - r["c0"]
    return rows


class Timeline:
    """Maps a step's cycle stamps onto gem5 ticks (in us, like the trace)."""

    def __init__(self, stats, step):
        freq = stat(stats, "simFreq")
        self.to_us = 1e6 / freq if freq else 0.0
        period = stat(stats, "clk_domain.clock") or 1000.0
        self.cycle_us = period * self.to_us
        self.start_us = (stat(stats, "finalTick") - stat(stats, "simTicks")) * self.to_us
        self.origin = step["start"][0]

    def us(self, cycle):
        return self.start_us + (cycle - self.origin) * self.cycle_us


def npu_view(trace_path: Path) -> NpuView:
    """Busy intervals and start times per unit and DMA direction; waits by reason and by hart."""
    if Path(trace_path).name == FILENAME:
        return load_view(Path(trace_path))
    records = CommandRecords()
    units, _, waits, dma = load_trace(trace_path, records)
    # A raw trace has no window: an unfinished command leaves the rest of the trace unknown.
    found = records.result(float("inf"))
    lanes = {}
    tracks = records.tracks.extra
    for unit in (*UNITS, *tracks):
        slices = units.get(unit, [])
        lanes[unit] = {"busy": union([span for span, _ in slices]),
                      "starts": sorted(span[0] for span, _ in slices)}
    for op in DMA_OPS:
        spans = sorted((s, e, b, n) for name, s, e, b, n, _ in dma if name == op)
        lanes[op] = {"busy": union([(s, e) for s, e, _, _ in spans]),
                    "starts": [s for s, *_ in spans], "spans": spans}
    by_reason, by_hart = defaultdict(list), defaultdict(list)
    for hart, reason, span in waits:
        by_reason[reason].append(span)
        by_hart[str(hart)].append(span)
    return {
        "LOAD": lanes["LOAD"],
        "EXECUTE": lanes["EXECUTE"],
        "STORE": lanes["STORE"],
        "DMA_READ": lanes["DMA_READ"],
        "DMA_WRITE": lanes["DMA_WRITE"],
        "generated": {name: {**lanes[name], "track": spec} for name, spec in tracks.items()},
        "busy": union([span for name, sl in units.items() if name != "CONFIG" for span, _ in sl]
                      + [(s, e) for _, s, e, *_ in dma]),
        "waits": {k: union(v) for k, v in by_reason.items()},
        "waits_by_hart": {k: union(v) for k, v in by_hart.items()},
        "commands": sorted(span[0] for name, sl in units.items()
                           if name in UNIT_TRACKS or tracks[name]["kind"] == "command" for span, _ in sl),
        **{key: found[key] for key in RECORD_LISTS},
        "counts_recorded": found["counts"] and not found["missing"],
        "counts_missing": found["missing"],
        "trace_missing": found["missing"],
    }


COUNT_KEYS = ("macs", "SPAD_READ_rows", "SPAD_WRITE_rows", "ACC_READ_rows", "ACC_WRITE_rows")


def npu_in(view, lo, hi):
    """What the NPU did in [lo, hi): busy time, per-unit work, DMA traffic, core waits."""
    def busy(spans):
        # The unioned lane is sorted by end. Don't scan its full prefix for every op.
        first = bisect_right(spans, lo, key=lambda span: span[1])
        last = bisect_left(spans, hi, lo=first, key=lambda span: span[0])
        return sum(end - start for i in range(first, last)
                   if (start := max(spans[i][0], lo)) < (end := min(spans[i][1], hi)))

    def overlaps(ranges):
        return any(begin < hi and end > lo for begin, end, _ in ranges)

    out = {}
    if not overlaps(view["trace_missing"]):
        out = {"npu_busy_us": busy(view["busy"]),
               "waits_us": {k: busy(v) for k, v in view["waits"].items()},
               "gemmini_commands": count_in(view["commands"], lo, hi)}
        for unit in UNITS:
            out[unit] = {"us": busy(view[unit]["busy"]),
                         "commands": count_in(view[unit]["starts"], lo, hi)}
        if view.get("generated"):
            out["npu_tracks"] = {
                name: {**lane["track"], "busy_us": busy(lane["busy"]),
                       "count": count_in(lane["starts"], lo, hi)}
                for name, lane in view["generated"].items()
            }
        for op in DMA_OPS:
            d = view[op]
            first, last = bisect_left(d["starts"], lo), bisect_left(d["starts"], hi)
            size = requests = 0
            for i in range(first, last):
                _, _, b, n = d["spans"][i]
                size += b
                requests += n
            out[op] = {"us": busy(d["busy"]), "bytes": size, "requests": requests}
        out["dma_bytes"] = out["DMA_READ"]["bytes"] + out["DMA_WRITE"]["bytes"]
    # No counts at all (old trace) differs from counts missing somewhere: only the latter says where.
    if (view["counts_recorded"] or view["counts_missing"]) and not overlaps(view["counts_missing"]):
        # Rows are [ts, end, hart, posted, ...]; kernels end with the five counts and a flag, work with the counts.
        sums = [0] * len(COUNT_KEYS)
        for rows, tail in ((view["kernels"], -6), (view["conv"], -5), (view["work"], -5)):
            for row in rows:
                if lo <= row[0] < hi:
                    sums = [a + b for a, b in zip(sums, row[tail:][:5])]
        out.update(zip(COUNT_KEYS, sums))
    return out


def count_in(sorted_starts, lo, hi):
    return bisect_left(sorted_starts, hi) - bisect_left(sorted_starts, lo)


def block_cycles(stats):
    return stat(stats, "simTicks") / (stat(stats, "clk_domain.clock") or 1000.0)


def match_blocks(steps, blocks):
    """The stats block of each step, in order: the first later block whose
    length agrees with the step's records (skips extra dumps such as the
    pre-ROI block or a SIGUSR1 dump)."""
    out, i = [], 0
    for st in steps:
        cycles = st["end"][0] - st["start"][0]
        while i < len(blocks) and abs(block_cycles(blocks[i]) / cycles - 1) > BLOCK_MATCH:
            i += 1
        if i == len(blocks):
            raise SystemExit(f"no stats block matches step {st['step']} ({cycles} cycles)")
        out.append(blocks[i])
        i += 1
    return out


def breakdown(records_path, stats_path, trace_path=None):
    meta, steps = load_records(records_path)
    matched = match_blocks(steps, load_stats(stats_path))
    npu = npu_view(trace_path) if trace_path else None
    out_steps = []
    for st, stats in zip(steps, matched):
        tl = Timeline(stats, st)
        rows = node_intervals(st)
        cycles = st["end"][0] - st["start"][0]
        gem5_cycles = block_cycles(stats)
        for r in rows:
            r["us"] = r["cycles"] * tl.cycle_us
            if npu:
                r.update(npu_in(npu, tl.us(r["c0"]), tl.us(r["c1"])))
        out_steps.append({
            "step": st["step"],
            "phase": "prefill" if st["step"] == 0 else "decode",
            "token": st["token"],
            "us": cycles * tl.cycle_us,
            "cycles": cycles,
            "insts": st["end"][1] - st["start"][1],
            "gemmini_commands": stat(stats, "gemmini.commands"),
            "model_faults": stat(stats, "gemmini.modelFaults"),
            "block_cycles": gem5_cycles,
            "record_vs_block": cycles / gem5_cycles - 1 if gem5_cycles else 0.0,
            "nodes": rows,
        })
    result = {"meta": meta, "steps": out_steps, "has_trace": bool(npu)}
    if npu and npu["generated"]:
        result["npu_tracks"] = npu_in(npu, 0, float("inf")).get("npu_tracks", {})
    return result


def aggregate(steps, key):
    """Sum per key over the given steps, divided by the step count."""
    acc = defaultdict(lambda: defaultdict(float))
    for st in steps:
        for r in st["nodes"]:
            a = acc[r[key] if r[key] is not None else "-"]
            a["us"] += r["us"]
            a["insts"] += r["insts"]
            a["cycles"] += r["cycles"]
            a["nodes"] += 1
            a["npu_busy_us"] += r.get("npu_busy_us", 0.0)
            a["parked_us"] += sum(r.get("waits_us", {}).values())
            for unit in UNITS:
                a[f"{unit}_us"] += r.get(unit, {}).get("us", 0.0)
                a[f"{unit}_commands"] += r.get(unit, {}).get("commands", 0)
            for count in COUNT_KEYS:
                a[count] += r.get(count, 0)
            for op in DMA_OPS:
                a[f"{op}_bytes"] += r.get(op, {}).get("bytes", 0)
                a[f"{op}_requests"] += r.get(op, {}).get("requests", 0)
    n = max(len(steps), 1)
    return {k: {f: v / n for f, v in a.items()} for k, a in acc.items()}


TRACE_COLUMNS = ("NPU busy us", "mvin us (n)", "execute us (n)", "mvout us (n)",
                 "DMA rd KB", "DMA wr KB", "core parked us")


def table(title, rows, total_us, has_trace, limit=None):
    head = "| name | us | % | M insts | IPC | nodes |" + "".join(f" {c} |" for c in TRACE_COLUMNS * has_trace)
    lines = ["", f"## {title}", "", head, "|" + "---|" * (6 + len(TRACE_COLUMNS) * has_trace)]
    items = sorted(rows.items(), key=lambda kv: -kv[1]["us"])[:limit]
    for name, a in items:
        ipc = a["insts"] / a["cycles"] if a["cycles"] else 0.0
        line = (f"| {name} | {a['us']:.1f} | {100 * a['us'] / total_us if total_us else 0:.1f} | "
                f"{a['insts'] / 1e6:.3f} | {ipc:.2f} | {a['nodes']:.0f} |")
        if has_trace:
            units = "".join(f" {a[f'{u}_us']:.1f} ({a[f'{u}_commands']:.0f}) |" for u in UNITS)
            line += (f" {a['npu_busy_us']:.1f} |{units} {a['DMA_READ_bytes'] / 1024:.1f} |"
                     f" {a['DMA_WRITE_bytes'] / 1024:.1f} | {a['parked_us']:.1f} |")
        lines.append(line)
    return lines


def markdown(r):
    steps = r["steps"]
    lines = ["# llama.cpp end-to-end breakdown", "",
             "| step | phase | token | ms | M insts | IPC | Gemmini cmds | records vs gem5 |",
             "|---|---|---|---|---|---|---|---|"]
    for s in steps:
        tok = s["token"][1] if s["token"] else ""
        lines.append(f"| {s['step']} | {s['phase']} | `{tok}` | {s['us'] / 1e3:.3f} | {s['insts'] / 1e6:.2f} | "
                     f"{s['insts'] / s['cycles'] if s['cycles'] else 0:.2f} | {s['gemmini_commands']:.0f} | "
                     f"{100 * s['record_vs_block']:+.2f}% |")
    faults = sum(s["model_faults"] for s in steps)
    lines += ["", f"Gemmini model faults in the ROI: {faults:.0f}"]
    prefill = [s for s in steps if s["phase"] == "prefill"]
    decode = [s for s in steps if s["phase"] == "decode"]
    if not any(s["nodes"][:-1] for s in steps):
        lines += ["", "No node records: run diollama-bench with --ops for the per-op breakdown."]
        return "\n".join(lines) + "\n"
    for label, group in (("prefill", prefill), ("decode (mean per token)", decode)):
        if not group:
            continue
        total = sum(s["us"] for s in group) / len(group)
        lines += table(f"Ops, {label}", aggregate(group, "op"), total, r["has_trace"])
        lines += table(f"Node kinds, {label}", aggregate(group, "kind"), total, r["has_trace"])
        lines += table(f"Layers, {label}", aggregate(group, "layer"), total, r["has_trace"])
    if decode:
        top = sorted(decode[0]["nodes"], key=lambda n: -n["us"])[:15]
        lines += ["", f"## Slowest nodes, step {decode[0]['step']}", "",
                  "| node | name | op | backend | shape | us |", "|---|---|---|---|---|---|"]
        lines += [f"| {n['node']} | {n['name']} | {n['op']} | {n['backend']} | {n['shape']} | {n['us']:.1f} |"
                  for n in top]
    return "\n".join(lines) + "\n"


HARDWARE_TRACKS = (
    ("npu", "NPU busy"), ("LOAD", "mvin"), ("EXECUTE", "execute"), ("STORE", "mvout"),
    ("DMA_READ", "DMA read"), ("DMA_WRITE", "DMA write"), ("waits", "core wait"),
)


def hardware_perfetto(timeline, origin_us, pid=9100):
    """A timeline's hardware lanes as Perfetto tracks (one per lane, busy intervals) plus a DMA
    bandwidth counter, at origin_us + the lanes' ROI-relative us: the summary a run keeps instead
    of the per-command Gemmini trace."""
    from studio_timeline import joined_rows, rebinned

    lanes = timeline.get("lanes", {})
    yield {"ph": "M", "name": "process_name", "pid": pid, "args": {"name": "Gemmini"}}
    extra = timeline.get("npu_tracks", {})
    for tid, (key, label) in enumerate((*HARDWARE_TRACKS, *((name, name) for name in extra)), start=1):
        if not lanes.get(key) and key not in extra:
            continue
        yield {"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": label}}
        for a, b in joined_rows(lanes[key], 1.0):
            yield {"ph": "X", "pid": pid, "tid": tid, "name": label, "ts": origin_us + a, "dur": b - a}
    fine = timeline.get("dma_bin_us", DMA_BIN_US)
    factor = max(1, round(10 / fine))
    width = fine * factor
    for i, size in rebinned(timeline.get("dma", []), factor):
        yield {"ph": "C", "pid": pid, "name": "DMA bytes per us", "ts": origin_us + i * width,
               "args": {"bytes": size / width}}


def perfetto(r, stats_path, timeline, out):
    """A step track, a ggml-op track and the timeline's hardware lanes (hardware_perfetto)."""
    events = []
    pid = 9000
    events += [{"ph": "M", "name": "process_name", "pid": pid, "args": {"name": "llama.cpp (ggml graph)"}},
               {"ph": "M", "name": "thread_name", "pid": pid, "tid": 1, "args": {"name": "steps"}},
               {"ph": "M", "name": "thread_name", "pid": pid, "tid": 2, "args": {"name": "ggml nodes"}}]
    _, steps = load_records(r["records_path"])
    for st, s, stats in zip(steps, r["steps"], match_blocks(steps, load_stats(stats_path))):
        tl = Timeline(stats, st)
        events.append({"ph": "X", "pid": pid, "tid": 1, "name": f"{s['phase']} {s['step']}",
                       "ts": tl.us(st["start"][0]), "dur": s["us"],
                       "args": {"token": s["token"][1] if s["token"] else ""}})
        for n in s["nodes"]:
            events.append({"ph": "X", "pid": pid, "tid": 2, "name": f"{n['op']} {n['name']}",
                           "ts": tl.us(n["c0"]), "dur": n["us"],
                           "args": {"kind": n["kind"], "layer": n["layer"], "backend": n["backend"],
                                    "shape": n["shape"], "insts": n["insts"]}})
    # The timeline is in us from the first step's start; the tracks above are absolute.
    origin = next((e["ts"] for e in events if e.get("tid") == 1 and e.get("ph") == "X"), 0.0)
    hardware = hardware_perfetto(timeline, origin - timeline["steps"][0][0] if timeline.get("steps") else origin)
    with Path(out).open("w") as stream:
        write_array(stream, chain(events, hardware))


DMA_BIN_US = 1.0
# Function-trace stages: a call of a root symbol (mangled) and everything it calls, until the
# function that called it runs again. Activation quantization covers every algorithm
# (tensor, token, block, ExSIA, stripe), which all enter through quantize_activation.
STAGES = {"quantize": re.compile(r"6quants19quantize_activation")}
STAGE_TOP = 4


def short_name(symbol):
    """A mangled C++ name as its scopes (_ZN4ggml3npu5quantE... -> ggml::npu::quant), else as is."""
    m = re.match(r"_ZN?K?(\d.*)", symbol)
    if not m:
        return symbol
    rest, parts = m.group(1), []
    while rest and rest[0].isdigit():
        size = re.match(r"\d+", rest).group()
        start = len(size)
        parts.append(rest[start:start + int(size)])
        rest = rest[start + int(size):]
    return "::".join(parts) or symbol


def function_stages(ftrace_path, stages=STAGES):
    """Calls of each stage's root function in a gem5 function trace (ftrace.<cpu>, one
    'tick: symbol (ticks)' line per change of function at commit), in us like the trace: per
    stage [start, end, [[function, us], ...]] with the STAGE_TOP functions it spent most in."""
    out = {name: [] for name in stages}
    open_stage, caller, start, spent = None, None, 0.0, defaultdict(float)
    previous, previous_us = None, 0.0
    with open(ftrace_path) as lines:
        for line in lines:
            tick, sep, rest = line.partition(": ")
            if not sep or not tick.strip().isdigit():
                continue
            us, symbol = int(tick) / 1e6, rest.rsplit(" (", 1)[0].strip()
            if open_stage and previous is not None:
                spent[previous] += us - previous_us
            if open_stage and symbol == caller:
                top = sorted(spent.items(), key=lambda kv: -kv[1])[:STAGE_TOP]
                out[open_stage].append([start, us, [[short_name(s), round(t, 3)] for s, t in top]])
                open_stage = None
            if not open_stage:
                for name, root in stages.items():
                    if root.search(symbol):
                        open_stage, caller, start, spent = name, previous, us, defaultdict(float)
                        break
            previous, previous_us = symbol, us
    return out


def _layer_label(node):
    if node["layer"] is not None:
        return f'L{node["layer"]}'
    if node["kind"] == "result_output":
        return "LM head"
    return "sample" if node["op"] == "SAMPLE" else None


def hardware_lanes(view, origin, cpu):
    """Shared trace projection: ROI-relative hardware intervals, commands per interval and DMA bandwidth bins."""
    def rel(spans):
        return compact("dd", ([round(a - origin, 3), round(b - origin, 3)] for a, b in spans))

    def bins(sizes):
        return [[i, round(v)] for i, v in sorted(sizes.items()) if v >= 0.5]

    def commands(lane):
        # A command starts in the interval its own is joined into, so each interval has those from its start on.
        starts = lane["starts"]
        firsts = (bisect_left(starts, a) for a, _ in lane["busy"])
        counts = (b - a for a, b in pairwise(chain(firsts, [len(starts)])))
        return array("Q", counts) if isinstance(lane["busy"], Columns) else list(counts)

    lanes: dict[str, list | Columns] = {"cpu": union(cpu)}
    if not view:
        return {"lanes": lanes, "dma_bin_us": DMA_BIN_US, "dma": []}
    lanes["npu"] = rel(view["busy"])
    for name in UNITS + DMA_OPS:
        lanes[name] = rel(view[name]["busy"])
    generated = view.get("generated", {})
    for name, lane in generated.items():
        lanes[name] = rel(lane["busy"])
    lanes["waits"] = rel(union_sorted(merge(*view["waits"].values(), key=lambda row: row[0])))
    dma, written = defaultdict(float), defaultdict(float)
    for op in DMA_OPS:
        ways = (dma, written) if op == "DMA_WRITE" else (dma,)
        for s, e, size, _ in view[op]["spans"]:
            s, e = s - origin, e - origin
            first, last = int(s // DMA_BIN_US), int(e // DMA_BIN_US)
            for i in range(first, last + 1):
                part = min(e, (i + 1) * DMA_BIN_US) - max(s, i * DMA_BIN_US)
                for way in ways:
                    way[i] += size * (part / (e - s) if e > s else 1.0)
    return {
        "lanes": lanes, "dma_bin_us": DMA_BIN_US, "dma": bins(dma), "dma_write": bins(written),
        "lane_commands": {**{name: commands(view[name]) for name in UNITS},
                          **{name: commands(lane) for name, lane in generated.items()}},
        **({"npu_tracks": {name: lane["track"] for name, lane in generated.items()}} if generated else {}),
    }


def timeline(r, stats_path, trace_path, ftrace_path=None):
    """What ran when over the ROI, in us from its start, for a timeline view.

    steps and layers are [start, end, label]; a layer runs until the next one
    starts (nodes between layers, such as the input embedding, join the one
    before, or "input"). nodes are [start, end, kind, name, npu_busy_us].
    lanes are disjoint [start, end] intervals: cpu (nodes the NPU did no
    work in), npu (any Gemmini unit or DMA busy), each unit, each DMA
    direction and core waits. dma holds [bin, bytes] for the nonzero
    DMA_BIN_US bins, each command's bytes spread evenly over its span, and
    dma_write the part of those bytes the NPU wrote: the rest of a bin it
    read. A unit's lane is the union of its commands' intervals, which does
    not say how many they were: lane_commands holds, per unit, the commands
    that started in each interval of its lane, in the lane's order. With a
    gem5 function trace, stages holds function_stages() per stage in the same us.
    """
    _, records = load_records(r["records_path"])
    clocks = [Timeline(stats, st) for st, stats in zip(records, match_blocks(records, load_stats(stats_path)))]
    origin = clocks[0].us(records[0]["start"][0])
    view = npu_view(trace_path) if trace_path else None

    def at(us):
        return round(us - origin, 3)

    steps, layers, nodes, cpu = [], [], [], []
    for st, s, tl in zip(records, r["steps"], clocks):
        steps.append([at(tl.us(st["start"][0])), at(tl.us(st["end"][0])), f'{s["phase"]} {s["step"]}'])
        for n in s["nodes"]:
            a, b = at(tl.us(n["c0"])), at(tl.us(n["c1"]))
            busy = round(n.get("npu_busy_us", 0.0), 3)
            nodes.append([a, b, n["kind"], n["name"], busy])
            if not busy:
                cpu.append((a, b))
            label = _layer_label(n)
            if layers and layers[-1][1] == a and label in (None, layers[-1][2]):
                layers[-1][1] = b
            else:
                layers.append([a, b, label or "input"])
    stages = {}
    if ftrace_path:
        stages = {name: [[at(a), at(b), top] for a, b, top in spans if b > origin]
                  for name, spans in function_stages(ftrace_path).items()}
    return {
        "has_trace": bool(view), "end": steps[-1][1], "steps": steps, "layers": layers, "nodes": nodes,
        **hardware_lanes(view, origin, cpu), "stages": stages,
    }


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outdir", type=Path)
    p.add_argument("--records", default="diollama_records.tsv")
    p.add_argument("--trace", default="")
    p.add_argument("--stats", default="stats.txt")
    p.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    p.add_argument("--perfetto", default="", help="write trace + ggml op tracks to this file")
    args = p.parse_args(argv)
    def resolve(name):
        path = Path(name)
        return path if path.is_absolute() else args.outdir / path

    records, stats = resolve(args.records), resolve(args.stats)
    trace = resolve(args.trace) if args.trace else trace_input(args.outdir)
    r = breakdown(records, stats, trace)
    r["records_path"] = str(records)
    if args.perfetto:
        perfetto(r, stats, timeline(r, stats, trace), args.perfetto)
    print(json.dumps(r, indent=1) if args.json else markdown(r), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
