#!/usr/bin/env python3
"""End-to-end breakdown of one socm-llama-bench run on SoCmulator.

    llama_breakdown.py <gem5 outdir> [--records socm_records.tsv]
                       [--trace trace.json] [--stats stats.txt]
                       [--json] [--perfetto OUT.json]

Inputs are the records file written by workloads/llama/socm_llama_bench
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
from bisect import bisect_left
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import UNIT_TRACKS, intersect, length, load_stats, load_trace, stat, union  # noqa: E402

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


UNITS = ("LOAD", "EXECUTE", "STORE")
DMA_OPS = ("DMA_READ", "DMA_WRITE")


def npu_view(trace_path):
    """Busy intervals and start times per Gemmini unit and DMA direction, waits per reason."""
    units, _, waits, dma = load_trace(trace_path)
    view = {"busy": union([span for name, sl in units.items() if name != "CONFIG" for span, _ in sl]
                          + [(s, e) for _, s, e, *_ in dma])}
    for unit in UNITS:
        slices = units.get(unit, [])
        view[unit] = {"busy": union([span for span, _ in slices]),
                      "starts": sorted(span[0] for span, _ in slices)}
    for op in DMA_OPS:
        spans = sorted((s, e, b, n) for name, s, e, b, n, _ in dma if name == op)
        view[op] = {"busy": union([(s, e) for s, e, _, _ in spans]),
                    "starts": [s for s, *_ in spans], "spans": spans}
    by_reason = defaultdict(list)
    for _, reason, span in waits:
        by_reason[reason].append(span)
    view["waits"] = {k: union(v) for k, v in by_reason.items()}
    view["commands"] = sorted(span[0] for name, sl in units.items() if name in UNIT_TRACKS for span, _ in sl)
    return view


def npu_in(view, lo, hi):
    """What the NPU did in [lo, hi): busy time, per-unit work, DMA traffic, core waits."""
    win = [[lo, hi]]
    out = {"npu_busy_us": length(intersect(view["busy"], win)),
           "waits_us": {k: length(intersect(v, win)) for k, v in view["waits"].items()},
           "gemmini_commands": count_in(view["commands"], lo, hi)}
    for unit in UNITS:
        out[unit] = {"us": length(intersect(view[unit]["busy"], win)),
                     "commands": count_in(view[unit]["starts"], lo, hi)}
    for op in DMA_OPS:
        d = view[op]
        first, last = bisect_left(d["starts"], lo), bisect_left(d["starts"], hi)
        out[op] = {"us": length(intersect(d["busy"], win)),
                   "bytes": sum(b for _, _, b, _ in d["spans"][first:last]),
                   "requests": sum(n for _, _, _, n in d["spans"][first:last])}
    out["dma_bytes"] = out["DMA_READ"]["bytes"] + out["DMA_WRITE"]["bytes"]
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
    return {"meta": meta, "steps": out_steps, "has_trace": bool(npu)}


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
        lines += ["", "No node records: run socm-llama-bench with --ops for the per-op breakdown."]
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


def perfetto(r, stats_path, trace_path, out):
    """The Gemmini trace (if any) plus a ggml-op track and a step track."""
    events = json.loads(Path(trace_path).read_text()) if trace_path else []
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
    Path(out).write_text(json.dumps(events))


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outdir", type=Path)
    p.add_argument("--records", default="socm_records.tsv")
    p.add_argument("--trace", default="")
    p.add_argument("--stats", default="stats.txt")
    p.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    p.add_argument("--perfetto", default="", help="write trace + ggml op tracks to this file")
    args = p.parse_args(argv)
    resolve = lambda name: Path(name) if Path(name).is_absolute() else args.outdir / name  # noqa: E731
    records, stats = resolve(args.records), resolve(args.stats)
    trace = resolve(args.trace) if args.trace else None
    r = breakdown(records, stats, trace)
    r["records_path"] = str(records)
    if args.perfetto:
        perfetto(r, stats, trace, args.perfetto)
    print(json.dumps(r, indent=1) if args.json else markdown(r), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
