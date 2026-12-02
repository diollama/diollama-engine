"""Project DioLlama events and optional Gemmini trace into Studio's run artifacts."""

import json
from collections import defaultdict
from pathlib import Path

import dio_events
import dio_report
from analyze import load_stats, stat
from llama_breakdown import aggregate, hardware_lanes, hardware_perfetto, npu_in, npu_view
from npu_summary import trace_input

EVENTS = "diollama-events.tsv"
FORMAT = "diollama"


def _annotations(rows):
    """Closed spans in begin order, with exact per-hart depth and ancestry (including tick ties)."""
    stacks = defaultdict(list)
    spans = {}
    step = layer = None
    tokens = {}
    # Dict insertion order follows span_begin rows, independent of the order in which they close.
    for row in rows:
        if row.kind == "step":
            step, layer = row.value, None
        elif row.kind == "layer" and row.hart == 0:
            layer = row.value
        elif row.kind == "metric" and row.name == dio_report.TOKEN_ID and step is not None:
            tokens[step] = [row.value, None]
        elif row.kind == "span_begin":
            stack = stacks[row.hart]
            spans[row.line] = {
                "name": row.name, "hart": row.hart, "begin": row.tick, "depth": len(stack),
                "step": step, "layer": layer, "quant": stack[-1][1] if stack else None,
            }
            quant = row.line if row.name == "quant.activation" else spans[row.line]["quant"]
            stack.append((row.line, quant))
        elif row.kind == "span_end":
            begin, _ = stacks[row.hart].pop()
            spans[begin]["end"] = row.tick
    return spans, tokens


def _printed_text(simout: str, prefix: str) -> str:
    """The bench prints prompt + continuation as one stdout record, never token pieces."""
    if not prefix:
        return ""
    at = simout.rfind("\n" + prefix)
    if at < 0 and not simout.startswith(prefix):
        return ""
    # Generated text can contain newlines. The final segment prints it before gem5's exit line.
    return simout[at + 1:].split("\nExiting @ tick ", 1)[0].removesuffix("\n")


def build(rows: list[dio_events.Row], simout: str, prefix: str, trace: Path | None = None,
          ticks_per_second: int = 10**12):
    """Return (report, timeline), preserving Studio's legacy display fields where measurable."""
    problems = dio_events.validate([row for row in rows if row.kind != "layer" or row.hart == 0])
    if problems:
        raise dio_events.FormatError(problems[0])
    if not rows or rows[-1].kind != "roi_end" or sum(row.kind == "roi_begin" for row in rows) != 1:
        raise dio_events.FormatError("Expected one complete llama ROI in diollama-events.tsv.")
    result = dio_report.report(rows, ticks_per_second)
    _, _, layers = dio_events.intervals([row for row in rows if row.kind in ("step", "layer", "roi_end")
                                        and (row.kind != "layer" or row.hart == 0)])
    origin = result["roi"]["begin"]
    scale = 1e6 / ticks_per_second
    view = npu_view(trace) if trace is not None else None
    spans, tokens = _annotations(rows)

    def at(tick: int) -> float:
        return round((tick - origin) * scale, 3)

    generic, quantize, cpu, boxes = [], {}, [], []
    by_step = defaultdict(list)
    has_ops = any(s["name"].startswith("op.") for s in spans.values())
    for index, span in spans.items():
        name, hart, depth = span["name"], span["hart"], span["depth"]
        begin, end = span["begin"], span["end"]
        a, b = at(begin), at(end)
        us = (end - begin) * scale
        generic.append({"name": name, "hart": hart, "depth": depth, "begin_us": a, "end_us": b})
        if name == "quant.activation":
            quantize[index] = [a, b, []]
        elif name.startswith("quant.exsia.") and span["quant"] in quantize:
            quantize[span["quant"]][2].append([name, us, a, b])

        if span["step"] is None or not (name.startswith("op.") if has_ops else depth == 0):
            continue
        op = name.removeprefix("op.") if has_ops else name
        hardware = npu_in(view, begin * scale, end * scale) if view else {}
        node = {"node": index, "name": name, "kind": name, "op": op, "layer": span["layer"], "shape": None,
                "us": us, "insts": 0, "cycles": 0, **hardware}
        by_step[span["step"]].append(node)
        # Old UI has a single, non-overlapping node/CPU strip. Generic spans retain all harts and depths.
        if hart == 0 and (not boxes or a >= boxes[-1][1]):
            busy = hardware.get("npu_busy_us", 0.0)
            boxes.append([a, b, name, name, round(busy, 3)])
            if not busy and name != "quant.activation":
                cpu.append((a, b))

    steps, phase_steps, windows = [], defaultdict(list), []
    for step in result["steps"]:
        index = step["step"]
        phase = "prefill" if index == 0 else "decode"
        counters = step["counters"]
        nodes = by_step[index]
        steps.append({
            **step, "phase": phase, "token": tokens.get(index), "nodes": len(nodes),
            "cycles": counters.get("dio.counter.cycles", {}).get(0),
            "insts": counters.get("dio.counter.insts", {}).get(0),
            "gemmini_commands": counters.get("dio.counter.gemmini_commands", {}).get(0),
            "record_vs_block": None,
        })
        phase_steps[phase].append({"nodes": nodes})
        windows.append([at(step["begin_tick"]), at(step["end_tick"]), f"{phase} {index}"])
    tables = {phase: {key: aggregate(group, key) for key in ("op", "kind", "layer")}
              for phase, group in phase_steps.items()}
    # Legacy display columns are means per step. Add exact total count and inclusive time.
    for phase, groups in tables.items():
        for rows_by_name in groups.values():
            for key, row in rows_by_name.items():
                n = len(phase_steps[phase])
                rows_by_name[key] = {
                    **row, "count": round(row["nodes"] * n), "total_us": row["us"] * n,
                }
    decode = phase_steps.get("decode")
    slowest = sorted(decode[0]["nodes"], key=lambda node: -node["us"])[:15] if decode else []
    for stage in quantize.values():
        stage[2].sort(key=lambda child: -child[1])

    common = {"format": FORMAT, "schema_version": 1, "has_trace": view is not None, "metrics": result["metrics"]}
    report = {
        **result, **common, "meta": {}, "steps": steps, "tables": tables,
        "table_basis": "op_spans" if has_ops else "top_level_spans",
        "slowest": [{k: node.get(k) for k in ("node", "name", "op", "kind", "layer", "shape", "us", "npu_busy_us")}
                    for node in slowest],
        "text": _printed_text(simout, prefix),
    }
    timeline = {
        **common, **hardware_lanes(view, origin * scale, cpu),
        "end": at(result["roi"]["end"]), "steps": windows,
        "layers": [[at(w.begin), at(w.end), f"L{w.layer}"] for w in layers],
        "nodes": boxes, "stages": {"quantize": list(quantize.values())}, "spans": generic,
    }
    return report, timeline


def write_reports(run: Path, prefix: str) -> None:
    """Write Studio's JSON files; Perfetto uses the same clock as the merged hardware trace."""
    stats, simout = (run / name for name in ("stats.txt", "simout.txt"))
    freq = stat(load_stats(stats)[0], "simFreq") if stats.is_file() else 0.0
    freq = int(freq) or 10**12
    report, timeline = build(dio_events.parse(run / EVENTS),
                             simout.read_text(errors="replace") if simout.is_file() else "",
                             prefix, trace_input(run), freq)
    origin = report["roi"]["begin"] * (1e6 / freq)
    events = hardware_perfetto(timeline, origin)
    pid = 9000
    names = {0: "steps", **{s["hart"] + 1: f'hart {s["hart"]}' for s in timeline["spans"]}}
    events += [{"ph": "M", "name": "process_name", "pid": pid, "args": {"name": "DioLlama"}}]
    events += [{"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": name}}
               for tid, name in names.items()]
    for begin, end, name in timeline["steps"]:
        events.append({"ph": "X", "pid": pid, "tid": 0, "ts": origin + begin, "dur": end - begin, "name": name})
    for span in timeline["spans"]:
        events.append({"ph": "X", "pid": pid, "tid": span["hart"] + 1, "name": span["name"],
                       "ts": origin + span["begin_us"], "dur": span["end_us"] - span["begin_us"]})
    for filename, content in (("timeline.json", timeline), ("perfetto.json", events), ("report.json", report)):
        (run / filename).write_text(json.dumps(content, separators=(",", ":")) + "\n")
