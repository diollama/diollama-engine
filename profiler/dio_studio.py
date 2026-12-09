"""Project DioLlama events and optional Gemmini trace into Studio's run artifacts."""

import csv
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import dio_events
import dio_report
import gguf_tokens
from analyze import load_stats, stat
from llama_breakdown import aggregate, hardware_lanes, hardware_perfetto, npu_in, npu_view
from npu_summary import trace_input
from studio_timeline import write_timeline

FORMAT = "diollama"
# The protocol's quantization family (docs/diollama-sdk.md): quant.scale, quant.weights, quant.activation, ...
QUANT_PREFIX = "quant."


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
            parent = spans[stack[-1][0]] if stack else None
            nested_label = (row.name.startswith(dio_report.NODE_PREFIX)
                            and parent is not None and parent["name"].startswith("op."))
            if nested_label:
                parent["label"] = row.name.removeprefix(dio_report.NODE_PREFIX)
            spans[row.line] = {
                "name": row.name, "hart": row.hart, "begin": row.tick, "depth": len(stack),
                "step": step, "layer": layer, "quant": stack[-1][1] if stack else None,
                "nested_label": nested_label,
                "annotation_root": parent is None or parent["name"].startswith(dio_report.PART_PREFIX),
            }
            # A quant.* span outside another is one quantization call; those inside it are its stages.
            quant = spans[row.line]["quant"]
            if quant is None and row.name.startswith(QUANT_PREFIX):
                quant = row.line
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
        raise dio_events.FormatError("Expected one complete llama ROI in the event file.")
    _, _, layers = dio_events.intervals([row for row in rows if row.kind in ("step", "layer", "roi_end")
                                        and (row.kind != "layer" or row.hart == 0)])
    origin, stop = dio_events.roi_bounds(rows)
    scale = 1e6 / ticks_per_second
    view = npu_view(trace) if trace is not None else None
    waits = {
        hart: [(round(a / scale), round(b / scale)) for a, b in spans_us]
        for hart, spans_us in view["waits_by_hart"].items()
    } if view is not None else {}
    cores = dio_events.core_intervals(rows, (origin, stop), waits)
    result = dio_report.report(rows, ticks_per_second, cores=cores)
    spans, tokens = _annotations(rows)

    def at(tick: int) -> float:
        return round((tick - origin) * scale, 3)

    generic, quantize, cpu, boxes, parts = [], {}, [], [], []
    by_step = defaultdict(list)
    logical = [s for s in spans.values() if not s["name"].endswith(dio_events.TEAM_SUFFIX)]
    has_ops = any(s["name"].startswith("op.") for s in logical)

    def node_span(span) -> bool:
        standalone = span["name"].startswith(dio_report.NODE_PREFIX) and not span["nested_label"]
        return span["step"] is not None and (
            standalone or (span["name"].startswith("op.") if has_ops else span["annotation_root"]))

    # The node strip follows the hart that runs the graph: hart 0 usually, another hart when the
    # application keeps hart 0 for issuing accelerator commands.
    node_harts = Counter(s["hart"] for s in logical if node_span(s))
    node_hart = node_harts.most_common(1)[0][0] if node_harts else 0

    # A team copy inside the same-named span of its own hart (the thread that opened the region
    # also works in it) repeats what that span already shows.
    opened = defaultdict(list)
    for s in logical:
        opened[(s["hart"], s["name"])].append((s["begin"], s["end"]))
    for intervals in opened.values():
        intervals.sort()

    def repeated(span) -> bool:
        intervals = opened.get((span["hart"], span["name"].removesuffix(dio_events.TEAM_SUFFIX)), [])
        i = bisect_right(intervals, (span["begin"], float("inf"))) - 1
        return i >= 0 and span["end"] <= intervals[i][1]

    for index, span in spans.items():
        name, hart, depth = span["name"], span["hart"], span["depth"]
        begin, end = span["begin"], span["end"]
        a, b = at(begin), at(end)
        us = (end - begin) * scale
        if name.endswith(dio_events.TEAM_SUFFIX) and repeated(span):
            continue
        generic.append({"name": name.removesuffix(dio_events.TEAM_SUFFIX), "hart": hart,
                        "depth": depth, "begin_us": a, "end_us": b})
        if name.endswith(dio_events.TEAM_SUFFIX):
            continue
        if span["quant"] is None and name.startswith(QUANT_PREFIX):
            quantize[index] = [a, b, [], name]
        elif name.startswith(QUANT_PREFIX) and span["quant"] in quantize:
            quantize[span["quant"]][2].append([name, us, a, b])

        if name.startswith(dio_report.PART_PREFIX):
            if hart == 0 and span["step"] is not None:
                parts.append([a, b, name.removeprefix(dio_report.PART_PREFIX), span["layer"]])
            continue
        if not node_span(span):
            continue
        standalone = name.startswith(dio_report.NODE_PREFIX) and not span["nested_label"]
        label = name.removeprefix(dio_report.NODE_PREFIX) if standalone else span.get("label")
        op = name.removeprefix("op.")
        hardware = npu_in(view, begin * scale, end * scale) if view else {}
        node = {"node": index, "name": name, "kind": name, "op": op, "layer": span["layer"], "shape": None,
                "us": us, "insts": 0, "cycles": 0, "label": label, **hardware}
        by_step[span["step"]].append(node)
        # Old UI has a single, non-overlapping node/CPU strip. Generic spans retain all harts and depths.
        if hart == node_hart and (not boxes or a >= boxes[-1][1]):
            busy = hardware.get("npu_busy_us", 0.0)
            boxes.append([a, b, name, name, round(busy, 3), *([label] if label else [])])
            if not busy and not name.startswith(QUANT_PREFIX):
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
        "slowest": [{k: node.get(k) for k in
                     ("node", "name", "op", "kind", "layer", "shape", "us", "npu_busy_us", "label")} for node in slowest],
        "text": _printed_text(simout, prefix),
    }
    layer_rows = [[at(w.begin), at(w.end), f"L{w.layer}"] for w in layers]
    seen = defaultdict(set)
    for _, _, part, layer in parts:
        if layer is not None:
            seen[part].add(layer)
    repeated = {part for part, in_layers in seen.items() if len(in_layers) > 1}
    if repeated:
        # Where parts repeat layer after layer, those belong to their layer; a part that does not (e.g. a
        # step's output head) lies outside every layer, so a layer ends with its last repeating part.
        for row in parts:
            if row[2] not in repeated:
                row[3] = None
        for row in layer_rows:
            inside = [(part in repeated, b) for a, b, part, _ in parts if row[0] <= a < row[1]]
            ends = [b for own, b in inside if own]
            if ends and not all(own for own, _ in inside):
                row[1] = max(ends)
    timeline = {
        **common, **hardware_lanes(view, origin * scale, cpu),
        "end": (stop - origin) * scale if cores else at(stop), "steps": windows,
        "layers": layer_rows,
        "parts": parts,
        "nodes": boxes, "stages": {"quantize": list(quantize.values())}, "spans": generic,
    }
    harts = defaultdict(list)
    for window in dio_events.activity(rows):
        harts[str(window.hart)].append([
            (window.begin - origin) * scale, (window.end - origin) * scale,
            window.active_ticks / (window.end - window.begin),
        ])
    if harts:
        timeline["lanes"]["harts"] = dict(harts)
    if cores:
        timeline["lanes"]["cores"] = {
            hart: [[(a - origin) * scale, (b - origin) * scale, state] for a, b, state in lane]
            for hart, lane in cores.items()
        }
    return report, timeline


def add_text(report, model: Path | None, prefix: str, prompt: str) -> None:
    """Fill legacy-shaped step tokens; decoded text never depends on a dataset path label."""
    token_steps = [step for step in report["steps"] if step.get("token")]
    step_tokens = [list(step["token"]) for step in token_steps]
    if model is not None and step_tokens:
        decoded = gguf_tokens.pieces(model, [token[0] for token in step_tokens])
        for token, piece in zip(step_tokens, decoded, strict=True):
            if piece is not None:
                token[1] = piece
    for step, token in zip(token_steps, step_tokens, strict=True):
        step["token"] = token
    generated = "".join(token[1] or "" for token in step_tokens)
    if report.get("format") == FORMAT and not any(token[1] is not None for token in step_tokens):
        printed = report.get("text", "")
        generated = printed[len(prefix):] if prefix and printed.startswith(prefix) else ""
    report.update(prompt=prompt, generated=generated, text=prompt + generated)


def write_reports(run: Path, prefix: str, model: Path | None = None, prompt: str = "") -> None:
    """Write Studio's JSON files; Perfetto uses the same clock as the merged hardware trace."""
    stats, simout = (run / name for name in ("stats.txt", "simout.txt"))
    freq = stat(load_stats(stats)[0], "simFreq") if stats.is_file() else 0.0
    freq = int(freq) or 10**12
    report, timeline = build(dio_events.parse(dio_events.event_path(run)),
                             simout.read_text(errors="replace") if simout.is_file() else "",
                             prefix, trace_input(run), freq)
    add_text(report, model, prefix, prompt)
    origin = report["roi"]["begin"] * (1e6 / freq)
    events = hardware_perfetto(timeline, origin)
    provenance = run / "diollama-intervals.tsv"
    if (run / "sampling-status.json").is_file():
        report["sampling"] = json.loads((run / "sampling-status.json").read_text())
    if provenance.is_file():
        with provenance.open() as stream:
            windows = list(csv.DictReader(stream, delimiter="\t"))
        total = sum(int(w["end"]) - int(w["begin"]) for w in windows)
        detailed = sum(int(w["end"]) - int(w["begin"]) for w in windows if w["kind"] == "detailed")
        report["sampling"] = {"mode": "layer", "estimated": detailed < total,
                              "detailed_pct": 100 * detailed / total}
        timeline["sampling"] = [[(int(w[k]) - report["roi"]["begin"]) * 1e6 / freq for k in ("begin", "end")]
                                + [w["kind"], w["source"]] for w in windows]
        events.append({"ph": "M", "name": "thread_name", "pid": 9001, "tid": 0,
                       "args": {"name": "Layer sampling"}})
        events.extend({"ph": "X", "pid": 9001, "tid": 0, "ts": origin + a, "dur": b - a,
                       "name": kind, "args": {"source": source}} for a, b, kind, source in timeline["sampling"])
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
    if cores := timeline["lanes"].get("cores"):
        state_pid = 9200
        events.append({"ph": "M", "name": "process_name", "pid": state_pid, "args": {"name": "Core states"}})
        for hart, lane in cores.items():
            tid = int(hart)
            events.append({"ph": "M", "name": "thread_name", "pid": state_pid, "tid": tid,
                           "args": {"name": f"hart {hart}"}})
            events.extend({"ph": "X", "pid": state_pid, "tid": tid, "name": state, "ts": origin + a, "dur": b - a}
                          for a, b, state in lane)
    write_timeline(run, timeline)
    for filename, content in (("perfetto.json", events), ("report.json", report)):
        (run / filename).write_text(json.dumps(content, separators=(",", ":")) + "\n")
