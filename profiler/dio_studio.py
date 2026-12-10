"""Project DioLlama events and optional Gemmini trace into Studio's run artifacts."""

import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, pairwise
from pathlib import Path

import dio_events
import dio_report
import gguf_tokens
from analyze import load_stats, stat, union
from llama_breakdown import aggregate, hardware_lanes, hardware_perfetto, npu_in, npu_view
from npu_summary import trace_input
from studio_timeline import write_timeline

FORMAT = "diollama"
# The protocol's quantization family (docs/diollama-sdk.md): quant.scale, quant.weights, quant.activation, ...
QUANT_PREFIX = "quant."
# Host stage span families of the protocol; stage names are copied from the spans, never mapped.
STAGE_FAMILIES = ("quant", "npu")
SCHEMA_VERSION = 2
LAYER_END_UNKNOWN = "layer-end-unknown"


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
                "parent": stack[-1][0] if stack else None,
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


def _phase(step) -> str:
    return "prefill" if step == 0 else "decode"


def _stage_family(name: str) -> str | None:
    family, dot, _ = name.partition(".")
    return family if dot and family in STAGE_FAMILIES else None


def _ranges(bounds, steps, measured, part_spans):
    """The ROI cut at every step, measured-layer and hart-0 part edge: [(begin, end, step, layer, part)] in tick
    order. layer is the owning layer, None outside the measured layer windows, or UNKNOWN_LAYER from the begin
    of a step's last layer whose end is unknown; part is the innermost hart-0 `dio.part.*` span's name."""
    origin, stop = bounds
    windows = [(w["begin_tick"], w["end_tick"], w["step"]) for w in steps]
    layer_windows = sorted((m.begin, m.end if m.end_unknown else m.measured_end,
                            dio_events.UNKNOWN_LAYER if m.end_unknown else m.layer) for m in measured)
    edges = sorted({origin, stop, *(t for a, b, _ in windows + layer_windows for t in (a, b)),
                    *(t for p in part_spans for t in (p.begin, p.end))})
    out, si, li, pi, open_parts = [], 0, 0, 0, []
    for x, y in pairwise(e for e in edges if origin <= e <= stop):
        while si < len(windows) and windows[si][1] <= x:
            si += 1
        while li < len(layer_windows) and layer_windows[li][1] <= x:
            li += 1
        while pi < len(part_spans) and part_spans[pi].begin <= x:
            open_parts.append(part_spans[pi])
            pi += 1
        open_parts = [p for p in open_parts if p.end > x]
        step = windows[si][2] if si < len(windows) and windows[si][0] <= x else None
        layer = layer_windows[li][2] if li < len(layer_windows) and layer_windows[li][0] <= x else None
        part = max(open_parts, key=lambda p: p.begin).name.removeprefix(dio_report.PART_PREFIX) if open_parts else None
        out.append((x, y, step, layer, part))
    return out


def _mean_counters(records, n):
    """Counter fields of a range's windows as means per step: a counter every window has, else unavailable."""
    values, unavailable = defaultdict(list), {}
    for record in records:
        unavailable.update(record.get("unavailable", {}))
        for name, by_hart in record.get("counters", {}).items():
            for hart, value in by_hart.items():
                values[(name, hart)].append(value)
    counters = {}
    for (name, hart), found in values.items():
        if len(found) == len(records) and name not in unavailable:
            counters.setdefault(name, {})[hart] = sum(found) / n
        else:
            unavailable.setdefault(name, "not-in-every-step")
    return {"counters": counters, **({"unavailable": unavailable} if unavailable else {})}


def _keyed(layer, **fields):
    """A row's range keys: a layer whose end is unknown has no layer and says why."""
    if layer == dio_events.UNKNOWN_LAYER:
        return {"layer": None, **fields, "reason": LAYER_END_UNKNOWN}
    return {"layer": layer, **fields}


def _structure(spans, result, measured, part_spans, view, cores, bounds, scale, node_span, has_ops):
    """Report schema 2's range fields: per phase, means per step of every (layer, part, node, op) row, node,
    measured layer, outside-layers and part window, with phase and E2E totals, per-instant time splits, active
    cores and host stage times. An occurrence crossing a layer or part edge is split there by time; its call
    counts where it begins. A value that cannot be measured is absent, never 0."""
    origin, stop = bounds
    steps = result["steps"]
    per_phase = Counter(_phase(w["step"]) for w in steps)
    ranges = _ranges(bounds, steps, measured, part_spans)
    starts = [r[0] for r in ranges]
    to_ticks = 1 / scale
    missing = [(a * to_ticks, b * to_ticks) for a, b, _ in view["trace_missing"]] if view is not None else []
    busy = dio_report._Intervals([(a * to_ticks, b * to_ticks) for a, b in view["busy"]] if view is not None else [])
    busy_ends = [b for _, b in busy.ranges]

    def pieces(a, b):
        """(range, lo, hi) of [a, b) cut at range edges; a zero-length occurrence is one empty piece."""
        if not ranges:
            return
        i = max(bisect_right(starts, a) - 1, 0)
        if a == b:
            yield ranges[i], a, a
            return
        while i < len(ranges) and ranges[i][0] < b:
            lo, hi = max(a, ranges[i][0]), min(b, ranges[i][1])
            if lo < hi:
                yield ranges[i], lo, hi
            i += 1

    def traced(segments):
        return view is not None and not any(a < hi and lo < b for a, b in missing for lo, hi in segments)

    def hardware(segments):
        """NPU busy, core wait, DMA bytes (by start) and MACs over the segments; None without a trace there."""
        if not traced(segments):
            return None
        out: dict[str, float] = dict.fromkeys(("npu_busy_us", "parked_us", "DMA_READ_bytes", "DMA_WRITE_bytes"), 0.0)
        macs = 0
        for lo, hi in segments:
            found = npu_in(view, lo * scale, hi * scale)
            out["npu_busy_us"] += found["npu_busy_us"]
            out["parked_us"] += sum(found["waits_us"].values())
            for op in ("DMA_READ", "DMA_WRITE"):
                out[f"{op}_bytes"] += found[op]["bytes"]
            macs = macs + found["macs"] if macs is not None and "macs" in found else None
        if macs is not None:
            out["macs"] = macs
        return out

    occurrences = []  # (span, node, op), every node occurrence of a step
    for span in spans.values():
        name = span["name"]
        if name.endswith(dio_events.TEAM_SUFFIX) or not node_span(span):
            continue
        if name.startswith(dio_report.NODE_PREFIX) and not span["nested_label"]:
            occurrences.append((span, name.removeprefix(dio_report.NODE_PREFIX), None))
        elif name.startswith("op."):
            op = name.removeprefix("op.")
            occurrences.append((span, span.get("label") or op, op))
        else:
            occurrences.append((span, name, None))
    ops = dio_report._Intervals([(s["begin"], s["end"]) for s, _, op in occurrences if op is not None])
    ops_busy = ops.intersect(busy)

    def split(segments, n):
        """Each instant of the (disjoint) segments once: NPU busy, else inside an op, else between ops."""
        if not traced(segments):
            return {"reasons": dict.fromkeys(("npu_busy_us", "host_ops_us", "between_ops_us"), "no-trace")}
        total = sum(b - a for a, b in segments)
        npu = sum(busy.measure(a, b) for a, b in segments)
        out = {"npu_busy_us": npu * scale / n}
        if not has_ops:
            return {**out, "reasons": dict.fromkeys(("host_ops_us", "between_ops_us"), "no-op-spans")}
        host = sum(ops.measure(a, b) - ops_busy.measure(a, b) for a, b in segments)
        return {**out, "host_ops_us": host * scale / n, "between_ops_us": (total - npu - host) * scale / n}

    # Stage spans: nested under an op on the same hart, else owned by the one op on any hart they overlap.
    by_line = {id(span): i for i, (span, _, op) in enumerate(occurrences) if op is not None}
    by_hart = defaultdict(list)
    for i, (span, _, op) in enumerate(occurrences):
        if op is not None:
            by_hart[span["hart"]].append((span["begin"], span["end"], i))
    reach = {}
    for hart, listed in by_hart.items():
        listed.sort()
        reach[hart] = ([a for a, _, _ in listed], list(accumulate((b for _, b, _ in listed), max)))
    stages, unattributed = defaultdict(list), Counter()
    for span in spans.values():
        family = _stage_family(span["name"])
        if family is None or span["name"].endswith(dio_events.TEAM_SUFFIX) or span["step"] is None:
            continue
        parent, owner, inner = span["parent"], None, False
        while parent is not None:
            above = spans[parent]
            if above["name"].startswith("op."):
                owner = by_line.get(id(above), -1)
                break
            inner |= _stage_family(above["name"]) is not None
            parent = above["parent"]
        if owner is None:
            found = []
            for hart, (begins, ends) in reach.items():
                j = bisect_left(begins, span["end"]) - 1
                while j >= 0 and ends[j] > span["begin"]:
                    a, b, i = by_hart[hart][j]
                    if b > span["begin"] and a < span["end"]:
                        found.append(i)
                    j -= 1
            owner = found[0] if len(found) == 1 else None
        if owner is not None and owner >= 0:
            stages[owner].append((span["begin"], span["end"], family, span["name"]))
        elif owner is None and not inner:
            unattributed[_phase(span["step"])] += span["end"] - span["begin"]

    def partition(owned, lo, hi):
        """Non-busy ticks of [lo, hi), each given to the innermost owned stage span covering it (ties: earliest
        begin); {(family, name): ticks}. Ticks no stage covers are the op's other time."""
        k = bisect_right(busy_ends, lo)
        edges = {lo, hi, *(t for a, b, *_ in owned for t in (a, b) if lo < t < hi)}
        while k < len(busy.ranges) and busy.ranges[k][0] < hi:
            edges.update(t for t in busy.ranges[k] if lo < t < hi)
            k += 1
        out = Counter()
        for x, y in pairwise(sorted(edges)):
            if busy.measure(x, y) > 0:
                continue
            covering = [s for s in owned if s[0] <= x and y <= s[1]]
            inner = [s for s in covering if not any(o != s and s[0] <= o[0] and o[1] <= s[1] for o in covering)]
            if inner:
                _, _, family, name = min(inner, key=lambda s: s[0])
                out[(family, name)] += y - x
        return out

    def stage_tree(times, n):
        tree = {}
        for (family, name), ticks in times.items():
            tree.setdefault(family, {})[name] = ticks * scale / n
        return tree

    rows, nodes = {}, {}
    for i, (span, node, op) in enumerate(occurrences):
        for (_, _, step, layer, part), lo, hi in pieces(span["begin"], span["end"]):
            if step is None:
                continue
            phase = _phase(step)
            row = rows.setdefault((phase, layer, part, node, op), {
                "us": 0, "calls": 0, "segments": [], "hw": Counter(), "traced": True,
                "partition": Counter(), "inclusive": Counter()})
            row["us"] += hi - lo
            row["calls"] += lo == span["begin"]
            row["segments"].append((lo, hi))
            found = hardware([(lo, hi)])
            if found is None:
                row["traced"] = False
            else:
                row["hw"].update(found)
                if op is not None:
                    row["partition"].update(partition(stages[i], lo, hi))
            for a, b, family, name in stages[i]:
                if min(b, hi) > max(a, lo):
                    row["inclusive"][(family, name)] += min(b, hi) - max(a, lo)
            entry = nodes.setdefault((phase, layer, part, node), {"calls": 0, "segments": []})
            entry["calls"] += lo == span["begin"]
            entry["segments"].append((lo, hi))

    first_state = min((lane[0][0] for lane in cores.values() if lane), default=None)
    running = {hart: dio_report._Intervals([(a, b) for a, b, state in lane if state == "run"])
               for hart, lane in cores.items()}
    unavailable = {}
    if view is None:
        unavailable["op_cores"] = "no-trace"
    elif first_state is None:
        unavailable["op_cores"] = "no-states"
    structure, op_cores, op_stages = defaultdict(list), defaultdict(list), defaultdict(list)
    for (phase, layer, part, node, op), row in rows.items():
        n = per_phase[phase]
        out = _keyed(layer, part=part, node=node, op=op, us=row["us"] * scale / n, calls=row["calls"] / n)
        if row["traced"]:
            hw = {key: value / n for key, value in row["hw"].items() if key != "macs"}
            out.update(cpu_us=out["us"] - hw["npu_busy_us"], **hw)
        else:
            out["trace"] = False
        structure[phase].append(out)
        keys = {key: out[key] for key in ("layer", "part", "node", "op", *(("reason",) if "reason" in out else ()))}
        if op is not None:
            if row["traced"]:
                times = stage_tree(row["partition"], n)
                other = out["cpu_us"] - sum(us for names in times.values() for us in names.values())
                op_stages[phase].append({**keys, "stages": times, "other_us": other})
            else:
                op_stages[phase].append({**keys, "stages": stage_tree(row["inclusive"], n), "trace": False})
        if "op_cores" in unavailable:
            continue
        covered = union([list(s) for s in row["segments"]])
        ticks = sum(b - a for a, b in covered)
        cores_row = {**keys, "us": ticks * scale / n}
        if not row["traced"]:
            cores_row["reason"] = "no-trace"
        elif covered and covered[0][0] < first_state:
            cores_row["reason"] = "no-states"
        elif ticks:
            cores_row["active_cores"] = sum(lane.measure(a, b) for lane in running.values()
                                            for a, b in covered) / ticks
        else:
            cores_row["reason"] = "no-time"
        op_cores[phase].append(cores_row)

    structure_nodes = defaultdict(list)
    for (phase, layer, part, node), entry in nodes.items():
        n = per_phase[phase]
        covered = [tuple(s) for s in union([list(s) for s in entry["segments"]])]
        structure_nodes[phase].append(_keyed(layer, part=part, node=node,
                                             us=sum(b - a for a, b in covered) * scale / n,
                                             calls=entry["calls"] / n, split=split(covered, n)))

    def window(segments, n, records):
        out = {"us": sum(b - a for a, b in segments) * scale / n}
        found = hardware(segments)
        if found is None:
            out["trace"] = False
        else:
            out.update({key: value / n for key, value in found.items()})
        return {**out, **({} if records is None else _mean_counters(records, n)), "split": split(segments, n)}

    # Measured layer windows, the outside-layers windows and part windows of every step, from the counter
    # protocol's windows (dio_report), so time, busy and counters cover the same ticks.
    layer_windows, part_windows = defaultdict(lambda: ([], [])), defaultdict(lambda: ([], []))
    unknown = set()
    for w in steps:
        phase = _phase(w["step"])
        for row in w["layers"]:
            if "reason" in row:
                unknown.add((phase, row["layer"]))
            segments, records = layer_windows[(phase, row["layer"])]
            if "reason" not in row:
                segments.append((row["measured_begin_tick"], row["measured_end_tick"]))
                records.append(row)
        outside = w.get("outside_layers")
        if outside is not None:
            if "reason" in outside:
                unknown.add((phase, None))
            segments, records = layer_windows[(phase, None)]
            if "reason" not in outside:
                segments.extend(tuple(s) for s in outside["segments"])
                records.append(outside)
        for row in w["parts"]:
            layer = dio_events.UNKNOWN_LAYER if row.get("reason") == LAYER_END_UNKNOWN else row["layer"]
            segments, records = part_windows[(phase, layer, row["part"])]
            segments.append((row["begin_tick"], row["end_tick"]))
            records.append(row)
    structure_layers, structure_parts = defaultdict(list), defaultdict(list)
    for (phase, layer), (segments, records) in layer_windows.items():
        if (phase, layer) in unknown:
            structure_layers[phase].append({"layer": layer, "reason": LAYER_END_UNKNOWN})
        else:
            structure_layers[phase].append({"layer": layer, **window(segments, per_phase[phase], records)})
    for (phase, layer, part), (segments, records) in part_windows.items():
        structure_parts[phase].append(_keyed(layer, part=part, **window(segments, per_phase[phase], records)))

    totals = {}
    for phase, n in per_phase.items():
        segments = [(w["begin_tick"], w["end_tick"]) for w in steps if _phase(w["step"]) == phase]
        totals[phase] = {**window(segments, 1, None), "tokens": n, "steps": n}
    out = {
        "structure": dict(structure), "structure_nodes": dict(structure_nodes),
        "structure_layers": dict(structure_layers), "structure_parts": dict(structure_parts),
        "layer_count": max((len(w["layers"]) for w in steps), default=0),
        "totals": totals, "totals_e2e": {**window([(origin, stop)], 1, None), "tokens": len(steps)},
        "op_stages": dict(op_stages),
        "stages_unattributed_us": {phase: ticks * scale / per_phase[phase] for phase, ticks in unattributed.items()},
    }
    if "op_cores" not in unavailable:
        out["op_cores"] = dict(op_cores)
    if unavailable:
        out["unavailable"] = unavailable
    return out


def build(rows: list[dio_events.Row], simout: str, prefix: str, trace: Path | None = None,
          ticks_per_second: int = 10**12, run_hardware: dict | None = None):
    """Return (report, timeline), preserving Studio's legacy display fields where measurable. `run_hardware` is
    the run request's hardware section, carried into the report as the run's geometry."""
    problems = dio_events.validate([row for row in rows if row.kind != "layer" or row.hart == 0])
    if problems:
        raise dio_events.FormatError(problems[0])
    if not rows or rows[-1].kind != "roi_end" or sum(row.kind == "roi_begin" for row in rows) != 1:
        raise dio_events.FormatError("Expected one complete llama ROI in the event file.")
    logical_spans, _, layers = dio_events.intervals([row for row in rows if row.kind != "layer" or row.hart == 0])
    part_spans = sorted((s for s in logical_spans if s.hart == 0 and s.step is not None
                         and s.name.startswith(dio_report.PART_PREFIX)), key=lambda s: (s.begin, s.end))
    measured, owners = dio_events.measured_layers(part_spans, layers)
    owner_of = {(s.name, s.begin, s.end): owner for s, owner in zip(part_spans, owners)}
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
                # The shared layer ownership rule; where a layer's end is unknown the timeline keeps the layer
                # current at the part's begin, as its layer row extends to the next marker.
                owner = owner_of[(name, begin, end)]
                parts.append([a, b, name.removeprefix(dio_report.PART_PREFIX),
                              span["layer"] if owner == dio_events.UNKNOWN_LAYER else owner])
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
        **result, **common, "schema_version": SCHEMA_VERSION, "meta": {}, "steps": steps, "tables": tables,
        "table_basis": "op_spans" if has_ops else "top_level_spans",
        "slowest": [{k: node.get(k) for k in
                     ("node", "name", "op", "kind", "layer", "shape", "us", "npu_busy_us", "label")} for node in slowest],
        "text": _printed_text(simout, prefix),
        **({"hardware": run_hardware} if run_hardware is not None else {}),
        **_structure(spans, result, measured, part_spans, view, cores, (origin, stop), scale, node_span, has_ops),
    }
    # A layer ends with its last repeating part when it also holds a part that does not repeat in that step (e.g.
    # the output head), else at the next marker (dio_events.measured_layers).
    layer_rows = [[at(m.begin), at(m.measured_end), f"L{m.layer}"] for m in measured]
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
    # summary.json does not exist yet when the report runs; the request carries the run's hardware.
    request = run / "request.json"
    hardware = json.loads(request.read_text()).get("hardware") if request.is_file() else None
    report, timeline = build(dio_events.parse(dio_events.event_path(run)),
                             simout.read_text(errors="replace") if simout.is_file() else "",
                             prefix, trace_input(run), freq, hardware)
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
