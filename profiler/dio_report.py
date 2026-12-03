"""Report on a DioLlama event file (docs/diollama-sdk.md sections 3, 5 and 10 row 8).

    dio_report.py EVENTS [--json OUT] [--ticks-per-second N]

report(rows) turns parsed rows (dio_events.parse) into a dict: the ROI, TTFT and TPOT from the
`llama.token` marks, the token ids, one entry per decode step (layer windows, counter deltas, top-level span
totals), spans aggregated by name (inclusive and self time) and metric statistics. Times are in microseconds.
"""

import argparse
import itertools
import json
import sys

import dio_events

TOKEN_MARK = "llama.token"
TOKEN_ID = "llama.token_id"
PART_PREFIX = "dio.part."
NODE_PREFIX = "dio.node."


def report(rows, ticks_per_second=10**12, *, cores: dict[str, list[dio_events.CoreInterval]] | None = None):
    us = 1e6 / ticks_per_second
    layer_rows = [r for r in rows if r.kind != "layer" or r.hart == 0]
    spans, steps, layers = dio_events.intervals(layer_rows)

    begin, end = dio_events.roi_bounds(rows)

    marks = [r.tick for r in rows if r.kind == "mark" and r.name == TOKEN_MARK]
    gaps = [b - a for a, b in itertools.pairwise(marks)]

    counters = {}
    for r in rows:
        if r.kind == "counter":
            counters.setdefault(r.tick, {})[(r.name, r.hart)] = r.value

    self_ticks, top_level = _span_times(spans)
    by_step = {}
    for (step, name), ticks in top_level.items():
        by_step.setdefault(step, {})[name] = ticks * us

    step_out = []
    for w in steps:
        deltas = {}
        for (name, hart), value in counters.get(w.end, {}).items():
            start = counters.get(w.begin, {}).get((name, hart))
            if start is not None:
                deltas.setdefault(name, {})[hart] = value - start
        step_out.append(
            {
                "step": w.step,
                "begin_tick": w.begin,
                "end_tick": w.end,
                "us": (w.end - w.begin) * us,
                "layers": [{"layer": x.layer, "us": (x.end - x.begin) * us} for x in layers if x.step == w.step],
                "counters": deltas,
                "spans": by_step.get(w.step, {}),
            }
        )

    agg = {}
    part_ticks = {}
    for s, own in zip(spans, self_ticks):
        a = agg.setdefault(s.name, {"count": 0, "total_us": 0.0, "self_us": 0.0, "harts": set()})
        a["count"] += 1
        a["total_us"] += (s.end - s.begin) * us
        a["self_us"] += own * us
        a["harts"].add(s.hart)
        if s.hart == 0 and s.step is not None and s.name.startswith(PART_PREFIX):
            parts = part_ticks.setdefault("prefill" if s.step == 0 else "decode", {})
            name = s.name.removeprefix(PART_PREFIX)
            parts[name] = parts.get(name, 0) + s.end - s.begin
    for a in agg.values():
        a["harts"] = sorted(a["harts"])

    metrics = {}
    for r in rows:
        if r.kind == "metric":
            m = metrics.setdefault(r.name, {"count": 0, "sum": 0, "min": r.value, "max": r.value})
            m["count"] += 1
            m["sum"] += r.value
            m["min"] = min(m["min"], r.value)
            m["max"] = max(m["max"], r.value)

    active, covered = {}, {}
    for window in dio_events.activity(rows):
        hart = window.hart
        active[hart] = active.get(hart, 0) + window.active_ticks
        covered[hart] = covered.get(hart, 0) + window.end - window.begin

    if cores is None:
        cores = dio_events.core_intervals(rows, (begin, end), {})
    state_pcts = {}
    for hart, lane in cores.items():
        ticks_by_state = dict.fromkeys(dio_events.CORE_STATES, 0)
        for a, b, state in lane:
            ticks_by_state[state] += b - a
        measured = sum(ticks_by_state.values())
        if measured:
            state_pcts[hart] = {f"{state}_pct": 100 * ticks / measured for state, ticks in ticks_by_state.items()}

    return {
        "roi": {"begin": begin, "end": end, "us": (end - begin) * us},
        "ttft_us": (marks[0] - begin) * us if marks else None,
        "tpot_us": sum(gaps) / len(gaps) * us if gaps else None,
        "tokens": [r.value for r in rows if r.kind == "metric" and r.name == TOKEN_ID],
        "steps": step_out,
        "spans": agg,
        "metrics": metrics,
        **({"part_totals_us": {phase: {name: ticks * us for name, ticks in parts.items()}
                               for phase, parts in part_ticks.items()}} if part_ticks else {}),
        **({"hart_busy_pct": {h: 100 * active[h] / ticks for h, ticks in covered.items()}} if covered else {}),
        **({"core_states": state_pcts} if state_pcts else {}),
    }


def _span_times(spans):
    """(self ticks per span, {(step, name): ticks} of top-level spans); a span's children are the spans
    nested directly inside it on its hart."""
    own = [s.end - s.begin for s in spans]
    top = {}
    by_hart = {}
    for i, s in enumerate(spans):
        by_hart.setdefault(s.hart, []).append(i)
    for idx in by_hart.values():
        idx.sort(key=lambda i: (spans[i].begin, -spans[i].end))
        stack = []
        for i in idx:
            s = spans[i]
            while stack and spans[stack[-1]].end <= s.begin and not (s.begin == s.end == spans[stack[-1]].end):
                stack.pop()
            if stack:
                own[stack[-1]] -= s.end - s.begin
            elif s.step is not None:
                key = (s.step, s.name)
                top[key] = top.get(key, 0) + s.end - s.begin
            stack.append(i)
    return own, top


def render(rep, top=10):
    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"

    out = [
        f"ROI: {rep['roi']['us']:.3f} us (ticks {rep['roi']['begin']}..{rep['roi']['end']})",
        f"TTFT: {fmt(rep['ttft_us'])} us",
        f"TPOT: {fmt(rep['tpot_us'])} us",
        f"tokens: {len(rep['tokens'])} {rep['tokens']}",
        "",
        "steps:",
    ]
    out += [f"  step {s['step']}: {s['us']:.3f} us" for s in rep["steps"]] or ["  none"]
    layer_us = {}
    for s in rep["steps"]:
        for x in s["layers"]:
            layer_us.setdefault(x["layer"], []).append(x["us"])
    if layer_us:
        out += ["", "layers (us):", "  layer  count      mean       max"]
        out += [
            f"  {n:5d}  {len(v):5d}  {sum(v) / len(v):8.3f}  {max(v):8.3f}" for n, v in sorted(layer_us.items())
        ]
    out += ["", f"top spans by self time (of {len(rep['spans'])}):", "  name  count  self_us  total_us  harts"]
    ranked = sorted(rep["spans"].items(), key=lambda kv: -kv[1]["self_us"])[:top]
    out += [
        f"  {n}  {a['count']}  {a['self_us']:.3f}  {a['total_us']:.3f}  {','.join(map(str, a['harts']))}"
        for n, a in ranked
    ] or ["  none"]
    out += ["", "metrics:", "  name  count  sum  min  max"]
    out += [f"  {n}  {m['count']}  {m['sum']}  {m['min']}  {m['max']}" for n, m in sorted(rep["metrics"].items())]
    if not rep["metrics"]:
        out.append("  none")
    if rep.get("hart_busy_pct"):
        out += ["", "hart busy (% of sampled time):"]
        out += [f"  hart {h}: {busy:.3f}%" for h, busy in sorted(rep["hart_busy_pct"].items())]
    return "\n".join(out)


def main(argv):
    ap = argparse.ArgumentParser(description="Report on a DioLlama event file")
    ap.add_argument("events")
    ap.add_argument("--json", metavar="OUT", help="also write the report as JSON")
    ap.add_argument("--ticks-per-second", type=int, default=10**12)
    args = ap.parse_args(argv)
    rep = report(dio_events.parse(args.events), args.ticks_per_second)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    print(render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
