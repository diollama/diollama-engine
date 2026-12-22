"""Project DioLlama events and optional Gemmini trace into Studio's run artifacts."""

import csv
import json
import shutil
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, chain, pairwise
from pathlib import Path

import dio_events
import dio_report
import gguf_tokens
import sram_energy
from analyze import length, load_stats, stat, union
from llama_breakdown import COUNT_KEYS, aggregate, hardware_lanes, hardware_perfetto, npu_in, npu_view
from npu_summary import trace_input
from npu_stream import write_array
from studio_timeline import write_timeline

FORMAT = "diollama"
# The protocol's quantization family (docs/diollama-sdk.md): quant.scale, quant.weights, quant.activation, ...
QUANT_PREFIX = "quant."
# Host stage span families of the protocol; stage names are copied from the spans, never mapped.
STAGE_FAMILIES = ("quant", "npu")
SCHEMA_VERSION = 2
LAYER_END_UNKNOWN = "layer-end-unknown"
NPU_PREFIX = "npu."
# Gap reasons (npu_summary) after which a tile posted there may have left no record at all.
RECORD_GAPS = frozenset({"shard-missing", "no-counts-metadata"})
# CommandRecords.result kernel rows: [ts, end, hart, posted, df, resadd, DMA read, DMA write, busy intervals,
# i, j, k, pad_i, pad_j, pad_k, c, c_stride, full_c, five counts, flag bits]; conv/work: [ts, end, hart, posted,
# five counts].
TS, HART, POSTED, DF, RESADD, READ, WRITE, BUSY = 0, 2, 3, 4, 5, 6, 7, 8
I, J, K, PAD_I, PAD_J, PAD_K, C, C_STRIDE, FULL_C = range(9, 18)
COUNTS, FLAGS = slice(18, 23), 23
UNFINISHED, FAULTED = 1, 2  # bits of the FLAGS column
# Why a GEMM call is incomplete, in precedence order.
INCOMPLETE_REASONS = ("partial-detail", "shard-missing", "no-counts-metadata", "unfinished", "faulted",
                      "ambiguous-tile")
# DRAMPower's rank energy advances only at refresh, dump or power-state change, so a window shorter than 64 nominal
# refresh intervals (tREFI 7.8 us, DDR3-1600) can read 0 while energy was consumed: its DRAM energy is not reported.
SHORT_WINDOW_US = 64 * 7.8
CACTI = Path("/opt/diollama/bin/cacti")
# SRAM row counters in llama_breakdown.COUNT_KEYS[1:] order, with the CACTI structure and per-row energy of each.
SRAM_COUNTERS = {f"dio.counter.gemmini_{unit}_{op}_rows": (unit, f"{op}_pj")
                 for unit in ("spad", "acc") for op in ("read", "write")}
NODE_ROWS = dict(zip(COUNT_KEYS[1:], SRAM_COUNTERS, strict=True))
# Why a node's SRAM energy is unavailable although its counts were recorded, in precedence order.
NODE_SRAM_REASONS = ("unfinished-command", "unattributed-access", "crosses-range")
ESTIMATED_KINDS = frozenset({"reused", "modeled"})
DONOR_MISMATCH = "donor-boundary-mismatch"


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


class _Submitters:
    """Outermost `npu.*` spans per hart (host submissions) and the post-time ownership rule of NPU commands."""

    def __init__(self, spans, has_ops):
        self.spans, self.has_ops = spans, has_ops
        lanes = defaultdict(list)
        for line, span in spans.items():
            if span["name"].startswith(NPU_PREFIX) and not span["name"].endswith(dio_events.TEAM_SUFFIX) \
                    and not self._above(line, lambda s: s["name"].startswith(NPU_PREFIX)):
                lanes[span["hart"]].append((span["begin"], span["end"], line))
        self.lanes = {hart: sorted(listed) for hart, listed in lanes.items()}
        self.begins = {hart: [a for a, _, _ in listed] for hart, listed in self.lanes.items()}

    def _above(self, line, match):
        parent = self.spans[line]["parent"]
        while parent is not None:
            if match(self.spans[parent]):
                return parent
            parent = self.spans[parent]["parent"]
        return None

    def context(self, line):
        """The enclosing `op.*` or standalone `dio.node.*` span on the submission's hart, else None."""
        return self._above(line, lambda s: s["name"].startswith("op.") or (
            s["name"].startswith(dio_report.NODE_PREFIX) and not s["nested_label"]))

    def at(self, hart, t):
        j = bisect_right(self.begins[hart], t) - 1
        if j >= 0:
            a, b, line = self.lanes[hart][j]
            if t < b or a == b == t:
                return line
        return None

    def owner(self, t, hart):
        """(owning submission or None, {hart: candidate}) for a command posted at tick t from `hart`: the posting
        hart's own candidate when it runs in an op or node; else, with op spans, the one other hart's candidate
        when exactly one other hart is inside an `npu.*` span and that span runs in an op or node; else, only without
        op spans, the posting hart's own candidate when no other hart is inside an `npu.*` span. Never chosen by
        duration."""
        cands = {h: line for h in self.lanes if (line := self.at(h, t)) is not None}
        own = cands.get(hart)
        if own is not None and self.context(own) is not None:
            return own, cands
        others = [line for h, line in cands.items() if h != hart]
        if len(others) == 1 and self.has_ops:
            return (others[0] if self.context(others[0]) is not None else None), cands
        if not others and own is not None and not self.has_ops:
            return own, cands
        return None, cands


def _rebuild(tiles, geometry):
    """(shape key, rebuilt) of one GEMM call from its LOOP_WS tiles in post order. M and N come from the output
    tiles' C offsets (rows of C are c_stride elements apart), K from the first k chain (it ends at the tile whose C
    is set). Without DIM, element sizes, a common C stride or an output tile the key is the first tile's blocks."""
    df = next((t[DF] for t in tiles if t[DF]), "")
    dim = geometry.get("dim")
    bits = (geometry.get("input_bits"), geometry.get("accumulator_bits"))
    out = [t for t in tiles if t[C]]
    strides = {t[C_STRIDE] for t in tiles}
    if not dim or None in bits or not out or len(strides) != 1 or not next(iter(strides)):
        first = tiles[0]
        return f"tiles:{first[I]}x{first[J]}x{first[K]}|{df}", False
    base = min(t[C] for t in out)
    m = n = 0
    for t in out:
        elem = bits[1 if t[FULL_C] else 0] // 8
        row, col = divmod(t[C] - base, t[C_STRIDE] * elem)
        m = max(m, row + t[I] * dim - t[PAD_I])
        n = max(n, col // elem + t[J] * dim - t[PAD_J])
    k = 0
    for t in tiles:
        k += t[K] * dim - t[PAD_K]
        if t[C]:
            break
    return f"{m}x{n}x{k}|{df}", True


def _inside(intervals, t):
    j = bisect_right(intervals.starts, t) - 1
    return j >= 0 and t < intervals.ranges[j][1]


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


class _Provenance:
    """The sampled run's interval roles (`diollama-intervals.tsv`): which ticks are estimated (reused or modeled
    windows) and how long each window lasted where it was measured (its source)."""

    def __init__(self, intervals):
        self.windows = sorted((w["begin"], w["end"], w["kind"], w.get("source_ticks")) for w in intervals or ())

    def estimated(self, segments) -> bool:
        return any(kind in ESTIMATED_KINDS and (max(a, lo) < min(b, hi) or lo <= a == b < hi)
                   for a, b in segments for lo, hi, kind, _ in self.windows)

    def source_ticks(self, segments) -> float:
        """Measured length of the segments: inside a window its source length share, elsewhere its own length."""
        total = 0.0
        for a, b in segments:
            total += b - a
            for lo, hi, _, source in self.windows:
                overlap = min(b, hi) - max(a, lo)
                if overlap > 0 and source is not None and hi > lo:
                    total += overlap * (source / (hi - lo) - 1)
        return total


class _Energy:
    """Memory energy of counter windows: DRAM = the rank energy counter deltas; NPU SRAM = the row counter deltas
    x CACTI per-row energy plus bank leakage x window time. A value that cannot be reported is absent and its
    family has a reason (`no-counters`, `partial-detail`, `counter-gap`, the counter's unavailable reason,
    `window-too-short` for DRAM, `missing-sram-counters` or a CACTI reason for SRAM)."""

    def __init__(self, windows, sram, scale, provenance):
        self.windows = windows
        keys = windows.keys
        self.dram_keys = [key for key in keys if dio_report.DRAM_ENERGY.fullmatch(key[0])]
        self.sram_keys = [key for key in keys if key[0] in SRAM_COUNTERS]
        self.coefficients, self.reason = sram
        self.scale, self.provenance = scale, provenance
        if self.coefficients is not None:
            self.leak_mw = sum(self.coefficients[unit]["banks"] * self.coefficients[unit]["leak_mw_per_bank"]
                               for unit in ("spad", "acc"))

    @staticmethod
    def _values(record, keys) -> tuple[dict, None] | tuple[None, str]:
        """({counter: value summed over harts}, None) of one window record, else (None, why)."""
        if not keys:
            return None, "no-counters"
        if record.get("counter_coverage", 1) < 1:
            return None, "partial-detail"
        values: dict = {}
        for name, hart in keys:
            if name in record.get("unavailable", {}):
                return None, record["unavailable"][name]
            value = record.get("counters", {}).get(name, {}).get(hart)
            if value is None:  # a negative pair (report counter_gaps)
                return None, "counter-gap"
            values[name] = values.get(name, 0) + value
        return values, None

    def dram(self, record, segments):
        if record.get("reasons", {}).get("dram") == dio_events.REASON_INCOMPLETE:
            return None, dio_events.REASON_INCOMPLETE
        values, why = self._values(record, self.dram_keys)
        if values is None:
            return None, why
        if self.provenance.source_ticks(segments) * self.scale < SHORT_WINDOW_US:
            return None, "window-too-short"
        return sum(values.values()), None

    def dynamic(self, rows: dict[str, int]) -> float:
        """pJ of SRAM row accesses, with all four counts from counters or trace."""
        return sum(rows[name] * self.coefficients[unit][field] for name, (unit, field) in SRAM_COUNTERS.items())

    def leakage(self, ticks) -> float:
        return self.leak_mw * ticks * self.scale * 1e3  # mW x us = 1e3 pJ

    def sram(self, record, segments):
        if record.get("reasons", {}).get("sram") == dio_events.REASON_INCOMPLETE:
            return None, dio_events.REASON_INCOMPLETE
        values, why = self._values(record, self.sram_keys)
        if values is None:
            return None, why
        if values.keys() != SRAM_COUNTERS.keys():
            return None, "missing-sram-counters"
        if self.coefficients is None:
            return None, self.reason
        return self.dynamic(values) + self.leakage(sum(b - a for a, b in segments)), None

    def window(self, items, n):
        """Energy fields of a range from its windows [(counter record, segments)], means per step."""
        out: dict = {"estimated": any(self.provenance.estimated(s) for _, s in items)}
        sums, reasons = {"dram": 0.0, "sram": 0.0}, {}
        for record, segments in items:
            for family, measure in (("dram", self.dram), ("sram", self.sram)):
                value, why = measure(record, segments)
                if value is None:
                    if family not in reasons or why == dio_events.REASON_INCOMPLETE:
                        reasons[family] = why
                else:
                    sums[family] += value
        out.update({f"{family}_pj": sums[family] / n for family in ("dram", "sram") if family not in reasons})
        if reasons:
            out["reasons"] = reasons
        else:
            out["total_pj"] = out["dram_pj"] + out["sram_pj"]
        return out


def _keyed(layer, **fields):
    """A row's range keys: a layer whose end is unknown has no layer and says why."""
    if layer == dio_events.UNKNOWN_LAYER:
        return {"layer": None, **fields, "reason": LAYER_END_UNKNOWN}
    return {"layer": layer, **fields}


def _structure(spans, result, measured, part_spans, view, cores, bounds, scale, node_span, has_ops, windows,
               geometry, energy):
    """Report schema 2's range fields: per phase, means per step of every (layer, part, node, op) row, node,
    measured layer, outside-layers and part window, with phase and E2E totals, per-instant time splits, active
    cores and host stage times, and the NPU kernels by GEMM call shape. An occurrence crossing a layer or part edge
    is split there by time; its call counts where it begins. A value that cannot be measured is absent, never 0.
    `windows` is the run's dio_report.CounterWindows: trace-derived values of a range need detailed time there
    and count only inside its detailed counter pairs. `energy` (_Energy) gives every range its memory energy:
    measured windows from their own counter deltas, nodes their trace-counted SRAM accesses and a time share of
    their part's DRAM energy. Every value says whether an estimated (sampled) window contributed."""
    provenance = energy.provenance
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

    counts_missing = [(a * to_ticks, b * to_ticks) for a, b, _ in view["counts_missing"]] if view is not None else []
    gaps = [(a * to_ticks, b * to_ticks, why) for a, b, why in (view["trace_missing"] + view["counts_missing"])
            if why in RECORD_GAPS] if view is not None else []
    contributing = windows.covered if windows.flagged else None

    def overlaps(ranges, segments):
        return any(a < hi and lo < b for a, b, *_ in ranges for lo, hi in segments)

    def traced(segments):
        return view is not None and not overlaps(missing, segments)

    def untraced(segments):
        """Why trace-derived values of the segments cannot be reported, else None."""
        if not traced(segments):
            return "no-trace"
        coverage = windows.coverage(segments) if contributing is not None else None
        return "partial-detail" if coverage is not None and coverage < 1 else None

    def counted(segments):
        """Whether the trace recorded command counts over the segments."""
        return view is not None and bool(view["counts_recorded"] or view["counts_missing"]) \
            and not overlaps(counts_missing, segments)

    def detailed(segments):
        """The parts of the segments inside contributing (detailed) counter pairs."""
        if contributing is None:
            return segments
        return [(max(a, lo), min(b, hi)) for lo, hi in segments for a, b in contributing.ranges
                if max(a, lo) < min(b, hi) or a <= lo == hi < b]

    def hardware(segments):
        """NPU busy, core wait and DMA bytes (by start) over the segments' detailed parts; None where not
        reportable (`untraced`)."""
        if untraced(segments):
            return None
        out: dict[str, float] = dict.fromkeys(("npu_busy_us", "parked_us", "DMA_READ_bytes", "DMA_WRITE_bytes"), 0.0)
        for lo, hi in detailed(segments):
            found = npu_in(view, lo * scale, hi * scale)
            out["npu_busy_us"] += found["npu_busy_us"]
            out["parked_us"] += sum(found["waits_us"].values())
            for op in ("DMA_READ", "DMA_WRITE"):
                out[f"{op}_bytes"] += found[op]["bytes"]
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

    def where(t, end=False):
        """The range holding tick t (with `end`, the one ending at t), else None."""
        if not ranges or not origin <= t <= stop:
            return None
        return ranges[max((bisect_left(starts, t) if end else bisect_right(starts, t)) - 1, 0)]

    # NPU commands belong to host code by post-time evidence, never by duration. A LOOP_WS tile belongs to the
    # submission (`_Submitters.owner`) and through it to the submission's node occurrence; any other command to
    # the innermost node occurrence active at its post time on its posting hart.
    submitters = _Submitters(spans, has_ops)
    occurrence_of = {id(span): i for i, (span, _, _) in enumerate(occurrences)}
    lanes = defaultdict(list)
    for i, (span, _, _) in enumerate(occurrences):
        lanes[span["hart"]].append((span["begin"], span["end"], span["depth"], i))
    lane_reach = {}
    for hart, listed in lanes.items():
        listed.sort()
        lane_reach[hart] = ([a for a, *_ in listed], list(accumulate((b for _, b, *_ in listed), max)))

    def active(hart, t):
        """The innermost node occurrence on `hart` holding tick t (its op chain), else None."""
        if hart not in lane_reach:
            return None
        begins, ends = lane_reach[hart]
        j, found = bisect_right(begins, t) - 1, None
        while j >= 0 and ends[j] > t:
            a, b, depth, i = lanes[hart][j]
            if a <= t < b and (found is None or depth > found[0]):
                found = depth, i
            j -= 1
        return None if found is None else found[1]

    def occurrence(line):
        while line is not None:
            if (i := occurrence_of.get(id(spans[line]))) is not None:
                return i
            line = spans[line]["parent"]
        return None

    def counts_of(row, at):
        return list(row[at]) if counted([(row[TS] * to_ticks,) * 2]) else None

    tiles, forced, incomplete = {}, set(), defaultdict(set)
    # owned: (occurrence or None, post tick, counts or None, effect ticks (ts, end) or None, unfinished)
    stray, owned = [], []

    def claim(t, hart):
        line, candidates = submitters.owner(t, hart)
        if line is None:
            stray.append(t)
            if len(candidates) > 1:  # its tile set can no longer be proved complete
                for other in candidates.values():
                    incomplete[other].add("ambiguous-tile")
        return line

    def posted(row):
        return (row[TS] if row[POSTED] is None else row[POSTED]) * to_ticks

    skipped = set()  # submissions with tiles outside contributing pairs
    if view is not None:
        for row in view["kernels"]:
            t = posted(row)
            if contributing is not None and not _inside(contributing, row[TS] * to_ticks):
                # Not counted, as for the counters (e.g. an atomic-side drain); its submission is partial when it
                # does not lie wholly in detailed time.
                skipped.add(submitters.owner(t, row[HART])[0])
                continue
            line = claim(t, row[HART])
            owned.append((None if line is None else occurrence(line), t, counts_of(row, COUNTS),
                          (row[TS] * to_ticks, row[1] * to_ticks), bool(row[FLAGS] & UNFINISHED)))
            if line is None:
                continue
            tiles.setdefault(line, []).append(row)
            if row[FLAGS] & UNFINISHED:
                incomplete[line].add("unfinished")
            if row[FLAGS] & FAULTED:
                incomplete[line].add("faulted")
            incomplete[line].update(why for a, b, why in gaps if a <= t < b)
        for holder in view["placeholders"]:
            if holder["kind"] == "kernel":
                t = (holder["ts"] if holder["posted"] is None else holder["posted"]) * to_ticks
                if (line := claim(t, holder["hart"])) is not None:
                    forced.add(line)
                    incomplete[line].add("unfinished")
                    owned.append((occurrence(line), t, None, None, True))
            else:  # an accepted standalone command cut before it retired
                t = (holder["ts"] if holder["posted"] is None else holder["posted"]) * to_ticks
                owned.append((active(holder["hart"], t), t, None, None, True))
        for row in chain(view["conv"], view["work"]):
            if contributing is None or _inside(contributing, row[TS] * to_ticks):
                t = posted(row)
                owned.append((active(row[HART], t), t, counts_of(row, slice(4, 9)),
                              (row[TS] * to_ticks, row[1] * to_ticks), False))
        for t, hart in view["posts"]:
            owned.append((active(hart, t * to_ticks), t * to_ticks, None, None, False))
        # A submission over a range without records may have posted tiles that left none.
        for listed in submitters.lanes.values():
            for a, b, line in listed:
                found = {why for ga, gb, why in gaps if a < gb and ga < b or ga <= a == b < gb}
                if found:
                    forced.add(line)
                    incomplete[line].update(found)
        if contributing is not None:
            for line in {*tiles, *forced, *skipped} - {None}:
                coverage = windows.coverage([(spans[line]["begin"], spans[line]["end"])])
                if coverage is not None and coverage < 1:
                    forced.add(line)
                    incomplete[line].add("partial-detail")

    npu_ops = dio_report._Intervals([(occurrences[i][0]["begin"], occurrences[i][0]["end"])
                                     for i in {i for i, *_ in owned if i is not None} if occurrences[i][2] is not None])
    npu_ops_busy = npu_ops.intersect(busy)

    # GEMM calls: one per submission with GEMM tiles (residual additions are never GEMM calls). Its layer and part
    # come from the submission's begin, its op and node from the op or node it runs in.
    calls = []
    for line in {*tiles, *forced}:
        span = spans[line]
        gemm = sorted((t for t in tiles.get(line, ()) if not t[RESADD]), key=lambda t: (posted(t), t[TS]))
        if not gemm and line not in forced:
            continue
        found = where(span["begin"])
        if found is None:
            continue
        if found[2] is None:  # before step 0: no step owns the call, so the E2E kernel totals miss it
            stray.extend([posted(t) for t in gemm] or [span["begin"]])
            continue
        _, _, step, layer, part = found
        node = op = None
        if (context := submitters.context(line)) is not None:
            above = spans[context]
            if above["name"].startswith("op."):
                op = above["name"].removeprefix("op.")
                node = above.get("label") or op
            else:
                node = above["name"].removeprefix(dio_report.NODE_PREFIX)
        call = {"phase": _phase(step), "step": step, "layer": layer, "part": part, "node": node, "op": op,
                "begin": span["begin"], "estimated": provenance.estimated([(span["begin"], span["end"])])}
        why = next((r for r in INCOMPLETE_REASONS if r in incomplete.get(line, ())), None)
        if why is not None:
            call["reason"] = why
        else:
            shape, rebuilt = _rebuild(gemm, geometry)
            call.update(shape=shape, rebuilt=rebuilt, loop_ws=len(gemm),
                        busy=union([list(s) for t in gemm for s in t[BUSY]]),
                        DMA_READ_bytes=sum(t[READ] for t in gemm), DMA_WRITE_bytes=sum(t[WRITE] for t in gemm))
            if counted([(span["begin"], span["end"])]):
                call["macs"] = sum(t[COUNTS][0] for t in gemm)
        calls.append(call)
    calls.sort(key=lambda c: c["begin"])

    def kernel_reason(segments, owns):
        """Why a range's kernel totals are unavailable, else None."""
        why = untraced(segments)
        if why == "partial-detail":
            return why
        if why or not counted(segments):
            return "no-trace-counts"
        if any("reason" in c and owns(c) for c in calls):
            return "incomplete-call"
        if any(lo <= t < hi for t in stray for lo, hi in segments):
            return "unattributed-kernels"
        return None

    def split(segments, n):
        """Each instant of the (disjoint) segments once: NPU busy, else inside an op (one that owns NPU commands,
        or another), else between ops."""
        host_keys = ("host_ops_us", "host_npu_ops_us", "other_ops_us", "between_ops_us")
        if not traced(segments):
            return {"reasons": dict.fromkeys(("npu_busy_us", *host_keys), "no-trace")}
        total = sum(b - a for a, b in segments)
        npu = sum(busy.measure(a, b) for a, b in segments)
        out = {"npu_busy_us": npu * scale / n}
        if not has_ops:
            return {**out, "reasons": dict.fromkeys(host_keys, "no-op-spans")}
        host = sum(ops.measure(a, b) - ops_busy.measure(a, b) for a, b in segments)
        host_npu = sum(npu_ops.measure(a, b) - npu_ops_busy.measure(a, b) for a, b in segments)
        return {**out, "host_ops_us": host * scale / n, "host_npu_ops_us": host_npu * scale / n,
                "other_ops_us": (host - host_npu) * scale / n, "between_ops_us": (total - npu - host) * scale / n}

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
    node_pieces = defaultdict(list)  # (step, part): [(occurrence, lo, hi, node key)]
    for i, (span, node, op) in enumerate(occurrences):
        for (_, _, step, layer, part), lo, hi in pieces(span["begin"], span["end"]):
            if step is None:
                continue
            phase = _phase(step)
            node_pieces[(step, part)].append((i, lo, hi, (phase, layer, part, node)))
            row = rows.setdefault((phase, layer, part, node, op), {
                "us": 0, "calls": 0, "segments": [], "hw": Counter(), "traced": True,
                "partition": Counter(), "inclusive": Counter()})
            row["us"] += hi - lo
            row["calls"] += lo == span["begin"]
            row["segments"].append((lo, hi))
            found = hardware([(lo, hi)])
            if found is None:
                row["traced"] = False
                row["why"] = untraced([(lo, hi)])
            else:
                row["hw"].update(found)
                if op is not None:
                    row["partition"].update(partition(stages[i], lo, hi))
            for a, b, family, name in stages[i]:
                if min(b, hi) > max(a, lo):
                    row["inclusive"][(family, name)] += min(b, hi) - max(a, lo)
            entry = nodes.setdefault((phase, layer, part, node), {"calls": 0, "segments": [], "traced": True})
            entry["calls"] += lo == span["begin"]
            entry["segments"].append((lo, hi))
            entry["traced"] &= found is not None
            if found is None:
                entry.setdefault("why", row["why"])

    def located(i, t):
        """The range of node occurrence i (None: of no node) at tick t, clamped to the occurrence's span."""
        if i is None:
            return where(t)
        span = occurrences[i][0]
        return where(min(max(t, span["begin"]), span["end"]), end=t >= span["end"] > span["begin"])

    # Command counts (MACs, SRAM rows) of the node occurrence that owns each command, at its post time; commands
    # without a unique owner go to their part's unattributed counts. Ownership says whose command ran, not when it
    # touched SRAM: a node's SRAM energy is not reported where one of its commands was cut before retiring, where
    # SRAM accesses it may own went to no node, or where a command's effect left the range it was posted in.
    node_counts, part_stray, node_flags = defaultdict(Counter), defaultdict(Counter), defaultdict(set)
    for i, t, counts, effect, unfinished in owned:
        found = located(i, t)
        if found is None or found[2] is None:
            continue
        _, _, step, layer, part = found
        accesses = counts is not None and any(counts[1:])
        if i is None:
            if counts is not None:
                part_stray[(_phase(step), layer, part)].update(dict(zip(COUNT_KEYS, counts)))
            if accesses or unfinished:
                for j in {j for hart in lane_reach if (j := active(hart, t)) is not None}:
                    if (near := located(j, t)) is not None and near[2] is not None:
                        node_flags[(_phase(near[2]), near[3], near[4], occurrences[j][1])].add(
                            "unfinished-command" if unfinished else "unattributed-access")
            continue
        _, node, op = occurrences[i]
        key = (_phase(step), layer, part, node)
        if unfinished:
            node_flags[key].add("unfinished-command")
        if accesses and effect is not None and any(
                (r[2], r[3], r[4]) != (step, layer, part) for r, _, _ in pieces(*effect)):
            node_flags[key].add("crosses-range")
        if counts is not None:
            node_counts[(*key, op)].update(dict(zip(COUNT_KEYS, counts)))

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
        out = _keyed(layer, part=part, node=node, op=op, us=row["us"] * scale / n, calls=row["calls"] / n,
                     estimated=provenance.estimated(row["segments"]))
        if row["traced"]:
            hw = {key: value / n for key, value in row["hw"].items()}
            out.update(cpu_us=out["us"] - hw["npu_busy_us"], **hw)
            if counted(row["segments"]):
                counts = node_counts[(phase, layer, part, node, op)]
                out.update({key: counts[key] / n for key in COUNT_KEYS})
        else:
            out["trace"] = False
            if row["why"] == "partial-detail":
                out["trace_reason"] = row["why"]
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
            cores_row["reason"] = row["why"]
        elif covered and covered[0][0] < first_state:
            cores_row["reason"] = "no-states"
        elif ticks:
            cores_row["active_cores"] = sum(lane.measure(a, b) for lane in running.values()
                                            for a, b in covered) / ticks
        else:
            cores_row["reason"] = "no-time"
        op_cores[phase].append(cores_row)

    # Node DRAM energy, per part occurrence before aggregation: the part's energy is spread uniformly over its
    # duration and each instant's share divided equally among the node occurrences active then (on any hart);
    # instants without one stay the part's (`dram_unattributed_pj`).
    node_dram, node_dram_why, part_dram_stray = Counter(), {}, Counter()
    for (_, part), listed in node_pieces.items():
        if part is None:
            for *_, key in listed:
                node_dram_why.setdefault(key, "no-part-window")
    for w in steps:
        for found in w["parts"]:
            a, b = found["begin_tick"], found["end_tick"]
            layer = dio_events.UNKNOWN_LAYER if found.get("reason") == LAYER_END_UNKNOWN else found["layer"]
            part_key = (_phase(w["step"]), layer, found["part"])
            inside = [(max(lo, a), min(hi, b), key) for _, lo, hi, key in node_pieces[(w["step"], found["part"])]
                      if lo < b and a < hi]
            value, why = energy.dram(found, [(a, b)])
            if value is None:
                for *_, key in inside:
                    if key not in node_dram_why or why == dio_events.REASON_INCOMPLETE:
                        node_dram_why[key] = why
                continue
            if a == b:
                part_dram_stray[part_key] += value
                continue
            for x, y in pairwise(sorted({a, b, *(t for lo, hi, _ in inside for t in (lo, hi))})):
                share = value * (y - x) / (b - a)
                holders = [key for lo, hi, key in inside if lo <= x and y <= hi]
                for key in holders:
                    node_dram[key] += share / len(holders)
                if not holders:
                    part_dram_stray[part_key] += share

    def node_energy(key, entry, covered, counts, n):
        """A node's energy: its DRAM share; SRAM = the accesses of the commands it owns x per-row energy plus
        leakage over its time, only when its counts were recorded in wholly detailed time and nothing it may own
        is unaccounted for."""
        out: dict = {"estimated": provenance.estimated(covered)}
        reasons = {}
        if key in node_dram_why:
            reasons["dram"] = node_dram_why[key]
        else:
            out.update(dram_pj=node_dram[key] / n, dram_apportioned=True)
        flags = [why for why in NODE_SRAM_REASONS if why in node_flags.get(key, ())]
        if view is not None and windows.incomplete("sram", covered, windows.coverage_groups(covered)):
            reasons["sram"] = dio_events.REASON_INCOMPLETE
        elif not entry["traced"]:
            reasons["sram"] = "partial-detail" if entry.get("why") == "partial-detail" else "no-trace-counts"
        elif counts is None:
            reasons["sram"] = "no-trace-counts"
        elif flags:
            reasons["sram"] = flags[0]
        elif energy.coefficients is None:
            reasons["sram"] = energy.reason
        else:
            rows = {name: counts[field] for field, name in NODE_ROWS.items()}
            out["sram_pj"] = (energy.dynamic(rows) + energy.leakage(sum(b - a for a, b in covered))) / n
        if reasons:
            out["reasons"] = reasons
        else:
            out["total_pj"] = out["dram_pj"] + out["sram_pj"]
        return out

    structure_nodes = defaultdict(list)
    for (phase, layer, part, node), entry in nodes.items():
        n = per_phase[phase]
        covered = [tuple(s) for s in union([list(s) for s in entry["segments"]])]
        row = _keyed(layer, part=part, node=node, us=sum(b - a for a, b in covered) * scale / n,
                     calls=entry["calls"] / n, split=split(covered, n), estimated=provenance.estimated(covered))
        counts = None
        if entry["traced"] and counted(covered):
            counts = Counter()
            for (p, l, pa, nd, _), found in node_counts.items():
                if (p, l, pa, nd) == (phase, layer, part, node):
                    counts.update(found)
            row.update({key: counts[key] / n for key in COUNT_KEYS})
        if view is not None and (why := kernel_reason(
                covered, lambda c: (c["phase"], c["layer"], c["part"], c["node"]) == (phase, layer, part, node))):
            row["kernel_reason"] = why
        row["energy"] = node_energy((phase, layer, part, node), entry, covered, counts, n)
        structure_nodes[phase].append(row)

    def window(segments, n, records, owns, items, stray_key=None):
        """A range's time, hardware values (`trace: false` and why where not reportable), counters, energy of its
        counter windows `items` [(record, segments)], split, why its kernel totals are unavailable and, for a part
        (`stray_key`), the commands and DRAM energy no node owns."""
        out = {"us": sum(b - a for a, b in segments) * scale / n, "estimated": provenance.estimated(segments),
               "energy": energy.window(items, n)}
        if stray_key is not None and "dram_pj" in out["energy"]:
            out["energy"]["dram_unattributed_pj"] = part_dram_stray[stray_key] / n
        found = hardware(segments)
        if found is None:
            out["trace"] = False
            if untraced(segments) == "partial-detail":
                out["trace_reason"] = "partial-detail"
        else:
            out.update({key: value / n for key, value in found.items()})
            if stray_key is not None and counted(segments):
                counts = part_stray[stray_key]
                out["macs_unattributed"] = counts["macs"] / n
                out["sram_rows_unattributed"] = sum(counts[key] for key in COUNT_KEYS[1:]) / n
        if view is not None and (why := kernel_reason(segments, owns)):
            out["kernel_reason"] = why
        return {**out, **({} if records is None else _mean_counters(records, n)), "split": split(segments, n)}

    # Measured layer windows, the outside-layers windows and part windows of every step, from the counter
    # protocol's windows (dio_report), so time, busy and counters cover the same ticks.
    layer_windows, part_windows = defaultdict(lambda: ([], [])), defaultdict(lambda: ([], []))
    items = defaultdict(list)  # counter windows [(record, segments)] per layer or part key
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
                items[(phase, row["layer"])].append((row, [segments[-1]]))
        outside = w.get("outside_layers")
        if outside is not None:
            if "reason" in outside:
                unknown.add((phase, None))
            segments, records = layer_windows[(phase, None)]
            if "reason" not in outside:
                segments.extend(tuple(s) for s in outside["segments"])
                records.append(outside)
                items[(phase, None)].append((outside, [tuple(s) for s in outside["segments"]]))
        for row in w["parts"]:
            layer = dio_events.UNKNOWN_LAYER if row.get("reason") == LAYER_END_UNKNOWN else row["layer"]
            segments, records = part_windows[(phase, layer, row["part"])]
            segments.append((row["begin_tick"], row["end_tick"]))
            records.append(row)
            items[(phase, layer, row["part"])].append((row, [segments[-1]]))
    structure_layers, structure_parts = defaultdict(list), defaultdict(list)
    for (phase, layer), (segments, records) in layer_windows.items():
        if (phase, layer) in unknown:
            structure_layers[phase].append({"layer": layer, "reason": LAYER_END_UNKNOWN})
        else:
            structure_layers[phase].append({"layer": layer, **window(
                segments, per_phase[phase], records,
                lambda c, key=(phase, layer): (c["phase"], c["layer"]) == key, items[(phase, layer)])})
    for (phase, layer, part), (segments, records) in part_windows.items():
        structure_parts[phase].append(_keyed(layer, part=part, **window(
            segments, per_phase[phase], records,
            lambda c, key=(phase, layer, part): (c["phase"], c["layer"], c["part"]) == key,
            items[(phase, layer, part)], (phase, layer, part))))

    totals = {}
    for phase, n in per_phase.items():
        mine = [w for w in steps if _phase(w["step"]) == phase]
        segments = [(w["begin_tick"], w["end_tick"]) for w in mine]
        totals[phase] = {**window(segments, 1, None, lambda c, key=phase: c["phase"] == key,
                                  [(w, [s]) for w, s in zip(mine, segments)]), "tokens": n, "steps": n}
    totals_e2e = {**window([(origin, stop)], 1, None, lambda c: True, [(result["e2e"], [(origin, stop)])]),
                  "tokens": len(steps)}
    # The run's energy: E2E (roi_begin to roi_end, including the time before step 0) and phase means per step
    # (the phase totals hold the sums over its steps).
    e2e = totals_e2e["energy"]
    summary = {f"e2e_{field}": e2e[field] for field in ("dram_pj", "sram_pj", "total_pj") if field in e2e}
    summary["estimated"] = e2e["estimated"]
    for field in ("dram_pj", "sram_pj", "total_pj"):
        summary[field] = {phase: total["energy"][field] / total["steps"] for phase, total in totals.items()
                          if field in total["energy"]}
    if "reasons" in e2e:
        summary["reasons"] = e2e["reasons"]
    if energy.coefficients is not None:
        summary["coefficients"] = energy.coefficients
    out = {
        "energy": summary,
        "structure": dict(structure), "structure_nodes": dict(structure_nodes),
        "structure_layers": dict(structure_layers), "structure_parts": dict(structure_parts),
        "layer_count": max((len({r["layer"] for r in w["layers"]}) for w in steps), default=0),
        "totals": totals,
        "totals_e2e": totals_e2e,
        "op_stages": dict(op_stages),
        "stages_unattributed_us": {phase: ticks * scale / per_phase[phase] for phase, ticks in unattributed.items()},
    }
    if "op_cores" not in unavailable:
        out["op_cores"] = dict(op_cores)
    if unavailable:
        out["unavailable"] = unavailable
    if view is not None:
        def complete(segments):
            return traced(segments) and counted(segments)

        trace_coverage: dict = {"e2e": complete([(origin, stop)])}
        for phase in per_phase:
            trace_coverage[phase] = {
                "complete": complete([(w["begin_tick"], w["end_tick"]) for w in steps if _phase(w["step"]) == phase]),
                "layers": [{"layer": layer, "complete": complete(segments)}
                           for (p, layer), (segments, _) in layer_windows.items() if p == phase and segments],
                "parts": [_keyed(layer, part=part, complete=complete(segments))
                          for (p, layer, part), (segments, _) in part_windows.items() if p == phase]}
        out.update(trace_coverage=trace_coverage, **_kernel_fields(calls, stray, where, per_phase))
    return out


def _kernel_fields(calls, stray, where, per_phase):
    """Report fields of the GEMM calls: `kernels` rows per (layer, part, node, op, shape) with means per step,
    `kernel_calls` (one entry per call, for roofline points), `kernel_shape_busy` (union of the calls' busy
    intervals per selectable range and shape, totals over all steps) and `kernels_unattributed` (tiles without a
    unique submission, per phase and range, and over the E2E window, which also holds calls before step 0). An
    incomplete call has no shape or values and makes its (layer, part,
    node, op) rows incomplete."""
    groups, broken = {}, {}
    for call in calls:
        key = (call["phase"], call["layer"], call["part"], call["node"], call["op"])
        if "reason" in call:
            broken.setdefault(key, call["reason"])
        else:
            groups.setdefault((*key, call["shape"]), []).append(call)
    kernels = defaultdict(list)
    for (phase, layer, part, node, op, shape), members in groups.items():
        n = per_phase[phase]
        row = _keyed(layer, part=part, node=node, op=op, shape=shape, rebuilt=members[0]["rebuilt"],
                     estimated=any(c["estimated"] for c in calls
                                   if (c["phase"], c["layer"], c["part"], c["node"], c["op"]) ==
                                   (phase, layer, part, node, op)))
        if (why := broken.get((phase, layer, part, node, op))) is not None:
            kernels[phase].append({**row, "incomplete": True, "kernel_reason": why})
            continue
        row.update(calls=len(members) / n, loop_ws=sum(c["loop_ws"] for c in members) / n,
                   npu_busy_us=sum(length(c["busy"]) for c in members) / n,
                   DMA_READ_bytes=sum(c["DMA_READ_bytes"] for c in members) / n,
                   DMA_WRITE_bytes=sum(c["DMA_WRITE_bytes"] for c in members) / n)
        if all("macs" in c for c in members):
            row["macs"] = sum(c["macs"] for c in members) / n
        kernels[phase].append(row)
    for (phase, layer, part, node, op), why in broken.items():
        if not any(key[:5] == (phase, layer, part, node, op) for key in groups):
            kernels[phase].append({**_keyed(layer, part=part, node=node, op=op, shape=None), "incomplete": True,
                                   "kernel_reason": why, "estimated": any(
                                       c["estimated"] for c in calls
                                       if (c["phase"], c["layer"], c["part"], c["node"], c["op"]) ==
                                       (phase, layer, part, node, op))})

    kernel_calls = defaultdict(list)
    for call in calls:
        entry = {**_keyed(call["layer"], part=call["part"], node=call["node"], op=call["op"]),
                 "shape": call.get("shape"), "step": call["step"], "complete": "reason" not in call,
                 "estimated": call["estimated"]}
        entry.setdefault("reason", None)
        if "reason" in call:
            entry["reason"] = call["reason"]
        else:
            entry.update({key: call[key] for key in ("rebuilt", "loop_ws", "DMA_READ_bytes", "DMA_WRITE_bytes")
                          + (("macs",) if "macs" in call else ())}, busy_us=length(call["busy"]))
        kernel_calls[call["phase"]].append(entry)

    def shapes(selected):
        by_shape = defaultdict(list)
        for call in selected:
            by_shape[call["shape"]].append(call)
            by_shape[None].append(call)  # all shapes of the range
        out = []
        for shape, members in by_shape.items():
            entry = {"shape": shape, "calls": len(members), "estimated": any(c["estimated"] for c in members),
                     "busy_us": length(union([list(s) for c in members for s in c["busy"]])),
                     "DMA_READ_bytes": sum(c["DMA_READ_bytes"] for c in members),
                     "DMA_WRITE_bytes": sum(c["DMA_WRITE_bytes"] for c in members)}
            if all("macs" in c for c in members):
                entry["macs"] = sum(c["macs"] for c in members)
            out.append(entry)
        return out

    done = [c for c in calls if "reason" not in c]
    shape_busy = {"e2e": shapes(done)}
    for phase in per_phase:
        mine = [c for c in done if c["phase"] == phase]
        ranges = [{"range": "phase", "shapes": shapes(mine)}]
        for kind, fields in (("layer", ("layer",)), ("part", ("layer", "part")), ("node", ("layer", "part", "node"))):
            keyed = defaultdict(list)
            for c in mine:
                keyed[tuple(c[f] for f in fields)].append(c)
            for key, members in keyed.items():
                ranges.append({"range": kind, **_keyed(key[0], **dict(zip(fields[1:], key[1:]))),
                               "shapes": shapes(members)})
        shape_busy[phase] = ranges

    unattributed, in_roi = {phase: Counter() for phase in per_phase}, 0
    for t in stray:
        found = where(t)
        in_roi += found is not None
        if found is not None and found[2] is not None:
            _, _, step, layer, part = found
            unattributed[_phase(step)][(step, layer, part)] += 1
    return {
        "kernels": dict(kernels), "kernel_calls": dict(kernel_calls), "kernel_shape_busy": shape_busy,
        "kernels_unattributed": {"e2e": {"tiles": in_roi}, **{phase: {"tiles": sum(found.values()), "ranges": [
            {**_keyed(layer, part=part), "step": step, "tiles": count}
            for (step, layer, part), count in found.items()]} for phase, found in unattributed.items()}},
    }


def _donor_mismatch(result, ticks):
    """A window edge at a reconstructed tick where the donor took no snapshot (layer_merge's `mismatch_ticks`) has
    no boundary snapshot because the donor's parts differ: say so instead of `no-boundary-snapshot`."""
    if not ticks:
        return
    windows = [(result["e2e"], [(result["roi"]["begin"], result["roi"]["end"])])]
    for w in result["steps"]:
        windows.append((w, [(w["begin_tick"], w["end_tick"])]))
        windows += [(row, [(row["measured_begin_tick"], row["measured_end_tick"])]) for row in w["layers"]
                    if "measured_begin_tick" in row]
        windows += [(row, [(row["begin_tick"], row["end_tick"])]) for row in w["parts"]]
        if "segments" in w.get("outside_layers", {}):
            windows.append((w["outside_layers"], w["outside_layers"]["segments"]))
    for record, segments in windows:
        if any(t in ticks for segment in segments for t in segment):
            unavailable = record.get("unavailable", {})
            for name, why in unavailable.items():
                if why == "no-boundary-snapshot":
                    unavailable[name] = DONOR_MISMATCH


def build(rows: list[dio_events.Row], simout: str, prefix: str, trace: Path | None = None,
          ticks_per_second: int = 10**12, run_hardware: dict | None = None, *,
          sram: tuple[dict | None, str | None] = (None, "cacti-missing"), intervals: list[dict] | None = None,
          step0_baseline: dict[str, dict[int, int]] | None = None):
    """Return (report, timeline), preserving Studio's legacy display fields where measurable. `run_hardware` is
    the run request's hardware section, carried into the report as the run's geometry; `sram` the SRAM energy
    coefficients or why there are none (sram_energy.coefficients); `intervals` a sampled run's window roles
    (`diollama-intervals.tsv`: begin, end, kind, source_ticks, mismatch_ticks) and `step0_baseline` the target's
    counts before its first step (dio_report.report)."""
    counter_windows = dio_report.CounterWindows(rows, step0_baseline is not None or dio_report._reconstructed(rows))
    rows = counter_windows.rows
    problems = dio_events.validate([row for row in rows if row.kind != "layer" or row.hart == 0])
    if problems:
        raise dio_events.FormatError(problems[0])
    if not rows or rows[-1].kind != "roi_end" or sum(row.kind == "roi_begin" for row in rows) != 1:
        raise dio_events.FormatError("Expected one complete llama ROI in the event file.")
    logical_spans, _, layers = dio_events.intervals([row for row in rows if row.kind != "layer" or row.hart == 0])
    part_spans = sorted((s for s in logical_spans if s.hart == 0 and s.step is not None
                         and s.name.startswith(dio_report.PART_PREFIX)), key=lambda s: (s.begin, s.end))
    measured, owners = dio_events.measured_layers(part_spans, layers)
    reconstruction = step0_baseline is not None or dio_report._reconstructed(rows)
    geometry = ((run_hardware or {}).get("npu") or {}).get("geometry") or {}
    owner_of = {(s.name, s.begin, s.end): owner for s, owner in zip(part_spans, owners)}
    origin, stop = dio_events.roi_bounds(rows)
    scale = 1e6 / ticks_per_second
    view = npu_view(trace) if trace is not None else None
    waits = {
        hart: [(round(a / scale), round(b / scale)) for a, b in spans_us]
        for hart, spans_us in view["waits_by_hart"].items()
    } if view is not None else {}
    cores = dio_events.core_intervals(rows, (origin, stop), waits)
    result = dio_report.report(rows, ticks_per_second, cores=cores, step0_baseline=step0_baseline,
                               counter_windows=counter_windows)
    _donor_mismatch(result, {t for w in intervals or () for t in w.get("mismatch_ticks", ())})
    if reconstruction and not result["steps"]:
        # The target's counts exist only at step and roi_end markers; E2E is the sum of the steps.
        for name in dio_report.TARGET_COUNTERS & {key[0] for key in counter_windows.keys}:
            result["e2e"].setdefault("unavailable", {})[name] = "no-steps"
    provenance = _Provenance(intervals)
    energy = _Energy(counter_windows, sram, scale, provenance)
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
    for listed in opened.values():
        listed.sort()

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
            "estimated": provenance.estimated([(step["begin_tick"], step["end_tick"])]),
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

    # TTFT and TPOT are estimated when a reused or modeled window overlaps the token intervals they come from.
    marks = [row.tick for row in rows if row.kind == "mark" and row.name == dio_report.TOKEN_MARK]
    estimated = {
        "ttft_estimated": provenance.estimated([(origin, marks[0])]) if marks else None,
        "tpot_estimated": provenance.estimated(list(pairwise(marks))) if len(marks) > 1 else None,
    }
    common = {"format": FORMAT, "schema_version": 1, "has_trace": view is not None, "metrics": result["metrics"]}
    if view and view["generated"]:
        result["npu_tracks"] = npu_in(view, origin * scale, stop * scale).get("npu_tracks", {})
    report = {
        **result, **common, "schema_version": SCHEMA_VERSION, "meta": {}, "steps": steps, "tables": tables,
        "table_basis": "op_spans" if has_ops else "top_level_spans",
        "slowest": [{k: node.get(k) for k in
                     ("node", "name", "op", "kind", "layer", "shape", "us", "npu_busy_us", "label")} for node in slowest],
        "text": _printed_text(simout, prefix),
        **({"hardware": run_hardware} if run_hardware is not None else {}), **estimated,
        **_structure(spans, result, measured, part_spans, view, cores, (origin, stop), scale, node_span, has_ops,
                     counter_windows, geometry, energy),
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
    geometry = ((hardware or {}).get("npu") or {}).get("geometry")
    if geometry is None:
        sram = None, "no-geometry"
    else:
        cacti = CACTI if CACTI.is_file() else shutil.which("cacti")
        sram = sram_energy.coefficients(geometry, Path(cacti) if cacti else None, run)
    provenance = run / "diollama-intervals.tsv"
    windows, intervals, baseline = [], None, None
    if provenance.is_file():
        with provenance.open() as stream:
            windows = list(csv.DictReader(stream, delimiter="\t"))
        # Sidecars before source lengths and the step-0 baseline lack those columns.
        intervals = [{"begin": int(w["begin"]), "end": int(w["end"]), "kind": w["kind"],
                      "source_ticks": int(w["source_ticks"]) if w.get("source_ticks") else None,
                      "mismatch_ticks": [int(t) for t in (w.get("mismatch_ticks") or "").split(",") if t]}
                     for w in windows]
        found = next((w["step0_baseline"] for w in windows if w.get("step0_baseline")), None)
        if found:  # JSON object keys are strings; dio_report keys harts by int
            baseline = {name: {int(hart): count for hart, count in harts.items()}
                        for name, harts in json.loads(found).items()}
    report, timeline = build(dio_events.parse(dio_events.event_path(run)),
                             simout.read_text(errors="replace") if simout.is_file() else "",
                             prefix, trace_input(run), freq, hardware, sram=sram, intervals=intervals,
                             step0_baseline=baseline)
    add_text(report, model, prefix, prompt)
    origin = report["roi"]["begin"] * (1e6 / freq)
    if (run / "sampling-status.json").is_file():
        report["sampling"] = json.loads((run / "sampling-status.json").read_text())
    if windows:
        total = sum(int(w["end"]) - int(w["begin"]) for w in windows)
        detailed = sum(int(w["end"]) - int(w["begin"]) for w in windows if w["kind"] == "detailed")
        report["sampling"] = {"mode": "layer", "estimated": detailed < total,
                              "detailed_pct": 100 * detailed / total}
        timeline["sampling"] = [[(int(w[k]) - report["roi"]["begin"]) * 1e6 / freq for k in ("begin", "end")]
                                + [w["kind"], w["source"]] for w in windows]
    write_timeline(run, timeline)
    with (run / "perfetto.json").open("w") as stream:
        write_array(stream, _perfetto(timeline, origin))
        stream.write("\n")
    with (run / "report.json").open("w") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")


def _perfetto(timeline, origin):
    yield from hardware_perfetto(timeline, origin)
    if "sampling" in timeline:
        yield {"ph": "M", "name": "thread_name", "pid": 9001, "tid": 0, "args": {"name": "Layer sampling"}}
        for a, b, kind, source in timeline["sampling"]:
            yield {"ph": "X", "pid": 9001, "tid": 0, "ts": origin + a, "dur": b - a,
                   "name": kind, "args": {"source": source}}
    pid = 9000
    names = {0: "steps", **{s["hart"] + 1: f'hart {s["hart"]}' for s in timeline["spans"]}}
    yield {"ph": "M", "name": "process_name", "pid": pid, "args": {"name": "DioLlama"}}
    for tid, name in names.items():
        yield {"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": name}}
    for begin, end, name in timeline["steps"]:
        yield {"ph": "X", "pid": pid, "tid": 0, "ts": origin + begin, "dur": end - begin, "name": name}
    for span in timeline["spans"]:
        yield {"ph": "X", "pid": pid, "tid": span["hart"] + 1, "name": span["name"],
               "ts": origin + span["begin_us"], "dur": span["end_us"] - span["begin_us"]}
    if cores := timeline["lanes"].get("cores"):
        state_pid = 9200
        yield {"ph": "M", "name": "process_name", "pid": state_pid, "args": {"name": "Core states"}}
        for hart, lane in cores.items():
            tid = int(hart)
            yield {"ph": "M", "name": "thread_name", "pid": state_pid, "tid": tid,
                   "args": {"name": f"hart {hart}"}}
            for a, b, state in lane:
                yield {"ph": "X", "pid": state_pid, "tid": tid, "name": state, "ts": origin + a, "dur": b - a}
