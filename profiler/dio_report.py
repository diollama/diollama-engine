"""Report on a DioLlama event file (docs/diollama-sdk.md sections 3, 5 and 10 row 8).

    dio_report.py EVENTS [--json OUT] [--ticks-per-second N]

report(rows) turns parsed rows (dio_events.parse) into a dict: the ROI, TTFT and TPOT from the
`llama.token` marks, the token ids, one entry per decode step (layer windows, counter deltas, top-level span
totals), spans aggregated by name (inclusive and self time) and metric statistics. Times are in microseconds.
Counter deltas follow the counter protocol (docs/diollama-sdk.md section 5): per window (E2E, step, layer,
part, outside layers) the sum of the consecutive snapshot pairs the window owns, never across an epoch.
"""

import argparse
import itertools
import json
import re
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict

import dio_events

TOKEN_MARK = "llama.token"
TOKEN_ID = "llama.token_id"
PART_PREFIX = dio_events.PART_PREFIX
NODE_PREFIX = "dio.node."
WIRED_HART = 0
# Counted by the target in a sampled reconstruction, which writes them only at step and roi_end markers.
TARGET_COUNTERS = frozenset({"dio.counter.insts", "dio.counter.gemmini_commands"})
CPU_COUNTERS = frozenset({"dio.counter.cycles", "dio.counter.insts"})
SRAM_ROWS = frozenset(f"dio.counter.gemmini_{unit}_{op}_rows" for unit in ("spad", "acc") for op in ("read", "write"))
DRAM_ENERGY = re.compile(r"dio\.counter\.dram_rank[0-9]+_energy_pj")
MARKER_KINDS = frozenset({"roi_begin", "roi_end", "step", "layer", "span_begin", "span_end"})
INVALID = object()


def _declared_rows(rows, damage):
    """Keep missing members in the selection topology, not as measurements. Without their slots an
    earlier, unrelated same-tick snapshot can become the apparent boundary for the damaged window."""
    if not damage:
        return rows
    scopes = {(d.scope, d.begin[0]) for d in damage if d.begin[0] == d.end[0]}
    actual, inserts = defaultdict(list), defaultdict(list)
    flags = defaultdict(list)
    for i, row in enumerate(rows):
        group = row.scope, row.tick
        if row.kind == "counter" and row.name not in dio_events.GROUP_METADATA:
            if group in scopes:
                actual[group].append((i, dio_events.member_key(row)))
            control = dio_events.counter_control(row.name)
            if control and control[0] == dio_events.DETAILED:
                flags[row.scope, row.name].append((i, row.value))
    for i, row in enumerate(rows):
        group = row.scope, row.tick
        if row.name != dio_events.GROUP or group not in scopes:
            continue
        found = actual[group]
        j = 0
        for key in row.members:
            if j < len(found) and key == found[j][1]:
                j += 1
                continue
            # Use the surviving payload as the anchor, not a trailer that replay may write
            # after a marker or reset. The index anchors groups with no remaining payload.
            pos = found[j][0] if j < len(found) else found[-1][0] + 1 if found else i
            name, hart = dio_events.COUNTER_PREFIX + key[0], key[1]
            control = dio_events.counter_control(name)
            value = 0
            if control:
                if control[0].startswith(dio_events.CLOSE_PREFIX):
                    value = row.tick
                elif control[0] == dio_events.DETAILED:
                    candidates = flags[row.scope, name]
                    value = min(candidates, key=lambda x: abs(x[0] - pos))[1] if candidates else 1
            inserts[pos].append(dio_events.Row(row.tick, hart, "counter", name, value, 0, row.scope))
    return [r for i, row in enumerate(rows) for r in (*inserts.get(i, ()), row)]


def report(rows, ticks_per_second=10**12, *, cores: dict[str, list[dio_events.CoreInterval]] | None = None,
           step0_baseline: dict[str, dict[int, int]] | None = None, counter_windows=None):
    """`step0_baseline` (sampled reconstructions only) holds the target-derived counts between `roi_begin` and
    the first step marker, which that stream folds into the first step; the stream itself tells whether it is a
    reconstruction. A counter a window cannot report is listed in `counter_gaps` (a negative pair) or in the
    window's `unavailable` with the reason."""
    us = 1e6 / ticks_per_second
    layer_rows = [r for r in rows if r.kind != "layer" or r.hart == 0]
    spans, steps, layers = dio_events.intervals(layer_rows)

    begin, end = dio_events.roi_bounds(rows)

    marks = [r.tick for r in rows if r.kind == "mark" and r.name == TOKEN_MARK]
    gaps = [b - a for a, b in itertools.pairwise(marks)]

    reconstruction = step0_baseline is not None or _reconstructed(rows)
    windows = counter_windows if counter_windows is not None else CounterWindows(rows, reconstruction)
    counter_gaps = []
    fine = TARGET_COUNTERS if reconstruction else frozenset()
    part_spans = sorted((s for s in spans if s.hart == 0 and s.step is not None and s.name.startswith(PART_PREFIX)),
                        key=lambda s: (s.begin, s.end))
    measured, owners = dio_events.measured_layers(part_spans, layers)

    self_ticks, top_level = _span_times(spans)
    by_step = {}
    for (step, name), ticks in top_level.items():
        by_step.setdefault(step, {})[name] = ticks * us

    step_out = []
    e2e_target = {}
    e2e_target_groups = set()
    for n, w in enumerate(steps):
        label = f"step:{w.step}"
        record = windows.record([(w.begin, w.end)], label, counter_gaps)
        for key in windows.keys:
            if key[0] not in fine:
                continue
            # The target's stream folds the counts before the first step into it; E2E is the sum of the steps.
            inputs = set()
            value = windows.delta(key, [(w.begin, w.end)], inputs)
            total = e2e_target.get(key, 0)
            if windows.incomplete("sram", [(w.begin, w.end)], inputs):
                value = INVALID
            if INVALID in (value, total):
                e2e_target[key] = INVALID
            else:
                e2e_target[key] = None if None in (value, total) else total + value
            if n == 0 and isinstance(value, int):
                own = value - (step0_baseline or {}).get(key[0], {}).get(key[1], 0)
                record["counters"][key[0]][key[1]] = own
                if own < 0:
                    del record["counters"][key[0]][key[1]]
                    if not record["counters"][key[0]]:
                        del record["counters"][key[0]]
                    record.setdefault("unavailable", {})[key[0]] = "step0-baseline-exceeds-step"
        if fine:
            e2e_target_groups.update(windows.used_groups([(w.begin, w.end)], only=fine))
        step_layers = [m for m in measured if m.step == w.step]
        layer_out = []
        for m in step_layers:
            row = {"layer": m.layer, "us": (m.end - m.begin) * us}
            if m.end_unknown:
                row["reason"] = "layer-end-unknown"
            else:
                row.update(measured_begin_tick=m.begin, measured_end_tick=m.measured_end,
                           measured_us=(m.measured_end - m.begin) * us,
                           **windows.record([(m.begin, m.measured_end)], f"{label}/layer:{m.layer}", counter_gaps,
                                            drop=fine))
            layer_out.append(row)
        parts = []
        for p, owner in zip(part_spans, owners):
            if p.step != w.step:
                continue
            row = {"part": p.name.removeprefix(PART_PREFIX), "layer": None if owner == dio_events.UNKNOWN_LAYER
                   else owner, "begin_tick": p.begin, "end_tick": p.end}
            if owner == dio_events.UNKNOWN_LAYER:
                row["reason"] = "layer-end-unknown"
            row.update(windows.record([(p.begin, p.end)], f"{label}/part:{row['part']}@{p.begin}", counter_gaps,
                                      drop=fine))
            parts.append(row)
        entry = {
            "step": w.step,
            "begin_tick": w.begin,
            "end_tick": w.end,
            "us": (w.end - w.begin) * us,
            "layers": layer_out,
            **record,
            "spans": by_step.get(w.step, {}),
            "parts": parts,
        }
        if step_layers:
            entry["outside_layers"] = _outside(windows, w, step_layers, label, counter_gaps, fine, us)
        step_out.append(entry)

    e2e = windows.record([(begin, end)], "e2e", counter_gaps, drop=fine, extra=e2e_target_groups)
    unavailable = {name: why for name, why in e2e.pop("unavailable", {}).items() if name not in fine}
    for (name, hart), value in e2e_target.items():
        if value is INVALID:
            counter_gaps.append({"name": name, "hart": hart, "window": "e2e"})
        elif value is None:
            unavailable[name] = "no-boundary-snapshot"
        else:
            e2e["counters"].setdefault(name, {})[hart] = value
    if unavailable:
        e2e["unavailable"] = unavailable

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
        "counter_integrity": windows.integrity,
        "roi": {"begin": begin, "end": end, "us": (end - begin) * us},
        "e2e": e2e,
        "counter_gaps": counter_gaps,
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


def _reconstructed(rows):
    """Whether rows are a sampled reconstruction: its target-derived counts (and nothing else) sit just before
    the step rows (workloads/llama/layer_merge.py), where the recorder writes its snapshot after them."""
    rows = [r for r in rows if r.name not in dio_events.GROUP_METADATA]
    for i, r in enumerate(rows):
        if r.kind != "step":
            continue
        names, j = set(), i - 1
        while j >= 0 and rows[j].tick == r.tick and rows[j].kind in ("counter", "sample", "state"):
            if rows[j].kind == "counter":
                if dio_events.counter_control(rows[j].name):
                    break
                names.add(rows[j].name)
            j -= 1
        if names:
            return names <= TARGET_COUNTERS
    return False


def _outside(windows, step, layers, label, counter_gaps, fine, us):
    """The step's time outside its measured layer windows: before the first layer, between a layer's measured
    end and the next layer, and after the last layer. Absent when a layer's end is unknown."""
    if any(m.end_unknown for m in layers):
        return {"reason": "layer-end-unknown"}
    edges = [step.begin]
    for m in layers:
        edges += [m.begin, m.measured_end]
    edges.append(step.end)
    segments = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if a < b] or [(step.end, step.end)]
    return {"segments": [list(s) for s in segments], "us": sum(b - a for a, b in segments) * us,
            **windows.record(segments, f"{label}/outside", counter_gaps, drop=fine)}


class CounterWindows:
    """Counter deltas of measured windows under the counter protocol.

    Snapshots are the cumulative `dio.counter.*` rows per (name, hart), in file order. Markers (roi_begin,
    step, hart-0 layer, hart-0 `dio.part.*` span begin/end, roi_end) own a boundary group of snapshot rows at
    their tick: after the marker row, before it for roi_end (and, in a reconstruction, for the target-derived
    counters before step rows), the rows a `close_<kind>` row names, and the rows just before a same-tick
    epoch (the left side of a seam). All markers at one tick share one boundary value per counter: the last
    associated snapshot before the tick's first epoch ends windows, the first snapshot after its last epoch
    starts them. A window owns the consecutive pairs between its start and end snapshots; pairs across an
    epoch, between two same-tick epochs (a seam's warm-up) or with a non-detailed side add nothing, and a
    negative pair invalidates the counter for every window that owns or encloses it."""

    def __init__(self, rows, reconstruction=False):
        self.integrity, self.damage = dio_events.snapshot_damage(rows)
        self.rows = [r for r in rows if r.name not in dio_events.GROUP_METADATA]
        rows = _declared_rows(rows, self.damage)
        self._event_rows = rows
        self.roles = {(r.scope, r.tick): r.group_kind for r in rows if r.name in dio_events.GROUP_METADATA}
        self.damaged = {(d.scope, d.begin[0]) for d in self.damage if d.begin[0] == d.end[0]}
        self.lost = [d for d in self.damage if d.begin[0] != d.end[0]]
        self.target = TARGET_COUNTERS if reconstruction else frozenset()
        self.snaps = {}
        self.where = {}
        controls = []
        runs = []
        run = None
        for pos, r in enumerate(rows):
            if r.name in dio_events.GROUP_METADATA:
                continue
            control = dio_events.counter_control(r.name) if r.kind == "counter" else None
            if r.kind != "counter" or (control and control[0] != dio_events.DETAILED):
                run = None
                if control:
                    controls.append((pos, r.tick, *control, r.value))
                continue
            key = (r.name, r.hart)
            channel = control and ("replay" if control[1] else "plain")
            if run is None or run["tick"] != r.tick or key in run["keys"] or channel in run["flags"]:
                run = {"tick": r.tick, "keys": set(), "flags": {}, "members": []}
                runs.append(run)
            if control:
                run["flags"][channel] = (r.value, self._group(pos))
                continue
            snaps = self.snaps.setdefault(key, [])
            self.where[pos] = (key, len(snaps))
            snaps.append((pos, r.tick, r.value))
            run["keys"].add(key)
            run["members"].append(key)
        self.keys = list(self.snaps)
        replay_flags = any("replay" in run["flags"] for run in runs)

        detailed = {key: [] for key in self.keys}
        carried = {"plain": None, "replay": None}
        flagged = []
        for run in runs:
            carried.update(run["flags"])
            for key in run["members"]:
                flag = carried["replay" if replay_flags and key[0] not in self.target else "plain"]
                detailed[key].append(flag)
            if run["flags"]:
                flagged.append((run["tick"], all(v != 0 for v, _ in run["flags"].values()),
                                {g for _, g in run["flags"].values() if g is not None}))
        self.flagged = bool(flagged)
        self.detail_inputs = [(a, b, left | right) for (a, _, left), (b, _, right) in itertools.pairwise(flagged)
                              if a < b]
        self.covered = _Intervals([(a, b) for (a, x, _), (b, y, _) in itertools.pairwise(flagged) if x and y and a < b])
        self.handoff_inputs = [(a, b, {self._group(p) for p in positions} - {None})
                               for a, b, positions in _handoffs(controls)]
        self.handoffs = _Intervals([(a, b) for a, b, _ in self.handoff_inputs])
        self.covered_handoff = self.covered.intersect(self.handoffs)

        self.seps, self.sums, self.negatives, self.pair_inputs = {}, {}, {}, {}
        for key, snaps in self.snaps.items():
            seps = [(pos, tick, base) for pos, tick, base, replay, _ in controls if self._separates(key[0], base, replay)]
            self.seps[key] = seps
            at = [pos for pos, _, _ in seps]
            segment, dead = [], []
            for pos, tick, _ in snaps:
                k = bisect_left(at, pos)
                segment.append(k)
                dead.append(0 < k < len(seps) and seps[k - 1][2] == seps[k][2] == dio_events.EPOCH
                            and seps[k - 1][1] == seps[k][1] == tick)
            sums, negatives, inputs = [0], [0], [frozenset()]
            for i in range(1, len(snaps)):
                before, after = segment[i - 1], segment[i]
                if before != after or dead[i] or dead[i - 1]:
                    # Separators prevent a delta across resets or across the dead seam warm-up.
                    used = {self._group(pos) for pos in at[before:after]}
                    for j in (i - 1, i):
                        if dead[j]:
                            used.update(self._group(pos) for pos in at[segment[j] - 1:segment[j] + 1])
                    counted = False
                else:
                    flags = [detailed[key][j] for j in (i - 1, i) if detailed[key][j] is not None]
                    used = {group for _, group in flags}
                    counted = all(value != 0 for value, _ in flags)
                    if counted:
                        used.update(self._group(snaps[j][0]) for j in (i - 1, i))
                delta = snaps[i][2] - snaps[i - 1][2] if counted else 0
                sums.append(sums[-1] + delta)
                negatives.append(negatives[-1] + (delta < 0))
                inputs.append(frozenset(used - {None}))
            self.sums[key], self.negatives[key] = sums, negatives
            self.pair_inputs[key] = inputs

        self.assoc, self.assoc_controls = {}, {}
        marker_kinds = {}
        for pos, r in enumerate(rows):
            if self._marker(r):
                marker_kinds.setdefault(r.tick, set()).add(r.kind)
                if r.kind == "roi_end":
                    self._associate(r.tick, self._scan(pos, -1))
                elif r.kind == "step" and self.target:
                    self._associate(r.tick, self._scan(pos, 1), donor=True)
                    self._associate(r.tick, self._scan(pos, -1), target=True)
                else:
                    self._associate(r.tick, self._scan(pos, 1))
        for pos, tick, base, _, value in controls:
            if base.startswith(dio_events.CLOSE_PREFIX) and base.removeprefix(dio_events.CLOSE_PREFIX) in \
                    marker_kinds.get(value, ()):
                self._associate(value, self._close_group(pos), control=pos)
            elif base == dio_events.EPOCH and tick in marker_kinds:
                self._associate(tick, self._scan(pos, -1), control=pos)

    def _group(self, pos):
        row = self._event_rows[pos]
        return (row.scope, row.tick) if row.scope else None

    def _separates(self, name, base, replay):
        if replay and name in self.target:
            return False
        if base == dio_events.EPOCH:
            return True
        if base == dio_events.EPOCH_CPU:
            return name in CPU_COUNTERS
        return base.startswith(dio_events.REBASE_PREFIX) and \
            name == dio_events.COUNTER_PREFIX + base.removeprefix(dio_events.REBASE_PREFIX)

    @staticmethod
    def _marker(r):
        if r.kind in ("span_begin", "span_end"):
            return r.hart == 0 and r.name.startswith(PART_PREFIX)
        return r.kind in ("roi_begin", "roi_end", "step") or (r.kind == "layer" and r.hart == 0)

    @staticmethod
    def _epoch(r):
        control = dio_events.counter_control(r.name) if r.kind == "counter" else None
        return bool(control) and (control[0] in (dio_events.EPOCH, dio_events.EPOCH_CPU)
                                  or control[0].startswith(dio_events.REBASE_PREFIX))

    def _scan(self, pos, step):
        """Counter rows at the marker's tick on one side of it, skipping other activity rows, up to the next
        marker, span or epoch row."""
        rows = self._event_rows
        tick, found, j = rows[pos].tick, [], pos + step
        while 0 <= j < len(rows) and rows[j].tick == tick:
            r = rows[j]
            if r.kind in MARKER_KINDS or self._epoch(r):
                break
            if j in self.where:
                found.append(j)
            j += step
        return found

    def _close_group(self, pos):
        """The counter rows after a close row, up to the next non-counter row of the wired hart or epoch."""
        rows = self._event_rows
        tick, found, j = rows[pos].tick, [], pos + 1
        while j < len(rows) and rows[j].tick == tick:
            r = rows[j]
            if self._epoch(r) or (r.kind != "counter" and r.hart == WIRED_HART):
                break
            if j in self.where:
                found.append(j)
            j += 1
        return found

    def _associate(self, tick, positions, *, donor=False, target=False, control=None):
        group = self.assoc.setdefault(tick, {})
        for pos in positions:
            key, index = self.where[pos]
            if (donor and key[0] in self.target) or (target and key[0] not in self.target):
                continue
            group.setdefault(key, []).append(index)
            by_index = self.assoc_controls.setdefault((tick, key), {})
            # A marker association doesn't depend on a redundant close/epoch association.
            by_index.setdefault(index, control)

    def _boundary(self, key, tick, start):
        """Index of the snapshot of `key` that starts (or ends) the windows meeting at `tick`, else None."""
        seps = [pos for pos, t, _ in self.seps[key] if t == tick]
        snaps = self.snaps[key]
        if seps and start:
            i = bisect_right([pos for pos, _, _ in snaps], max(seps))
            return i if i < len(snaps) and snaps[i][1] == tick else None
        group = [i for i in self.assoc.get(tick, {}).get(key, ()) if not seps or snaps[i][0] < min(seps)]
        return max(group, default=None)

    def delta(self, key, segments, used=None):
        """Sum over `segments` [(begin tick, end tick)] of the pairs each owns; None without a boundary
        snapshot, INVALID when an owned pair is negative."""
        total = 0
        failed = False
        failure = None
        for a, b in segments:
            s, e = self._boundary(key, a, True), self._boundary(key, b, False)
            if used is not None:
                for tick, index in ((a, s), (b, e)):
                    if index is None:
                        continue
                    if (group := self._group(self.snaps[key][index][0])) is not None:
                        used.add(group)
                    pos = self.assoc_controls.get((tick, key), {}).get(index)
                    if pos is not None and (group := self._group(pos)) is not None:
                        used.add(group)
                seps = self.seps[key]
                if (opening := max((p for p, tick, _ in seps if tick == a), default=None)) is not None:
                    if (group := self._group(opening)) is not None:
                        used.add(group)
                if (closing := min((p for p, tick, _ in seps if tick == b), default=None)) is not None:
                    if (group := self._group(closing)) is not None:
                        used.add(group)
            if s is None or e is None or (e < s and a < b):
                failed = True
                continue
            if e < s:
                continue
            if used is not None:
                used.update(itertools.chain.from_iterable(self.pair_inputs[key][s + 1:e + 1]))
            if not failed and self.negatives[key][e] - self.negatives[key][s]:
                failed, failure = True, INVALID
            total += self.sums[key][e] - self.sums[key][s]
        return failure if failed else total

    def coverage(self, segments):
        """Detailed share of the segments' ticks outside CPU handoffs; None without detail flags."""
        if not self.flagged:
            return None
        eligible = sum(b - a - self.handoffs.measure(a, b) for a, b in segments)
        covered = sum(self.covered.measure(a, b) - self.covered_handoff.measure(a, b) for a, b in segments)
        return covered / eligible if eligible > 0 else None

    def coverage_groups(self, segments):
        return {group for lo, hi, groups in itertools.chain(self.detail_inputs, self.handoff_inputs)
                if any(a < hi and lo < b for a, b in segments) for group in groups}

    def used_groups(self, segments, *, drop=frozenset(), only=None):
        """Group identities consumed by this counter window, with the same selection as its deltas."""
        used = self.coverage_groups(segments) if only is None else set()
        for key in self.keys:
            if key[0] not in drop and (only is None or key[0] in only):
                self.delta(key, segments, used)
        return used

    def incomplete(self, family, segments, used):
        if any(family == "dram" or self.roles.get(group) != "settle" for group in self.damaged & used):
            return True
        # An entire missing group has no member list. Use its stream and the sequence
        # gap between surviving neighbours, not other streams sharing that time.
        return any((family == "dram" or gap.role != "settle")
                   and any(scope == gap.scope for scope, _ in used)
                   and any(a <= gap.end[0] and gap.begin[0] <= b for a, b in segments) for gap in self.lost)

    def record(self, segments, label, counter_gaps, *, drop=frozenset(), extra=()):
        """The counter fields of one window: deltas, why a counter has none (`unavailable`; negative pairs go to
        `counter_gaps`), coverage and the DRAM/SRAM sums."""
        counters, reasons, unavailable = {}, {}, {}
        used = self.coverage_groups(segments).union(extra)
        for key in self.keys:
            name, hart = key
            if name in drop:
                unavailable[name] = "sampled-step-only"
                continue
            inputs = set()
            value = self.delta(key, segments, inputs)
            used.update(inputs)
            family = "dram" if DRAM_ENERGY.fullmatch(name) else "sram"
            if self.incomplete(family, segments, inputs):
                unavailable[name] = dio_events.REASON_INCOMPLETE
            elif value is INVALID:
                counter_gaps.append({"name": name, "hart": hart, "window": label})
            elif value is None:
                unavailable.setdefault(name, "no-boundary-snapshot")
            else:
                counters.setdefault(name, {})[hart] = value
        out: dict = {"counters": counters}
        if unavailable:
            out["unavailable"] = unavailable
        coverage = self.coverage(segments)
        if coverage is not None:
            out["counter_coverage"] = coverage
        partial = coverage is not None and coverage < 1
        for family, match, field in (("dram", DRAM_ENERGY.fullmatch, "dram_detailed_pj"),
                                     ("sram", SRAM_ROWS.__contains__, "sram_rows_detailed")):
            if self.incomplete(family, segments, used):
                reasons[family] = dio_events.REASON_INCOMPLETE
                for name in tuple(counters):
                    if match(name):
                        del counters[name]
                        unavailable[name] = dio_events.REASON_INCOMPLETE
                continue
            keys = [key for key in self.keys if match(key[0])]
            if not keys:
                continue
            values = [counters.get(name, {}).get(hart) for name, hart in keys]
            if None not in values:
                out[field] = sum(values)
                if family == "dram" and not partial:
                    out["dram_pj"] = out[field]
            if partial:
                reasons[family] = "partial-detail"
        if reasons:
            out["reasons"] = reasons
        if unavailable:
            out["unavailable"] = unavailable
        return out


def _handoffs(controls):
    """Tick ranges of CPU handoffs: from a `handoff` row to the switch's post-switch snapshot, which follows
    the `epoch_cpu` row of a `dio_switch` (whose closing snapshot has a close row) or else the `epoch` row."""
    out = []
    for i, (start, tick, base, replay, _) in enumerate(controls):
        if base != dio_events.HANDOFF:
            continue
        switch, end, positions = False, tick, [start]
        for pos, t, other, again, _ in controls[i + 1:]:
            if again != replay:
                continue
            if other == dio_events.HANDOFF:
                break
            if other.startswith(dio_events.CLOSE_PREFIX):
                positions.append(pos)
            switch |= other.startswith(dio_events.CLOSE_PREFIX)
            if other == dio_events.EPOCH_CPU or (other == dio_events.EPOCH and not switch):
                end = t
                positions.append(pos)
                break
        if end > tick:
            out.append((tick, end, positions))
    return out


class _Intervals:
    """A union of tick ranges with the measure of its overlap with [a, b]."""

    def __init__(self, ranges):
        merged = []
        for a, b in sorted(ranges):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        self.ranges = merged
        self.starts = [a for a, _ in merged]
        self.before = list(itertools.accumulate((b - a for a, b in merged), initial=0))

    def _upto(self, x):
        k = bisect_right(self.starts, x) - 1
        if k < 0:
            return 0
        a, b = self.ranges[k]
        return self.before[k] + min(x, b) - a

    def measure(self, a, b):
        return self._upto(b) - self._upto(a)

    def intersect(self, other):
        out, i, j = [], 0, 0
        while i < len(self.ranges) and j < len(other.ranges):
            a, b = max(self.ranges[i][0], other.ranges[j][0]), min(self.ranges[i][1], other.ranges[j][1])
            if a < b:
                out.append((a, b))
            if self.ranges[i][1] < other.ranges[j][1]:
                i += 1
            else:
                j += 1
        return _Intervals(out)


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
