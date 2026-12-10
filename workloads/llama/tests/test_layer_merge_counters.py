"""Donor-window counters in a sampled reconstruction, checked with the counter protocol's window rule
(profiler/dio_report.py) on the reconstructed stream."""

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "workloads/llama"), str(ROOT / "profiler")]

import dio_events
import dio_report
import layer_merge
import layer_pass
from layer_merge import measured_bounds, reconstruct

C = "counter"
M = "dio.counter.gemmini_macs"
D = "dio.counter.dram_rank0_energy_pj"
DET = dio_events.DETAILED
INSTS = "dio.counter.insts"
COMMANDS = "dio.counter.gemmini_commands"
MARKER_NAMES = {"roi_begin": "dio.roi", "roi_end": "dio.roi", "step": "dio.step", "layer": "dio.layer"}
ATTN, OUTPUT = "dio.part.attn", "dio.part.output"


def snap(t, macs, dram, detailed=1, insts=None):
    rows = [(t, 0, C, M, macs), (t, 0, C, D, dram), (t, 0, C, DET, detailed)]
    return rows + ([(t, 0, C, INSTS, insts)] if insts is not None else [])


def shard_rows(lo, opening, parts, closing, *, macs=0, dram=0, pre=0, tail=0, after=None, restored=False,
               insts=None):
    """A shard's rows from its opening markers at `lo` (each followed by its snapshot) to its closing marker.
    parts: [(name, macs, dram)], 100-tick hart-0 spans 10 ticks apart; dio.part.* edges carry snapshots.
    restored: the opening is atomic and a dio_switch hands off (closing rows, reset, 100-tick drain), after
    which counting restarts at macs 0 / dram 5. pre/tail: increments before the first part / after the last.
    after(t, macs, dram): rows written after the closing marker's snapshot."""
    rows, t = [], lo
    for kind, value in opening:
        rows += [(t, 0, kind, MARKER_NAMES[kind], value), *snap(t, macs, dram, 0 if restored else 1, insts)]
    if restored:
        kind = opening[-1][0]
        rows += [(t, 0, C, dio_events.HANDOFF, 1), (t, 0, C, f"dio.counter.close_{kind}", t),
                 *snap(t, macs, dram + 3, 0, insts), (t, 0, C, dio_events.EPOCH, 1), *snap(t, 0, 0, 0, insts)]
        t += 100
        macs, dram = 0, 5
        rows += [*snap(t, macs, dram, 0, insts), (t, 0, C, dio_events.EPOCH_CPU, 1), *snap(t, macs, dram, 1, insts)]
    macs, dram = macs, dram + pre
    for name, dm, dd in parts:
        part = name.startswith(dio_events.PART_PREFIX)
        t += 10
        rows += [(t, 0, "span_begin", name, 0), *(snap(t, macs, dram, insts=insts) if part else [])]
        t += 100
        macs, dram = macs + dm, dram + dd
        rows += [(t, 0, "span_end", name, 0), *(snap(t, macs, dram, insts=insts) if part else [])]
    t += 10
    dram += tail
    kind, value = closing
    if kind == "roi_end":
        rows += [*snap(t, macs, dram, insts=insts), (t, 0, "roi_end", "dio.roi", 0)]
    else:
        rows += [(t, 0, kind, MARKER_NAMES[kind], value), *snap(t, macs, dram, insts=insts)]
    return rows + (after(t, macs, dram) if after else [])


def todo7_closing(t, macs, dram, activity=False):
    """The rows segments.append_exit_closing adds at a dio_exit (after stopActivity's rows): +9 pJ settled."""
    rows = [(t, 0, "sample", dio_events.SAMPLE_DURATION, 50), (t, 1, "sample", dio_events.SAMPLE_INSTS, 5),
            (t, 1, "sample", dio_events.SAMPLE_ACTIVE, 10), (t, 1, "state", "dio.state.idle", 0)] if activity else []
    return rows + [(t, 0, C, "dio.counter.close_step", t), (t, 0, C, DET, 1), (t, 0, C, D, dram + 9)]


class Run:
    def __init__(self, out):
        self.out, self.seg = out, out / "seg"
        (self.seg / "layers").mkdir(parents=True)
        self.windows, self.ticks = [], {}

    def add(self, step, layer, cut, end, rows=None, source=None, names=None, instructions=(1000,), rocc=1, **extra):
        """A window measured from `rows` (its own shard) or reconstructed from `source` (or extra anchors)."""
        key = f"{step}.{layer}"
        w = dict(key=key, step=step, layer=layer, cut=cut, end=end, source=source or key, warm=None,
                 instructions=list(instructions), rocc=rocc, **extra)
        self.windows.append(w)
        if rows is not None:
            (self.seg / key).mkdir()
            dio_events.write(self.seg / key / dio_events.EVENTS, [dio_events.Row(*r, 0) for r in rows])
            lo, hi = measured_bounds(self.seg / key, w)
            self.ticks[key] = hi - lo
            return
        donor = next(x for x in self.windows if x["key"] == (extra.get("anchors") or [w["source"]])[0])
        _, _, kept, _ = layer_merge._slice(self.seg / donor["key"], donor)
        payload = [(r.hart, r.kind, (names or {}).get(r.name, r.name),
                    step if r.kind == "step" else layer if r.kind == "layer" else r.value)
                   for r in kept if r.kind not in ("sample", "state")]
        (self.seg / "layers" / f"{key}.events").write_text(json.dumps(payload))

    def build(self):
        last = self.seg / self.windows[-1]["key"]
        for name in ("simout.txt", "simerr.txt", "config.json", "config.ini"):
            (last / name).touch()
        (last / "stats.txt").write_text("---------- Begin Simulation Statistics ----------\n"
                                        "system.clk_domain.clock 1000\n")
        reconstruct(self.out, self.windows, self.ticks)
        with (self.out / "diollama-intervals.tsv").open() as f:
            sidecar = list(csv.DictReader(f, delimiter="\t"))
        return dio_events.parse(self.out / dio_events.EVENTS), sidecar


def standard(out, donor, reuses=2, names=None, layer0=((ATTN, 1, 10),), instructions=None):
    """Step 0: 0.0 (roi_begin, step 0, layer 0) and the donor 0.1 (layer 1 to step 1); steps 1..reuses: s.0
    (measured at step 1, reused after) and s.1 reusing 0.1; a final measured step closes at roi_end."""
    n = instructions or {}
    run = Run(out)
    run.add(0, 0, None, "0.1", shard_rows(0, [("roi_begin", 0), ("step", 0), ("layer", 0)], layer0, ("layer", 1)),
            instructions=n.get("0.0", (1000,)))
    run.add(0, 1, "0.1", "1", donor(10_000), instructions=n.get("0.1", (1000,)))
    for s in range(1, reuses + 1):
        if s == 1:
            run.add(1, 0, "1", "1.1", shard_rows(20_000, [("step", 1), ("layer", 0)], layer0, ("layer", 1),
                                                 macs=7, dram=70), instructions=n.get("1.0", (1000,)))
        else:
            run.add(s, 0, str(s), f"{s}.1", source="1.0", instructions=n.get(f"{s}.0", (1000,)))
        run.add(s, 1, f"{s}.1", str(s + 1), source="0.1", names=names, instructions=n.get(f"{s}.1", (1000,)))
    final = reuses + 1
    run.add(final, 0, str(final), None, shard_rows(40_000, [("step", final), ("layer", 0)], ((ATTN, 1, 10),),
                                                   ("roi_end", 0)), instructions=n.get(f"{final}.0", (1000,)))
    return run


def windows(rows, sidecar, key=(D, 0)):
    """The todo-4 rule's delta over each reconstructed interval."""
    cw = dio_report.CounterWindows(rows, True)
    return {w["source"] if w["kind"] == "detailed" else f'{w["step"]}.{w["layer"]}':
            cw.delta(key, [(int(w["begin"]), int(w["end"]))]) for w in sidecar}


def dram(record):
    return record["counters"].get(D, {}).get(0)


def part(step, name):
    return next(p for p in step["parts"] if p["part"] == name)


def test_reused_windows_carry_the_donor_deltas_and_parts(tmp_path):
    donor = lambda lo: shard_rows(lo, [("layer", 1)], [(ATTN, 30, 100), (OUTPUT, 10, 400)], ("step", 1))
    rows, sidecar = standard(tmp_path, donor).build()
    assert not dio_events.validate(rows)
    assert [w["kind"] for w in sidecar if w["layer"] == "1"] == ["detailed", "reused", "reused"]
    deltas = windows(rows, sidecar)
    assert [deltas[k] for k in ("0.1", "1.1", "2.1")] == [500, 500, 500]
    assert sum(deltas[k] for k in ("0.1", "1.1", "2.1")) == 1500
    assert [windows(rows, sidecar, (M, 0))[k] for k in ("0.1", "1.1", "2.1")] == [40, 40, 40]
    rep = dio_report.report(rows)
    assert rep["counter_gaps"] == []
    for step in rep["steps"][:3]:
        # The output part has its own snapshots, so its 400 pJ stays outside the measured layer.
        assert (dram(step["parts"][1]), dram(part(step, "output"))) == (100, 400)
        assert dram(step["layers"][1]) == 100 and dram(step["outside_layers"]) == 400
        assert dram(step) == 10 + 500


def test_increment_after_the_last_part_is_carried_by_each_reuse(tmp_path):
    donor = lambda lo: shard_rows(lo, [("layer", 1)], [(ATTN, 0, 0)], ("step", 1), tail=75)
    rows, sidecar = standard(tmp_path, donor).build()
    deltas = windows(rows, sidecar)
    assert [deltas[k] for k in ("0.1", "1.1", "2.1")] == [75, 75, 75]


@pytest.mark.parametrize("activity,reuses", [(True, 1), (False, 2)])
def test_exit_closing_rows_count_once_per_window(tmp_path, activity, reuses):
    donor = lambda lo: shard_rows(lo, [("layer", 1)], [(ATTN, 0, 0)], ("step", 1), dram=2000,
                                  after=lambda t, m, d: todo7_closing(t, m, d, activity))
    rows, sidecar = standard(tmp_path / "run", donor, reuses).build()
    deltas = windows(rows, sidecar)
    assert [deltas[k] for k in ["0.1", *(f"{s}.1" for s in range(1, reuses + 1))]] == [9] * (reuses + 1)
    assert dio_report.report(rows)["counter_gaps"] == []
    # Non-counter rows are those of a reconstruction without any donor counters (the pre-change output).
    plain = standard(tmp_path / "plain", lambda lo: [r for r in donor(lo) if r[2] != C], reuses)
    for w in plain.windows:
        path = plain.seg / w["key"] / dio_events.EVENTS
        if path.is_file():
            dio_events.write(path, [r for r in dio_events.parse(path) if r.kind != C])
    expected, _ = plain.build()
    assert [r[:5] for r in rows if r.kind != C] == [r[:5] for r in expected if r.kind != C]
    assert not any(r.kind == "sample" for r in rows)


@pytest.mark.parametrize("modeled", [False, True])
def test_close_row_is_rebound_to_the_target_closing_marker(tmp_path, modeled):
    def donor(lo):
        def after(t, m, d):
            # (q): another hart's span sits between the marker snapshot and the close row.
            return [(t, 1, "span_begin", "op.other", 0), (t, 0, C, "dio.counter.close_layer", t), (t, 0, C, DET, 1),
                    (t, 0, C, D, d + 9)]
        return shard_rows(lo, [("layer", 1)], [(ATTN, 0, 20)], ("layer", 2), dram=2000, after=after)

    run = Run(tmp_path)
    run.add(0, 0, None, "0.1", shard_rows(0, [("roi_begin", 0), ("step", 0), ("layer", 0)], [(ATTN, 0, 5)],
                                          ("layer", 1)))
    run.add(0, 1, "0.1", "0.2", donor(10_000))
    span = run.ticks["0.1"]
    if modeled:
        run.add(0, 2, "0.2", "1", anchors=["0.1", "0.1"], duration=2 * span)
    else:
        run.add(0, 2, "0.2", "1", source="0.1")
    run.add(1, 0, "1", None, shard_rows(40_000, [("step", 1), ("layer", 0)], [(ATTN, 0, 1)], ("roi_end", 0)))
    rows, sidecar = run.build()
    step1 = next(r.tick for r in rows if r.kind == "step" and r.value == 1)
    layer2 = next(r.tick for r in rows if r.kind == "layer" and r.value == 2)
    closes = [(r.name, r.value) for r in rows if r.name.startswith(dio_events.CLOSE_PREFIX)]
    assert closes == [("dio.counter.close_layer_replay", layer2), ("dio.counter.close_step_replay", step1)]
    assert int(sidecar[2]["end"]) - int(sidecar[2]["begin"]) == (2 if modeled else 1) * span
    deltas = windows(rows, sidecar)
    assert (deltas["0.1"], deltas["0.2"]) == (29, 29)
    rep = dio_report.report(rows)
    assert [dram(x) for x in rep["steps"][0]["layers"]] == [5, 29, 29] and dram(rep["steps"][0]) == 63


def test_modeled_window_carries_its_source_duration(tmp_path):
    run = Run(tmp_path)
    run.add(0, 0, None, "0.1", shard_rows(0, [("roi_begin", 0), ("step", 0), ("layer", 0)], [(ATTN, 0, 5)],
                                          ("layer", 1)))
    anchor = shard_rows(10_000, [("layer", 1)], [(ATTN, 0, 5)], ("layer", 2))
    span = anchor[-1][0] - anchor[0][0]
    run.add(0, 1, "0.1", "0.2", [(10_000 + (t - 10_000) * 490_000_000 // span, *r) for t, *r in anchor])
    run.add(0, 2, "0.2", "1", anchors=["0.1", "0.1"], duration=510_000_000)
    run.add(1, 0, "1", None, shard_rows(600_000_000, [("step", 1), ("layer", 0)], [(ATTN, 0, 1)], ("roi_end", 0)))
    _, sidecar = run.build()
    modeled = sidecar[2]
    assert modeled["kind"] == "modeled"
    assert (int(modeled["source_ticks"]), int(modeled["end"]) - int(modeled["begin"])) == (490_000_000, 510_000_000)


@pytest.mark.parametrize("target,repeating", [("dio.part.gate", False), ("dio.part.mlp", True)])
def test_target_part_edge_without_a_donor_snapshot(tmp_path, target, repeating):
    donor = lambda lo: shard_rows(lo, [("layer", 1)], [(ATTN, 0, 100), ("op.x", 0, 200), (OUTPUT, 0, 400)], ("step", 1))
    run = standard(tmp_path, donor, reuses=1, names={"op.x": target},
                   layer0=((ATTN, 1, 10), ("dio.part.mlp", 0, 3)))
    rows, sidecar = run.build()
    reuse = sidecar[3]
    edges = [r.tick for r in rows if r.name == target and r.kind in ("span_begin", "span_end")
             and int(reuse["begin"]) <= r.tick <= int(reuse["end"])]
    assert len(edges) == 2
    assert (reuse["reason"], reuse["mismatch_ticks"]) == ("donor-boundary-mismatch", ",".join(map(str, edges)))
    assert all(w["reason"] == "" for i, w in enumerate(sidecar) if i != 3)
    deltas = windows(rows, sidecar)
    assert deltas["1.1"] == deltas["0.1"] == 700
    rep = dio_report.report(rows)
    assert rep["counter_gaps"] == []
    step0, step1 = rep["steps"][:2]
    mismatched = [p for p in step1["parts"] if p["part"] == target.removeprefix(dio_events.PART_PREFIX)][-1]
    assert dram(mismatched) is None and D in mismatched["unavailable"]
    assert dram(step1) == dram(step0) == 13 + 700
    layer = step1["layers"][1]
    if repeating:
        # The missing snapshot ends the layer's last repeating part: the layer and Outside have no value.
        assert dram(layer) is None and D in layer["unavailable"]
        assert dram(step1["outside_layers"]) is None and D in step1["outside_layers"]["unavailable"]
    else:
        assert dram(layer) == dram(step0["layers"][1]) == 100
        assert dram(step1["outside_layers"]) == dram(step0["outside_layers"]) == 3 + 200 + 400


def test_sampled_steps_keep_target_counts_and_donor_energy(tmp_path):
    # A restored donor: atomic opening, a handoff with its own epochs and a drain, then 50 pJ before its first part.
    donor = lambda lo: shard_rows(lo, [("layer", 1)], [(ATTN, 30, 100), (OUTPUT, 10, 400)], ("step", 1),
                                  macs=11, dram=900, pre=50, restored=True, insts=77)
    counts = {"0.0": (1000,), "0.1": (2000,), "1.0": (3000,), "1.1": (2008,), "2.0": (3010,), "2.1": (1992,),
              "3.0": (500,)}
    run = standard(tmp_path, donor, instructions=counts)
    run.windows[0]["step0_baseline"] = {"instructions": [10], "rocc": 1}
    rows, sidecar = run.build()
    # Only target-derived counts sit directly before a step row at its tick (how dio_report tells a reconstruction).
    for i, r in enumerate(rows):
        j = i - 1
        while r.kind == "step" and rows[j].tick == r.tick and rows[j].kind == C:
            assert rows[j].name in (INSTS, COMMANDS)
            j -= 1
    # Each epoch segment continues from the running reconstructed value, so a clean donor needs no rebase.
    assert not any(r.name.startswith(dio_events.REBASE_PREFIX) for r in rows)
    epochs = [i for i, r in enumerate(rows) if r.name == "dio.counter.epoch_replay"]
    assert len(epochs) == 3
    for i in epochs:
        before = next(r.value for r in reversed(rows[:i]) if r.name == D)
        assert next(r.value for r in rows[i:] if r.name == D) == before
    # Donor CPU counters are not replayed; target counts are written exactly as before (at step and roi_end rows).
    insts = [(r.tick, r.value) for r in rows if r.name == INSTS]
    marks = [r.tick for r in rows if r.kind in ("step", "roi_end")]
    assert [t for t, _ in insts] == marks and [v for _, v in insts] == [0, 3000, 8008, 13010, 13510]
    baseline = json.loads(sidecar[0]["step0_baseline"])
    assert baseline == {INSTS: {"0": 10}, COMMANDS: {"0": 1}} and all(w["step0_baseline"] == "" for w in sidecar[1:])
    rep = dio_report.report(rows, step0_baseline={k: {int(h): v for h, v in x.items()} for k, x in baseline.items()})
    assert rep["counter_gaps"] == []
    assert [s["counters"][INSTS][0] for s in rep["steps"]] == [2990, 5008, 5002, 500]
    assert [s["counters"][COMMANDS][0] for s in rep["steps"]] == [1, 2, 2, 1]
    assert rep["e2e"]["counters"][INSTS][0] == 13510
    deltas = windows(rows, sidecar)
    cw = dio_report.CounterWindows(rows, True)
    for w in sidecar[1::2][:3]:
        assert deltas[w["source"] if w["kind"] == "detailed" else f'{w["step"]}.1'] == 550
        assert cw.coverage([(int(w["begin"]), int(w["end"]))]) == 1
    for step in rep["steps"][:3]:
        layer = step["layers"][1]
        assert INSTS not in layer["counters"] and layer["unavailable"][INSTS] == "sampled-step-only"
        assert part(step, "output")["unavailable"][COMMANDS] == "sampled-step-only"
    assert [dram(s["layers"][1]) for s in rep["steps"][1:3]] == [150, 150]


@pytest.mark.parametrize("readings", [(100, 130, 5), (100, 100, 50)])
def test_damaged_donor_is_replayed_unsigned_and_reported_as_a_gap(tmp_path, readings):
    first, mid, last = readings
    donor = lambda lo: shard_rows(lo, [("layer", 1)], [(ATTN, 0, mid - first), (OUTPUT, 40, last - mid)],
                                  ("step", 1), dram=first)
    rows, sidecar = standard(tmp_path, donor, layer0=((ATTN, 1, 20),)).build()
    assert all(r.value >= 0 for r in rows)
    rebases = [i for i, r in enumerate(rows) if r.name == "dio.counter.rebase_dram_rank0_energy_pj"]
    # A rebase is written only where an offset value would be negative (after the 20 pJ of layer 0 here).
    assert rebases and rows[rebases[0]].tick < next(r.tick for r in rows if r.kind == "step" and r.value == 1)
    for i in rebases:
        after = [r.value for r in rows[i + 1:] if r.name == D][:2]
        assert after == [mid, last]
    rep = dio_report.report(rows)
    gaps = {(g["name"], g["window"]) for g in rep["counter_gaps"]}
    for step in rep["steps"][:3]:
        label = f"step:{step['step']}"
        # The pair before the decrease keeps its value; the windows holding the decrease have none.
        assert dram(step["parts"][1]) == mid - first
        output = part(step, "output")
        assert dram(output) is None and output["counters"][M][0] == 40
        assert (D, f"{label}/part:output@{output['begin_tick']}") in gaps
        assert (D, label) in gaps and dram(step) is None
        # A clean neighbour (layer 0) keeps its value.
        assert dram(step["layers"][0]) == 20
    assert all(name == D for name, _ in gaps)


class FakeMachine:
    """The layer pass's view of libriscv: one stop per coordinator marker."""

    script = [("roi_begin", 0, 5, 0), ("step", 0, 15, 1), ("layer", 0, 20, 1), ("layer", 1, 60, 3),
              ("roi_end", 0, 100, 4)]

    def __init__(self, *args):
        self.retired, self.rocc, self.payload = [0], 0, []
        self.steps = iter(self.script)
        self.lib = type("Lib", (), {"ffg_faults": staticmethod(lambda _: 0)})()
        self.gemmini = None

    def run(self):
        kind, value, retired, rocc = next(self.steps)
        self.retired, self.rocc = [retired], rocc
        self.payload.append((0, kind, "dio." + kind, value))
        return {"why": "checkpoint"}


def test_layer_pass_records_the_counts_before_step_0(tmp_path, monkeypatch):
    monkeypatch.setattr(layer_pass, "Observer", FakeMachine)
    monkeypatch.setattr(layer_pass, "snapshot", lambda *a: None)
    monkeypatch.setattr(layer_pass, "release", lambda *a: None)
    layer_pass.produce("home", "bench", "config", tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "windows.jsonl").read_text().splitlines()]
    assert [(w["key"], w["instructions"], w["rocc"]) for w in rows] == [("0.0", [55], 3), ("0.1", [40], 1)]
    assert rows[0]["step0_baseline"] == {"instructions": [10], "rocc": 1} and "step0_baseline" not in rows[1]
