"""Contracts for the layer planner and the SDK event clock it publishes."""

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "workloads/llama"), str(ROOT / "profiler")]

import dio_events
import layer_pass
from layer_merge import Unreconciled, measured_bounds, reconstruct
from layer_pass import equivalent
from layer_series import refine


def test_equal_and_reset_layers_have_distinct_payloads_and_warm_snapshots(tmp_path, monkeypatch):
    events = iter([("roi_begin", 0), ("step", 0), *(("layer", i) for i in [0, 1, 0, 0, 1]), ("roi_end", 0)])

    class Machine:
        payload: list
        retired, rocc = [0], 0
        gemmini = None
        lib = type("Lib", (), {"ffg_faults": staticmethod(lambda _: 0)})

        def run(self):
            kind, value = next(events)
            self.payload.append((0, kind, "dio." + kind, value))
            self.retired[0] += 100
            return {"why": "checkpoint"}

    monkeypatch.setattr(layer_pass, "Observer", lambda *args: Machine())
    monkeypatch.setattr(layer_pass, "snapshot", lambda m, h, path, n: path)
    monkeypatch.setattr(layer_pass, "release", lambda child, export: None)
    layer_pass.produce(None, None, None, tmp_path)
    windows = [json.loads(line) for line in (tmp_path / "windows.jsonl").read_text().splitlines()]
    assert [w["key"] for w in windows] == ["0.0", "0.1", "0.0~1", "0.0~2", "0.1~2"]
    assert [w["warm"] for w in windows] == [None, "0.0", "0.1", "0.0~1", "0.0~2"]
    assert windows[2]["end"] == "0.0@2" and windows[2]["source"] == "0.1"
    assert json.loads((tmp_path / "0.0~2.events").read_text()) == [[0, "layer", "dio.layer", 0]]


def test_layout_reports_functional_fault(tmp_path, monkeypatch):
    events = iter(("roi_begin", "step", "layer", "roi_end"))

    class Machine:
        payload: list
        retired, rocc = [0], 0
        gemmini = None
        lib = type("Lib", (), {"ffg_faults": staticmethod(lambda _: 24),
                               "ffg_last_fault": staticmethod(lambda _: b"DMA write failed")})

        def run(self):
            self.payload.append((0, next(events), "", 0))
            return {"why": "checkpoint"}

    monkeypatch.setattr(layer_pass, "Observer", lambda *args: Machine())
    with pytest.raises(layer_pass.Unsupported, match="functional device fault: DMA write failed"):
        layer_pass.produce(None, None, None, tmp_path, layout_only=True)


def test_matching_uses_each_hart_and_exact_command_count():
    donor = {"rocc": 3, "instructions": [1000, 5000, 0]}
    assert equivalent({"rocc": 3, "instructions": [1005, 4975, 0]}, donor)
    assert not equivalent({"rocc": 3, "instructions": [1006, 4994, 0]}, donor)
    assert not equivalent({"rocc": 4, "instructions": donor["instructions"]}, donor)
    assert not equivalent({"rocc": 3, "instructions": [1000, 5000, 1]}, donor)


def test_equal_closing_layer_must_reach_its_selected_occurrence(tmp_path):
    window = {"cut": None, "end": "3.5@2"}
    rows = [dio_events.Row(t, 0, k, f"dio.{k}", v, 0)
            for t, k, v in [(1, "roi_begin", 0), (2, "step", 3), (3, "layer", 5), (7, "layer", 5)]]
    path = tmp_path / dio_events.EVENTS
    dio_events.write(path, rows[:-1])
    with pytest.raises(Unreconciled, match="no detailed end"):
        measured_bounds(tmp_path, window)
    dio_events.write(path, rows)
    assert measured_bounds(tmp_path, window) == (1, 7)


def test_nonlinear_middle_requires_two_more_measurements_before_fill():
    series = [{"key": str(i)} for i in range(9)]
    ticks = {"0": 10, "4": 30, "8": 34}
    request = set()
    refine(series, 0, 8, ticks, request)
    assert request == {"2", "6"}
    refine(series, 0, 8, {**ticks, "2": 20, "6": 32}, set())
    assert series[1]["duration"] == 15
    assert series[7]["anchors"] == ["6", "8"]


@pytest.mark.parametrize("record_counters", [None, True, False])
def test_reused_window_keeps_target_metrics_and_honors_counter_setting(
    tmp_path: Path, record_counters: bool | None,
) -> None:
    seg = tmp_path / "seg"
    (seg / "layers").mkdir(parents=True)
    windows = []
    keys = ["0.0", "0.1", "0.0~1", "0.1~1"]
    for layer, donor in enumerate((0, 1, 1, 3)):
        key = keys[layer]
        final = layer == 3
        start = f"0.{layer % 2}" if layer else None
        end = None if final else f"0.{(layer + 1) % 2}"
        windows.append(dict(key=key, source=keys[donor], cut=start, end=end, step=0, layer=layer % 2,
                            rocc=1, instructions=[1000 + layer]))
        payload = [(0, "layer", "dio.layer", layer % 2), (0, "metric", "user.observation", 101 + layer)]
        if layer != donor:
            (seg / "layers" / f"{key}.events").write_text(json.dumps(payload))
            continue
        work = seg / key
        work.mkdir()
        if record_counters is not None:
            (work / "config.ini").write_text(f"[system.dio]\nrecord_counters={str(record_counters).lower()}\n")
        events = [(0, "roi_begin", "dio.roi", 0), (0, "step", "dio.step", 0)] if not layer else []
        events += [(0, *payload[0][1:]), (35, *payload[1][1:])]
        events += [(75, "roi_end", "dio.roi", 0) if final else (75, "layer", "dio.layer", (layer + 1) % 2)]
        dio_events.write(work / dio_events.EVENTS, [dio_events.Row(t, 0, k, n, v, 0) for t, k, n, v in events])
    for name in ("simout.txt", "simerr.txt", "config.json", "config.ini"):
        (seg / keys[-1] / name).touch()
    (seg / keys[-1] / "stats.txt").write_text("---------- Begin Simulation Statistics ----------\nsystem.clk_domain.clock 10\n")
    windows[0]["step0_baseline"] = {"instructions": [5], "rocc": 0}
    reconstruct(tmp_path, windows, dict.fromkeys((keys[0], keys[1], keys[3]), 75))
    rows = dio_events.parse(tmp_path / dio_events.EVENTS)
    assert [(r.tick, r.value) for r in rows if r.kind == "metric"] == [
        (35, 101), (110, 102), (185, 103), (260, 104)]
    counters = [(r.tick, r.name, r.value) for r in rows
                if r.kind == "counter" or r.name.startswith(dio_events.COUNTER_PREFIX)]
    with (tmp_path / "diollama-intervals.tsv").open() as stream:
        intervals = list(csv.DictReader(stream, delimiter="\t"))
    assert tuple(intervals[2][k] for k in ("begin", "end", "step", "layer", "kind", "source")) == (
        "150", "225", "0", "0", "reused", "0.1")
    assert [(r.tick, r.value) for r in rows if r.kind == "layer"] == [(0, 0), (75, 1), (150, 0), (225, 1)]
    if record_counters is False:
        assert counters == []
        assert all(not (w["step0_baseline"] or w["reason"] or w["mismatch_ticks"]) for w in intervals)
    else:
        assert counters == [
            (0, "dio.counter.insts", 0), (0, "dio.counter.gemmini_commands", 0),
            (300, "dio.counter.insts", 4006), (300, "dio.counter.gemmini_commands", 4),
        ]
        assert json.loads(intervals[0]["step0_baseline"]) == {
            "dio.counter.insts": {"0": 5}, "dio.counter.gemmini_commands": {"0": 0}}
    assert not dio_events.validate(rows)
