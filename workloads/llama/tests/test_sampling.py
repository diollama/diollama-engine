"""Contracts for the layer planner and the SDK event clock it publishes."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "workloads/llama"), str(ROOT / "profiler")]

import dio_events
from layer_merge import reconstruct
from layer_pass import equivalent
from layer_series import refine


def test_matching_uses_each_hart_and_exact_command_count():
    donor = {"rocc": 3, "instructions": [1000, 5000, 0]}
    assert equivalent({"rocc": 3, "instructions": [1005, 4975, 0]}, donor)
    assert not equivalent({"rocc": 3, "instructions": [1006, 4994, 0]}, donor)
    assert not equivalent({"rocc": 4, "instructions": donor["instructions"]}, donor)
    assert not equivalent({"rocc": 3, "instructions": [1000, 5000, 1]}, donor)


def test_nonlinear_middle_requires_two_more_measurements_before_fill():
    series = [{"key": str(i)} for i in range(9)]
    ticks = {"0": 10, "4": 30, "8": 34}
    request = set()
    refine(series, 0, 8, ticks, request)
    assert request == {"2", "6"}
    refine(series, 0, 8, {**ticks, "2": 20, "6": 32}, set())
    assert series[1]["duration"] == 15
    assert series[7]["anchors"] == ["6", "8"]


def test_reused_window_has_target_metric_and_unscaled_donor_ticks(tmp_path: Path):
    seg = tmp_path / "seg"
    (seg / "layers").mkdir(parents=True)
    windows = []
    for layer, donor in enumerate((0, 1, 1, 3)):
        key = f"0.{layer}"
        final = layer == 3
        start = f"0.{layer}" if layer else None
        end = None if final else f"0.{layer + 1}"
        windows.append(dict(key=key, source=f"0.{donor}", cut=start, end=end, step=0, layer=layer,
                            rocc=1, instructions=[1000 + layer]))
        payload = [(0, "layer", "dio.layer", layer), (0, "metric", "user.observation", 101 + layer)]
        if layer != donor:
            (seg / "layers" / f"{key}.events").write_text(json.dumps(payload))
            continue
        work = seg / key
        work.mkdir()
        events = [(0, "roi_begin", "dio.roi", 0), (0, "step", "dio.step", 0)] if not layer else []
        events += [(0, *payload[0][1:]), (35, *payload[1][1:])]
        events += [(75, "roi_end", "dio.roi", 0) if final else (75, "layer", "dio.layer", layer + 1)]
        dio_events.write(work / dio_events.EVENTS, [dio_events.Row(t, 0, k, n, v, 0) for t, k, n, v in events])
    for name in ("simout.txt", "simerr.txt", "config.json", "config.ini"):
        (seg / "0.3" / name).touch()
    (seg / "0.3/stats.txt").write_text("---------- Begin Simulation Statistics ----------\nsystem.clk_domain.clock 10\n")
    reconstruct(tmp_path, windows, {"0.0": 75, "0.1": 75, "0.3": 75})
    rows = dio_events.parse(tmp_path / dio_events.EVENTS)
    assert [(r.tick, r.value) for r in rows if r.kind == "metric"] == [
        (35, 101), (110, 102), (185, 103), (260, 104)]
    assert not dio_events.validate(rows)
    assert "150\t225\t0\t2\treused\t0.1" in (tmp_path / "diollama-intervals.tsv").read_text()
