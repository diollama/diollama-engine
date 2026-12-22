"""Per-shard stats oracle (seg-energy.tsv), dio_exit closing rows and the expected-shard list of a segment merge."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "workloads/llama"), str(ROOT / "profiler")]

import dio_events
import layer_run
from fastforward import Machine, EVENT_KINDS, parse_markers
import npu_summary
import segments

C = "counter"


def test_cuts_and_checkpoints_select_occurrences_not_numeric_layer_order():
    rows = [dict(step=3, layer=i % 3, cut=f"3.{i % 3}" if i else None, instructions=[100])
            for i in range(9)]
    rows += [dict(step=4, layer=70, cut="4", instructions=[1])]
    steps, cuts, ends, checkpoints = segments.dio_plan(rows, 2, 4)
    assert steps == [3, 3, 3, 4]
    assert cuts == [None, "3.1", "3.2", "4"]
    assert ends == ["3.1@2", "3.2@2", "4", None]
    assert checkpoints == ["3.0@2", "3.1@2", "3.2"]
    machine = Machine.__new__(Machine)
    machine.step, machine.matches, machine.cur = 3, 0, 0
    machine.events, machine.markers = {}, []
    machine.pending = parse_markers(",".join(checkpoints))
    tag = EVENT_KINDS.index("layer") << 60
    assert [i for i in range(9) if machine.event(3 << 12, tag | i % 3)] == [3, 7, 8]
    # Balanced planning also spends the job budget across repeated passes.
    assert segments.dio_plan(rows, 3, 0)[0].count(3) == 3


def stats(blocks):
    text = ""
    for values in blocks:
        text += "\n---------- Begin Simulation Statistics ----------\n"
        text += "".join(f"{k} {v}\n" for k, v in {"system.clk_domain.clock": 1000, **values}.items())
        text += "---------- End Simulation Statistics   ----------\n"
    return text


def energy(*ranks):
    return {f"system.mem_ctrl.dram.rank{r}.totalEnergy": pj for r, pj in enumerate(ranks)}


def shard(work, events, blocks, simout):
    work.mkdir(parents=True)
    dio_events.write(work / dio_events.EVENTS, [dio_events.Row(t, h, k, n, v, 0) for t, h, k, n, v in events])
    (work / "stats.txt").write_text(stats(blocks))
    (work / "simout.txt").write_text(simout)


def first_shard(work):
    """Switches at 1000 (workbegin), exits at step 1 (tick 5000); the marker snapshot reads 2000 pJ and the
    exit's final dump settles 2009 pJ."""
    shard(work, [
        (1000, 0, "roi_begin", "dio.roi", 0), (1000, 0, C, "dio.counter.gemmini_macs", 7),
        (1000, 0, C, "dio.counter.dram_rank0_energy_pj", 50), (1000, 0, "step", "dio.step", 0),
        (3000, 0, "metric", "user.value", 1),
        (5000, 0, "step", "dio.step", 1), (5000, 0, C, "dio.counter.gemmini_macs", 4000),
        (5000, 0, C, "dio.counter.dram_rank0_energy_pj", 2000), (5000, 0, C, "dio.counter.detailed", 1),
        (5000, 1, "state", "dio.state.idle", 0),
    ], [{"finalTick": 1000, "system.gemmini.macs": 11, **energy(777)},
        {"finalTick": 5000, "system.gemmini.macs": 4000, **energy(2009)}],
        "DIOLLAMA switched to minor @ tick 1000\nExiting @ tick 5000 because dio exit (code 0)\n")


def last_shard(work):
    """Restored warm-up block to its cut at 9000, timed block past roi_end (12000) to process exit (20000)."""
    shard(work, [
        (9000, 0, "step", "dio.step", 1), (9000, 0, C, "dio.counter.dram_rank0_energy_pj", 0),
        (12000, 0, C, "dio.counter.dram_rank0_energy_pj", 2500), (12000, 0, "roi_end", "dio.roi", 0),
    ], [{"finalTick": 9000, **energy(555)}, {"finalTick": 20000, "system.gemmini.macs": 6000, **energy(3000)}],
        "DIOLLAMA switched to minor @ tick 9000\nExiting @ tick 20000 because exiting with last active thread context\n")


def sidecar(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_generated_profile_stats(tmp_path):
    first_shard(tmp_path / "seg/s0")
    last_shard(tmp_path / "seg/s1")
    path = tmp_path / "seg/s0/stats.txt"
    path.write_text(path.read_text().replace("system.gemmini.", "board.gemmini@abc."))
    segments.merge(tmp_path, [0, 1], [-1, 256], [256, -1], None, None)
    assert sidecar(tmp_path / segments.SEG_ENERGY)[0]["macs"] == "4000"
    assert segments.stat({"board.gemmini@abc.commands": 3}, "gemmini.commands") == 3
    assert segments.stat({"board.gemmini@abc.modelFaults": 1}, "gemmini.modelFaults") == 1


def test_sidecar_keeps_timed_blocks_and_tiles_the_merged_run(tmp_path):
    first_shard(tmp_path / "seg/s0")
    last_shard(tmp_path / "seg/s1")
    segments.merge(tmp_path, [0, 1], [-1, 256], [256, -1], None, None)
    rows = sidecar(tmp_path / segments.SEG_ENERGY)
    assert [(r["shard"], r["begin_tick"], r["end_tick"], r["begin_kind"], r["end_kind"]) for r in rows] == [
        ("0", "1000", "5000", "roi", "marker"), ("1", "5000", "16000", "cut", "exit")]
    # Warm-up blocks (777 pJ, 555 pJ) are not the shard's.
    assert [(r["macs"], r["dram_pj"]) for r in rows] == [("4000", "2009"), ("6000", "3000")]
    assert (rows[0]["roi_baseline_macs"], rows[0]["roi_baseline_dram_pj"]) == ("7", "50")
    assert rows[1]["roi_baseline_dram_pj"] == "" and rows[1]["drain_dram_pj"] == ""


def test_exit_closing_row_precedes_the_seam_epoch(tmp_path):
    first_shard(tmp_path / "seg/s0")
    last_shard(tmp_path / "seg/s1")
    segments.merge(tmp_path, [0, 1], [-1, 256], [256, -1], None, None)
    merged = dio_events.parse(tmp_path / dio_events.EVENTS)
    at = [(r.kind, r.name, r.value) for r in merged if r.tick == 5000 and r.kind != "state"]
    assert at == [
        (C, "dio.counter.gemmini_macs", 4000), (C, "dio.counter.dram_rank0_energy_pj", 2000),
        (C, "dio.counter.detailed", 1),
        (C, "dio.counter.close_step", 5000), (C, "dio.counter.detailed", 1),
        (C, "dio.counter.dram_rank0_energy_pj", 2009),
        (C, dio_events.EPOCH, 1), ("step", "dio.step", 1), (C, "dio.counter.dram_rank0_energy_pj", 0)]


def test_merge_keeps_counters_off_in_shards_and_merged_events(tmp_path: Path) -> None:
    first, last = tmp_path / "seg/s0", tmp_path / "seg/s1"
    shard(first, [(1000, 0, "roi_begin", "dio.roi", 0), (5000, 0, "step", "dio.step", 1)],
          [{"finalTick": 5000, **energy(2009)}],
          "DIOLLAMA switched to minor @ tick 1000\nExiting @ tick 5000 because dio exit (code 0)\n")
    shard(last, [(9000, 0, "step", "dio.step", 1), (12000, 0, "roi_end", "dio.roi", 0)],
          [{"finalTick": 12000, **energy(3000)}],
          "DIOLLAMA switched to minor @ tick 9000\nExiting @ tick 12000 because exiting\n")
    for work in (first, last):
        (work / "config.ini").write_text("[system.dio_events]\nrecord_counters=false\n")
    before = (first / dio_events.EVENTS).read_bytes()

    segments.merge(tmp_path, [0, 1], [-1, 256], [256, -1], None, None)

    assert (first / dio_events.EVENTS).read_bytes() == before
    assert [(r.kind, r.tick) for r in dio_events.parse(tmp_path / dio_events.EVENTS)] == [
        ("roi_begin", 1000), ("step", 5000), ("roi_end", 8000)]


def test_exit_closing_is_written_once(tmp_path):
    work = tmp_path / "s0"
    first_shard(work)
    assert segments.append_exit_closing(work)
    once = (work / dio_events.EVENTS).read_text()
    assert not segments.append_exit_closing(work)
    assert (work / dio_events.EVENTS).read_text() == once
    assert once.count("dio.counter.close_step") == 1


def test_exit_closing_follows_the_runners_close_group(tmp_path):
    """The runner closes the exit marker itself (2003 pJ, before the final dump); the settled 2009 still follows."""
    work = tmp_path / "s0"
    first_shard(work)
    rows = dio_events.parse(work / dio_events.EVENTS)
    rows += [dio_events.Row(5000, 0, C, "dio.counter.close_step", 5000, 0),
             dio_events.Row(5000, 0, C, "dio.counter.gemmini_macs", 4000, 0),
             dio_events.Row(5000, 0, C, "dio.counter.dram_rank0_energy_pj", 2003, 0),
             dio_events.Row(5000, 0, C, "dio.counter.detailed", 1, 0)]
    dio_events.write(work / dio_events.EVENTS, rows)
    assert segments.append_exit_closing(work)
    assert not segments.append_exit_closing(work)
    tail = [(r.name, r.value) for r in dio_events.parse(work / dio_events.EVENTS)[-7:]]
    assert tail == [("dio.counter.close_step", 5000), ("dio.counter.gemmini_macs", 4000),
                    ("dio.counter.dram_rank0_energy_pj", 2003), ("dio.counter.detailed", 1),
                    ("dio.counter.close_step", 5000), ("dio.counter.detailed", 1),
                    ("dio.counter.dram_rank0_energy_pj", 2009)]


def test_exit_closing_is_appended_when_the_snapshot_already_reads_the_settled_energy(tmp_path):
    """The runner's full group reads 2009 pJ, the same as the final dump: the settled group still follows it once."""
    work = tmp_path / "s0"
    first_shard(work)
    rows = dio_events.parse(work / dio_events.EVENTS)
    rows += [dio_events.Row(5000, 0, C, "dio.counter.close_step", 5000, 0),
             dio_events.Row(5000, 0, C, "dio.counter.gemmini_macs", 4000, 0),
             dio_events.Row(5000, 0, C, "dio.counter.dram_rank0_energy_pj", 2009, 0),
             dio_events.Row(5000, 0, C, "dio.counter.detailed", 1, 0)]
    dio_events.write(work / dio_events.EVENTS, rows)
    assert segments.append_exit_closing(work)
    once = (work / dio_events.EVENTS).read_bytes()
    assert not segments.append_exit_closing(work)
    assert (work / dio_events.EVENTS).read_bytes() == once
    tail = [(r.name, r.value) for r in dio_events.parse(work / dio_events.EVENTS)[-3:]]
    assert tail == [("dio.counter.close_step", 5000), ("dio.counter.detailed", 1),
                    ("dio.counter.dram_rank0_energy_pj", 2009)]


def test_shard_without_energy_lines_leaves_dram_empty(tmp_path):
    work = tmp_path / "s0"
    shard(work, [(100, 0, "layer", "dio.layer", 3)], [{"finalTick": 100, "system.gemmini.macs": 9}],
          "DIOLLAMA switched to minor @ tick 0\nExiting @ tick 100 because dio exit (code 0)\n")
    assert not segments.append_exit_closing(work)
    segments.write_seg_energy(tmp_path / "e.tsv", [segments.shard_energy(work, 0, 0, 0, 100, False, False)])
    (row,) = sidecar(tmp_path / "e.tsv")
    assert (row["macs"], row["dram_pj"], row["drain_dram_pj"]) == ("9", "", "")


def test_atomic_handoff_drain_is_taken_out(tmp_path):
    work = tmp_path / "s1"
    shard(work, [
        (9000, 0, "layer", "dio.layer", 2), (9000, 0, C, "dio.counter.detailed", 0),
        (9000, 0, C, "dio.counter.handoff", 1), (9000, 0, C, "dio.counter.epoch", 1),
        (9000, 0, C, "dio.counter.gemmini_macs", 0), (9000, 0, C, "dio.counter.dram_rank0_energy_pj", 0),
        (10000, 0, C, "dio.counter.detailed", 0), (10000, 0, C, dio_events.EPOCH_CPU, 1),
        (10000, 0, C, "dio.counter.detailed", 1), (10000, 0, C, "dio.counter.gemmini_macs", 300),
        (10000, 0, C, "dio.counter.dram_rank0_energy_pj", 15), (10000, 0, C, "dio.counter.dram_rank1_energy_pj", 5),
    ], [{"finalTick": 9000, **energy(400, 400)},
        {"finalTick": 30000, "system.gemmini.macs": 5300, **energy(1015, 5)}],
        "DIOLLAMA switched to minor @ tick 9000\nExiting @ tick 30000 because dio exit (code 0)\n")
    row = segments.shard_energy(work, 1, 9000, 9000, 30000, False, False)
    assert (row["macs"], row["dram_pj"], row["drain_macs"], row["drain_dram_pj"]) == (5000, 1000, 300, 20)


def test_expected_shards_without_summary_are_passed_as_missing(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(npu_summary, "merge_summaries",
                        lambda out, shards, missing=(): seen.update(shards=shards, missing=missing))
    first_shard(tmp_path / "seg/s0")
    (tmp_path / "seg/s0" / npu_summary.FILENAME).write_text("{}")
    last_shard(tmp_path / "seg/s2")
    # Shard 1 never ran; shard 2 ran without a summary.
    segments.merge(tmp_path, [0, 2], [-1, 256, 512], [256, 512, -1], None, None)
    assert [shift for _, shift in seen["shards"]] == [0]
    assert seen["missing"] == [(0.005, 0.005), (0.005, 0.016)]


def test_sampled_donors_get_closing_rows_and_sidecar(tmp_path, monkeypatch):
    windows = [dict(key="0.0", source="0.0", cut=None, end="0.1", warm=None, step=0, layer=0, rocc=1,
                    instructions=[10]),
               dict(key="0.1", source="0.1", cut="0.1", end=None, warm=None, step=0, layer=1, rocc=1,
                    instructions=[10])]
    done = SimpleNamespace(poll=lambda: 0, returncode=0)

    def fake_gem5(cmd, log, nice=0):
        if cmd[1].endswith("layer_pass.py"):
            Path(cmd[-1], "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in windows))
            return done
        work = Path(next(arg for arg in cmd if arg.startswith("--outdir=")).split("=", 1)[1])
        if work.name == "0.0":
            shard(work, [
                (0, 0, "roi_begin", "dio.roi", 0), (0, 0, C, "dio.counter.dram_rank0_energy_pj", 5),
                (0, 0, "step", "dio.step", 0), (0, 0, "layer", "dio.layer", 0),
                (75, 0, "layer", "dio.layer", 1), (75, 0, C, "dio.counter.dram_rank0_energy_pj", 2000),
            ], [{"finalTick": 75, "system.gemmini.macs": 40, **energy(2009)}],
                "DIOLLAMA switched to minor @ tick 0\nExiting @ tick 75 because dio exit (code 0)\n")
        else:
            shard(work, [(100, 0, "layer", "dio.layer", 1), (175, 0, "roi_end", "dio.roi", 0)],
                  [{"finalTick": 100, **energy(1)}, {"finalTick": 300, **energy(70)}],
                  "DIOLLAMA switched to minor @ tick 100\nExiting @ tick 300 because exiting\n")
        for name in ("simerr.txt", "config.json", "config.ini"):
            (work / name).touch()
        return done

    handed = {}
    real = layer_run.reconstruct

    def reconstruct(out, rows, ticks):
        handed["events"] = dio_events.parse(out / "seg/0.0" / dio_events.EVENTS)
        return real(out, rows, ticks)

    seen = {}
    monkeypatch.setattr(layer_run, "gem5", fake_gem5)
    monkeypatch.setattr(layer_run, "reconstruct", reconstruct)
    monkeypatch.setattr(npu_summary, "merge_summaries",
                        lambda out, shards, missing=(): seen.update(shards=shards, missing=missing))
    (tmp_path / "seg").mkdir()
    a = SimpleNamespace(outdir=str(tmp_path), gem5="gem5", runner="runner.py")
    progress = SimpleNamespace(set=lambda **_: None, started=lambda *_: None, ended=lambda _: None, windows={})
    assert layer_run.sampled_run(a, [], ["bench", "-m", "m.gguf"], tmp_path, tmp_path / "config.json", 2,
                                 progress, 0.0) == 0
    closing = [r for r in handed["events"] if r.name.startswith("dio.counter.close_")]
    assert [(r.tick, r.name, r.value) for r in closing] == [(75, "dio.counter.close_layer", 75)]
    assert [r.value for r in handed["events"] if r.name == "dio.counter.dram_rank0_energy_pj"] == [5, 2000, 2009]
    rows = sidecar(tmp_path / segments.SEG_ENERGY)
    assert [(r["shard"], r["begin_tick"], r["end_tick"], r["begin_kind"], r["end_kind"], r["dram_pj"])
            for r in rows] == [("0.0", "0", "75", "roi", "marker", "2009"), ("0.1", "100", "300", "cut", "exit", "70")]
    # Neither donor wrote a summary: both reconstructed windows are passed as missing.
    assert seen["missing"] == [(0.0, 0.000075), (0.000075, 0.00015)]


def test_progress_records_each_segment_and_writes_only_on_change(tmp_path, monkeypatch):
    clock = iter([100.0, 101.0, 105.0, 130.0])
    monkeypatch.setattr(segments.time, "time", lambda: next(clock))
    progress = segments.Progress(tmp_path, 2)
    progress.started("0.0", 0)
    progress.set(phase="segments", done=0, running=1, jobs=4)
    path = tmp_path / "progress.json"
    path.write_text("unchanged")
    progress.set(phase="segments", done=0, running=1, jobs=4)
    assert path.read_text() == "unchanged"
    progress.ended("0.0")
    progress.set(done=1, running=0)
    state = json.loads(path.read_text())
    assert state["since"] == {"load": 100.0, "segments": 105.0}
    assert state["windows"] == [{"key": "0.0", "step": 0, "start": 101.0, "end": 130.0}]
    assert (state["done"], state["running"], state["jobs"]) == (1, 0, 4)
