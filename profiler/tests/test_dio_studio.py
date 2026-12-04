"""Studio event projection tests, independent of Docker and the guest."""

import json
import sys
import unittest
from pathlib import Path
from shutil import copyfile
from subprocess import run
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "studio"))
import dio_events
import dio_studio
from analyze import HART_TID_BASE
from service.llamatimeline import read_timeline
from studio_timeline import write_timeline

FIXTURE = Path(__file__).with_name("fixtures") / "dio_studio"
PROMPT = "Once upon a time"


class DioStudioTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = dio_events.parse(FIXTURE / "diollama-events.tsv")
        self.simout = (FIXTURE / "simout.txt").read_text()

    def test_real_event_only_run(self) -> None:
        report, timeline = dio_studio.build(self.rows, self.simout, PROMPT)
        self.assertFalse(report["has_trace"])
        self.assertAlmostEqual(report["ttft_us"], 168587.207, places=6)
        self.assertAlmostEqual(report["tpot_us"], 36704.060, places=6)
        self.assertEqual([s["token"] for s in report["steps"]], [[365, None], [2354, None], [1497, None]])
        self.assertAlmostEqual(report["steps"][0]["us"], 168597.713)
        self.assertEqual(report["text"][:50], "Once upon a time, there was a little girl named Li")
        self.assertTrue(report["text"].endswith("Lily said"))
        self.assertEqual(report["table_basis"], "top_level_spans")
        self.assertEqual(report["tables"]["decode"]["op"]["quant.activation"]["count"], 86)
        self.assertEqual(timeline["steps"][0], [0.83, 168598.543, "prefill 0"])
        self.assertEqual(timeline["layers"][0], [1442.485, 29614.036, "L0"])
        self.assertEqual(timeline["end"], 242006.32)
        self.assertEqual(timeline["stages"]["quantize"][0], [1753.993, 2286.686, [], "quant.activation"])
        self.assertEqual(timeline["spans"][0],
                         {"name": "quant.activation", "hart": 0, "begin_us": 1753.993,
                          "end_us": 2286.686, "depth": 0})
        self.assertEqual(timeline["metrics"]["llama.token_id"], {"count": 3, "sum": 4216, "min": 365, "max": 2354})

    def test_trace_overlap_and_dma_match_event_clock(self) -> None:
        report, timeline = dio_studio.build(self.rows, self.simout, PROMPT, FIXTURE / "trace.json")
        row = report["tables"]["prefill"]["layer"][0]
        self.assertEqual(row["npu_busy_us"], 4)
        self.assertEqual(row["parked_us"], 1)
        self.assertEqual(row["DMA_READ_bytes"], 256)
        self.assertEqual(row["DMA_READ_requests"], 2)
        self.assertEqual(timeline["lanes"]["npu"], [[1754.45, 1758.45]])
        self.assertEqual(timeline["lanes"]["DMA_READ"], [[1756.45, 1758.45]])
        self.assertEqual(timeline["dma"], [[1756, 70], [1757, 128], [1758, 58]])
        self.assertEqual(timeline["dma_write"], [])
        self.assertEqual(timeline["lane_commands"], {"LOAD": [1], "EXECUTE": [1], "STORE": []})

    def test_op_tables_and_nested_quantization_with_tied_endpoints(self) -> None:
        rows = [
            dio_events.Row(tick * 10**6, hart, kind, name, value, i)
            for i, (tick, hart, kind, name, value) in enumerate([
                (10, 0, "roi_begin", "dio.roi", 0),
                (11, 0, "step", "dio.step", 0),
                (12, 0, "layer", "dio.layer", 3),
                (13, 0, "span_begin", "op.mul_mat", 0),
                (13, 0, "span_begin", "quant.activation", 0),
                (13, 0, "span_begin", "quant.exsia.local", 0),
                (14, 1, "span_begin", "worker", 0),
                (16, 0, "span_end", "quant.exsia.local", 0),
                (17, 1, "span_end", "worker", 0),
                (18, 0, "span_end", "quant.activation", 0),
                (18, 0, "span_end", "op.mul_mat", 0),
                (20, 0, "roi_end", "dio.roi", 0),
            ], 2)
        ]
        report, timeline = dio_studio.build(rows, "", "")
        self.assertEqual(report["table_basis"], "op_spans")
        self.assertEqual(set(report["tables"]["prefill"]["op"]), {"mul_mat"})
        layer = report["tables"]["prefill"]["layer"][3]
        self.assertEqual((layer["count"], layer["total_us"]), (1, 5))
        self.assertEqual(timeline["stages"]["quantize"],
                         [[3, 8, [["quant.exsia.local", 3, 3, 6]], "quant.activation"]])
        self.assertEqual([(s["hart"], s["depth"]) for s in timeline["spans"]], [(0, 0), (0, 1), (0, 2), (1, 0)])
        self.assertIsNone(report["ttft_us"])

    def test_each_outermost_quant_span_is_a_quantization_call(self) -> None:
        rows = [
            dio_events.Row(tick * 10**6, hart, kind, name, value, i)
            for i, (tick, hart, kind, name, value) in enumerate([
                (10, 0, "roi_begin", "dio.roi", 0),
                (11, 0, "step", "dio.step", 0),
                (12, 0, "span_begin", "op.mul_mat", 0),
                (12, 0, "span_begin", "quant.scale", 0),
                (14, 0, "span_end", "quant.scale", 0),
                (15, 0, "span_begin", "quant.activation", 0),
                (17, 0, "span_end", "quant.activation", 0),
                (17, 0, "span_begin", "npu.dequant", 0),
                (18, 0, "span_end", "npu.dequant", 0),
                (18, 0, "span_end", "op.mul_mat", 0),
                (20, 0, "roi_end", "dio.roi", 0),
            ], 2)
        ]
        _, timeline = dio_studio.build(rows, "", "")
        self.assertEqual(timeline["stages"]["quantize"],
                         [[2, 4, [], "quant.scale"], [5, 7, [], "quant.activation"]])

    def test_node_strip_follows_the_hart_that_runs_the_graph(self) -> None:
        # Hart 0 only issues accelerator commands; the graph's op spans run on hart 1.
        rows = [
            dio_events.Row(tick * 10**6, hart, kind, name, 0, i)
            for i, (tick, hart, kind, name) in enumerate([
                (10, 0, "roi_begin", "dio.roi"),
                (11, 0, "step", "dio.step"),
                (12, 1, "span_begin", "op.mul_mat"),
                (13, 0, "span_begin", "npu.issue"),
                (14, 0, "span_end", "npu.issue"),
                (15, 1, "span_end", "op.mul_mat"),
                (15, 1, "span_begin", "op.add"),
                (16, 1, "span_end", "op.add"),
                (20, 0, "roi_end", "dio.roi"),
            ], 2)
        ]
        _, timeline = dio_studio.build(rows, "", "")
        self.assertEqual([box[2] for box in timeline["nodes"]], ["op.mul_mat", "op.add"])

    def test_team_spans_label_core_activity_without_changing_logical_totals(self) -> None:
        rows = [
            dio_events.Row(tick * 1000, hart, kind, name, 0, i)
            for i, (tick, hart, kind, name) in enumerate([
                (0, 0, "roi_begin", "dio.roi"),
                (1, 0, "step", "dio.step"),
                (2, 0, "layer", "dio.layer"),
                (2, 2, "state", "dio.state.run"),
                (3, 1, "span_begin", "quant.activation"),
                (4, 1, "span_begin", "quant.activation.dio.team"),
                (4, 2, "span_begin", "quant.activation.dio.team"),
                (7, 1, "span_end", "quant.activation.dio.team"),
                (7, 2, "span_end", "quant.activation.dio.team"),
                (8, 1, "span_end", "quant.activation"),
                (10, 0, "roi_end", "dio.roi"),
            ], 2)
        ]
        baseline = [r for r in rows if r.name != "quant.activation.dio.team"]
        old_report, old_timeline = dio_studio.build(baseline, "", "", ticks_per_second=10**6)
        report, timeline = dio_studio.build(rows, "", "", ticks_per_second=10**6)
        with TemporaryDirectory() as temp:
            home = Path(temp)
            write_timeline(home, timeline)
            overview = read_timeline(home)["timeline"]

        self.assertEqual(report, old_report)
        self.assertEqual(timeline["stages"], old_timeline["stages"])
        self.assertEqual(timeline["nodes"], old_timeline["nodes"])
        self.assertEqual([span["name"] for span in overview["spans"] if span["hart"] == 2],
                         ["quant.activation"])
        profile = overview["core_profile"]
        stack = profile["stacks"].index(["run", "quant.activation"])
        self.assertAlmostEqual(sum(shares.get(str(stack), 0) for _, shares in profile["cores"]["2"]), 3000)

    def test_team_copy_inside_the_opening_span_is_not_repeated(self) -> None:
        team = "quant.activation" + dio_events.TEAM_SUFFIX
        rows = [
            dio_events.Row(tick * 10**6, hart, kind, name, 0, i)
            for i, (tick, hart, kind, name) in enumerate([
                (10, 0, "roi_begin", "dio.roi"),
                (11, 0, "step", "dio.step"),
                (12, 1, "span_begin", "quant.activation"),
                (13, 1, "span_begin", team),
                (13, 2, "span_begin", team),
                (15, 2, "span_end", team),
                (16, 1, "span_end", team),
                (17, 1, "span_end", "quant.activation"),
                (20, 0, "roi_end", "dio.roi"),
            ], 2)
        ]
        _, timeline = dio_studio.build(rows, "", "")
        self.assertEqual([(s["hart"], s["name"]) for s in timeline["spans"]],
                         [(1, "quant.activation"), (2, "quant.activation")])
        self.assertEqual(len(timeline["stages"]["quantize"]), 1)

    def test_incomplete_roi_is_not_published_as_measured(self) -> None:
        with self.assertRaisesRegex(dio_events.FormatError, "complete llama ROI"):
            dio_studio.build(self.rows[:-1], self.simout, PROMPT)

    def test_structure_labels_distinguish_same_op_across_detail_seam(self) -> None:
        with TemporaryDirectory() as temp:
            home = Path(temp)
            events = home / dio_events.EVENTS
            events.write_text(
                "tick\thart\tkind\tname\tvalue\n"
                "0\t0\troi_begin\tdio.roi\t0\n"
                "1\t0\tstep\tdio.step\t0\n"
                "2\t0\tlayer\tdio.layer\t5\n"
                "2\t0\tspan_begin\tdio.part.custom_block\t0\n"
                "9998\t0\tspan_begin\top.mul_mat\t0\n"
                "9998\t0\tspan_begin\tdio.node.left\t0\n"
                "10002\t0\tspan_end\tdio.node.left\t0\n"
                "10002\t0\tspan_end\top.mul_mat\t0\n"
                "10002\t0\tspan_begin\top.mul_mat\t0\n"
                "10002\t0\tspan_begin\tdio.node.right\t0\n"
                "10004\t0\tspan_end\tdio.node.right\t0\n"
                "10004\t0\tspan_end\top.mul_mat\t0\n"
                "10005\t0\tspan_end\tdio.part.custom_block\t0\n"
                "20000\t0\troi_end\tdio.roi\t0\n",
            )
            rows = dio_events.parse(events)
            self.assertEqual(dio_events.validate(rows), [])
            report, timeline = dio_studio.build(rows, "", "", ticks_per_second=10**6)
            write_timeline(home, timeline)
            overview = read_timeline(home)["timeline"]
            detail = read_timeline(home, "from=9999&to=10004")["timeline"]
        self.assertEqual(overview["parts"], [[2, 10005, "custom_block", 5]])
        self.assertEqual([row[5] for row in overview["nodes"]], ["left", "right"])
        self.assertEqual(detail["nodes"][0], [9999, 10002, "op.mul_mat", "op.mul_mat", 0, 9998, 10002, "left"])
        self.assertEqual(detail["nodes"][1], [10002, 10004, "op.mul_mat", "op.mul_mat", 0, "right"])
        self.assertEqual(report["part_totals_us"], {"prefill": {"custom_block": 10003}})
        self.assertEqual(report["tables"]["prefill"]["op"]["mul_mat"]["count"], 2)

    def test_part_after_last_layer_is_outside_layers(self) -> None:
        rows = [
            dio_events.Row(tick, 0, kind, name, value, i)
            for i, (tick, kind, name, value) in enumerate([
                (0, "roi_begin", "dio.roi", 0),
                (1, "step", "dio.step", 0),
                (2, "layer", "dio.layer", 0),
                (2, "span_begin", "dio.part.attn", 0),
                (5, "span_end", "dio.part.attn", 0),
                (6, "layer", "dio.layer", 1),
                (6, "span_begin", "dio.part.attn", 0),
                (9, "span_end", "dio.part.attn", 0),
                (10, "span_begin", "dio.part.output", 0),
                (14, "span_end", "dio.part.output", 0),
                (20, "roi_end", "dio.roi", 0),
            ], 2)
        ]
        _, timeline = dio_studio.build(rows, "", "", ticks_per_second=10**6)
        self.assertEqual(timeline["layers"], [[2, 6, "L0"], [6, 9, "L1"]])
        self.assertEqual(timeline["parts"], [[2, 5, "attn", 0], [6, 9, "attn", 1], [10, 14, "output", None]])

    def test_hart_activity_without_guest_spans_survives_overview_and_detail(self) -> None:
        rows = [
            dio_events.Row(tick, hart, kind, name, value, i)
            for i, (tick, hart, kind, name, value) in enumerate([
                (0, 0, "roi_begin", "dio.roi", 0),
                (10_005, 0, "sample", "dio.sample.duration_ticks", 10),
                (10_005, 1, "sample", "dio.sample.insts", 10),
                (10_005, 1, "sample", "dio.sample.active_ticks", 10),
                (10_015, 0, "sample", "dio.sample.duration_ticks", 10),
                (10_015, 1, "sample", "dio.sample.insts", 0),
                (10_015, 1, "sample", "dio.sample.active_ticks", 0),
                (10_020, 0, "sample", "dio.sample.duration_ticks", 5),
                (10_020, 1, "sample", "dio.sample.insts", 1),
                (10_020, 1, "sample", "dio.sample.active_ticks", 5),
                (100_000, 0, "roi_end", "dio.roi", 0),
            ], 2)
        ]
        report, timeline = dio_studio.build(rows, "", "", ticks_per_second=10**6)
        self.assertEqual(report["hart_busy_pct"], {1: 60})
        with TemporaryDirectory() as temp:
            home = Path(temp)
            write_timeline(home, timeline)
            overview = read_timeline(home)["timeline"]
            detail = read_timeline(home, "from=9998&to=10017")["timeline"]
        self.assertEqual(overview["lanes"]["harts"], {"1": [[9995, 10005, 1], [10005, 10020, 1 / 3]]})
        self.assertEqual(overview["lane_busy_us"]["harts"], {"1": 15})
        self.assertEqual(detail["lanes"]["harts"], {"1": [[9998, 10005, 1], [10005, 10015, 0], [10015, 10017, 1]]})
        self.assertEqual(detail["lane_busy_us"]["harts"], {"1": 9})

    def test_guest_preserves_inputs_on_failure_and_archives_events_on_success(self) -> None:
        repo = Path(__file__).resolve().parents[2]
        guest = repo / "app/studio/service/guest/llama_report.py"
        with TemporaryDirectory() as temp:
            home = Path(temp)
            plain = home / dio_events.EVENTS
            archive = plain.with_suffix(".tsv.gz")
            copyfile(FIXTURE / "diollama-events.tsv", plain)
            copyfile(FIXTURE / "trace.json", home / "trace.json")
            shard = home / "seg/s0/npu-view.json"
            shard.parent.mkdir(parents=True)
            shard.touch()
            blocked = home / "perfetto.json"
            blocked.mkdir()
            command = [sys.executable, str(guest), temp, str(repo / "profiler")]
            failed = run(command, capture_output=True, check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(b"IsADirectoryError", failed.stderr)
            self.assertTrue((home / "trace.json").exists())
            self.assertTrue(shard.exists())
            self.assertTrue(plain.exists())
            self.assertFalse(archive.exists())

            blocked.rmdir()
            run(command, capture_output=True, check=True)
            self.assertFalse((home / "trace.json").exists())
            self.assertFalse(shard.exists())
            self.assertFalse(plain.exists())
            self.assertEqual(dio_events.parse(archive), self.rows)
            run(command, capture_output=True, check=True)  # Report again using only the gzip artifact.

    def test_core_wait_overrides_run_and_idle_on_issuing_hart_and_lod_keeps_exact_totals(self) -> None:
        rows = [
            dio_events.Row(tick, hart, kind, name, 0, i)
            for i, (tick, hart, kind, name) in enumerate([
                (100, 0, "roi_begin", "dio.roi"),
                (100, 0, "state", "dio.state.run"),
                (100, 2, "state", "dio.state.run"),
                (10104, 2, "state", "dio.state.idle"),
                (100100, 0, "roi_end", "dio.roi"),
            ], 2)
        ]
        with TemporaryDirectory() as temp:
            home = Path(temp)
            trace = home / "trace.json"
            trace.write_text(json.dumps([
                {"ph": "X", "tid": HART_TID_BASE + 2, "name": "FENCE_WAIT", "ts": 10101, "dur": 6},
            ]))
            report, timeline = dio_studio.build(rows, "", "", trace, ticks_per_second=10**6)
            write_timeline(home, timeline)
            overview = read_timeline(home)["timeline"]
            detail = read_timeline(home, "from=9998&to=10008")["timeline"]

        self.assertEqual(report["core_states"], {
            "0": {"run_pct": 100, "wait_pct": 0, "idle_pct": 0},
            "2": {"run_pct": 10.001, "wait_pct": 0.006, "idle_pct": 89.993},
        })
        self.assertEqual(overview["lanes"]["cores"], {
            "0": [[0, 100000, "run"]], "2": [[0, 10000, "run"], [10000, 100000, "idle"]],
        })
        self.assertEqual(overview["lane_busy_us"]["cores"]["2"], {"run": 10001, "wait": 6, "idle": 89993})
        self.assertEqual(detail["lanes"]["cores"], {
            "0": [[9998, 10008, "run"]],
            "2": [[9998, 10001, "run"], [10001, 10007, "wait"], [10007, 10008, "idle"]],
        })
        self.assertEqual(detail["lane_busy_us"]["cores"]["2"], {"run": 3, "wait": 6, "idle": 1})

    def test_overview_profiles_a_span_emitting_core_by_state_and_open_spans(self) -> None:
        def span(name: str, depth: int, begin: int, end: int) -> dict:
            return {"name": name, "hart": 0, "depth": depth, "begin_us": begin, "end_us": end}

        timeline = {
            "end": 20_000, "steps": [[0, 20_000, "prefill 0"]], "layers": [], "nodes": [], "stages": {},
            "dma": [], "dma_bin_us": 1,
            "lanes": {"cores": {
                "0": [[0, 10_000, "run"], [10_000, 14_000, "wait"], [14_000, 20_000, "run"]],
                "1": [[0, 20_000, "idle"]],
            }},
            # The zero-length span opens nothing; siblings meet at 8002, inside a 5 us cell.
            "spans": [span("npu.issue", 0, 2_000, 18_000), span("inner", 1, 4_000, 8_002),
                      span("next", 1, 8_002, 9_000), span("empty", 1, 9_500, 9_500)],
        }
        with TemporaryDirectory() as temp:
            home = Path(temp)
            write_timeline(home, timeline)
            overview = read_timeline(home)["timeline"]
        profile = overview["core_profile"]
        self.assertEqual(profile["cell_us"], 5)
        self.assertEqual(list(profile["cores"]), ["0"])
        totals: dict[tuple[str, ...], float] = {}
        for _, cell in profile["cores"]["0"]:
            for stack, us in cell.items():
                key = tuple(profile["stacks"][int(stack)])
                totals[key] = totals.get(key, 0) + us
        self.assertEqual(totals, {
            ("run",): 4_000, ("run", "npu.issue"): 7_000, ("run", "npu.issue", "inner"): 4_002,
            ("run", "npu.issue", "next"): 998, ("wait", "npu.issue"): 4_000,
        })
        seam = dict(profile["cores"]["0"])[1600]
        self.assertEqual({tuple(profile["stacks"][int(stack)]): us for stack, us in seam.items()},
                         {("run", "npu.issue", "inner"): 2, ("run", "npu.issue", "next"): 3})
        self.assertEqual(overview["lane_busy_us"]["cores"]["0"], {"run": 16_000, "wait": 4_000, "idle": 0})

    def test_commands_per_interval_and_written_bytes_survive_overview_and_detail(self) -> None:
        timeline = {
            "end": 20_000, "steps": [[0, 20_000, "prefill 0"]], "layers": [], "nodes": [], "stages": {},
            # The first two intervals are closer than the overview's 5 us and the third crosses the chunk seam.
            "lanes": {"LOAD": [[100, 104], [106, 110], [9_996, 10_004], [15_000, 15_002]], "STORE": [],
                      "npu": [[100, 15_002]]},
            "lane_commands": {"LOAD": [3, 4, 8, 2], "STORE": []},
            "dma_bin_us": 1, "dma": [[9_999, 64], [10_000, 96], [10_001, 8]], "dma_write": [[10_000, 32], [10_001, 8]],
        }
        with TemporaryDirectory() as temp:
            home = Path(temp)
            write_timeline(home, timeline)
            overview = read_timeline(home)["timeline"]
            detail = read_timeline(home, "from=9998&to=15001")["timeline"]
            whole = read_timeline(home, "from=0&to=20000")["timeline"]
        self.assertEqual(overview["lanes"]["LOAD"], [[100, 110], [9_996, 10_004], [15_000, 15_002]])
        self.assertEqual(overview["lane_commands"], {"LOAD": [7, 8, 2], "STORE": []})
        self.assertEqual(overview["dma_bin_us"], 5)
        self.assertEqual(overview["dma"], [[1999, 64], [2000, 104]])
        self.assertEqual(overview["dma_write"], [[2000, 40]])
        # An interval the window cuts has its part of its commands, as if they were spread evenly over it.
        self.assertEqual(detail["lanes"]["LOAD"], [[9_998, 10_004], [15_000, 15_001]])
        self.assertEqual(detail["lane_commands"], {"LOAD": [6, 1], "STORE": []})
        self.assertEqual(detail["lanes"]["npu"], [[9_998, 15_001]])
        self.assertEqual(detail["dma"], timeline["dma"])
        self.assertEqual(detail["dma_write"], timeline["dma_write"])
        self.assertEqual((whole["lanes"], whole["lane_commands"]), (timeline["lanes"], timeline["lane_commands"]))
