"""Studio event projection tests, independent of Docker and the guest."""

import hashlib
import itertools
import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from subprocess import run
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "studio"))
import dio_events
import dio_report
import dio_studio
import llama_breakdown
from analyze import HART_TID_BASE
from service.llamatimeline import read_timeline
from studio_timeline import write_timeline

FIXTURE = Path(__file__).with_name("fixtures") / "dio_studio"
PROMPT = "Once upon a time"


TPS = 10**6  # one tick per microsecond, the trace's clock


def structure_layout(scales=(1, 1, 2), *, output=True, ops=True, states=True):
    """Events and trace of steps with two layers (parts attn: node q_proj = op.mul_mat with nested quant.scale in
    quant.activation, then npu.submit, then op.add; ffn: node ffn_up = op.mul_mat) and an output part (lm_head)
    after the last layer. npu.issue runs on hart 2 at the end of q_proj's mul_mat. Layer L of a step with scale k
    takes k * (L + 1) ticks per stage. The NPU is busy (and hart 0 waits) for two stages inside npu.submit; hart 1
    runs beside layer 1's mul_mat only. Returns (rows, trace events)."""
    rows, trace = [(0, 0, "roi_begin", "dio.roi", 0)], [{"ph": "M", "name": "thread_name", "tid": 2,
                                                           "args": {"name": "EXECUTE"}}]
    if states:
        rows += [(0, 0, "state", "dio.state.run", 0), (0, 1, "state", "dio.state.idle", 0)]

    def span(a, b, name, hart=0):
        return [(a, hart, "span_begin", name, 0), (b, hart, "span_end", name, 0)]

    def op(a, b, name, node, inner=()):
        if not ops:
            return [*span(a, b, "dio.node." + node)]
        return [(a, 0, "span_begin", "op." + name, 0), (a, 0, "span_begin", "dio.node." + node, 0), *inner,
                (b, 0, "span_end", "dio.node." + node, 0), (b, 0, "span_end", "op." + name, 0)]

    t = 10
    for step, k in enumerate(scales):
        rows.append((t, 0, "step", "dio.step", step))
        for layer in (0, 1):
            kk = k * (layer + 1)
            mm = t + 2
            rows += [(t, 0, "layer", "dio.layer", layer), (t + 1, 0, "span_begin", "dio.part.attn", 0)]
            rows += op(mm, mm + 7 * kk, "mul_mat", "q_proj", [
                (mm, 0, "span_begin", "quant.activation", 0), *span(mm, mm + kk, "quant.scale"),
                (mm + 2 * kk, 0, "span_end", "quant.activation", 0), *span(mm + 2 * kk, mm + 5 * kk, "npu.submit")])
            rows += span(mm + 5 * kk, mm + 6 * kk, "npu.issue", 2)
            if states and layer == 1:
                rows += [(mm, 1, "state", "dio.state.run", 0), (mm + 7 * kk, 1, "state", "dio.state.idle", 0)]
            rows += op(mm + 7 * kk, mm + 8 * kk, "add", "q_proj")
            ffn = mm + 8 * kk + 1
            rows += [(ffn, 0, "span_end", "dio.part.attn", 0), (ffn, 0, "span_begin", "dio.part.ffn", 0)]
            rows += op(ffn + 1, ffn + 1 + 4 * kk, "mul_mat", "ffn_up")
            rows.append((ffn + 2 + 4 * kk, 0, "span_end", "dio.part.ffn", 0))
            trace += [{"ph": "X", "name": "compute", "tid": 2, "ts": mm + 3 * kk, "dur": 2 * kk},
                      {"ph": "X", "name": "fence", "tid": 16, "ts": mm + 3 * kk, "dur": 2 * kk},
                      {"ph": "b", "name": "DMA_READ", "id": f"r{step}{layer}", "ts": mm + 3 * kk,
                       "args": {"bytes": 256 * kk, "requests": 1}},
                      {"ph": "e", "name": "DMA_READ", "id": f"r{step}{layer}", "ts": mm + 4 * kk}]
            t = ffn + 3 + 4 * kk
        if output:
            rows += span(t + 1, t + 7, "dio.part.output")[:1] + op(t + 2, t + 6, "mul_mat", "lm_head") + \
                span(t + 1, t + 7, "dio.part.output")[1:]
            t += 8
    rows.append((t + 2, 0, "roi_end", "dio.roi", 0))
    rows.sort(key=lambda r: r[0])  # stable: same-tick rows keep their written order
    return [dio_events.Row(*r, i) for i, r in enumerate(rows, 2)], trace


class DioStudioTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = dio_events.parse(FIXTURE / "diollama-events.tsv")
        self.simout = (FIXTURE / "simout.txt").read_text()

    def test_real_event_only_run(self) -> None:
        report, timeline = dio_studio.build(self.rows, self.simout, PROMPT)
        self.assertEqual(report["counter_integrity"], "unverified")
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

    def test_generated_tracks_in_published_report_and_timeline(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            for path in FIXTURE.iterdir():
                copyfile(path, home / path.name)
            trace = home / "trace.json"
            events = json.loads(trace.read_text())
            events.extend([{"ph": "M", "name": "thread_name", "tid": i,
                            "args": {"name": name, "unit_id": i, "kind": kind}}
                           for i, name, kind in [(6, "shift", "stage"), (7, "requant", "command")]])
            events.append({"ph": "X", "name": "shift", "tid": 6, "ts": 1013773, "dur": 2})
            trace.write_text(json.dumps(events))
            dio_studio.write_reports(home, "")
            report = json.loads((home / "report.json").read_text())
            timeline = read_timeline(home)["timeline"]
            detail = read_timeline(home, "from=1754&to=1758")["timeline"]
            self.assertEqual(report["npu_tracks"]["shift"]["count"], 1)
            self.assertEqual(report["npu_tracks"]["requant"]["count"], 0)
            self.assertEqual(timeline["npu_tracks"]["shift"]["kind"], "stage")
            for data in (timeline, detail):
                self.assertEqual(data["lanes"]["shift"], [[1755.45, 1757.45]])
                self.assertEqual(data["lanes"]["requant"], [])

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



# sha256 of json.dumps(report["tables"], sort_keys=True, separators=(",", ":")) for structure_layout() before
# report schema 2 (profiler/dio_studio.py at 05ad39a), with and without its trace.
LEGACY_TABLES = {"trace": "fde2e69ddd6890a244d7fa1403f04dd739a959360094fb0f9d61e6c91eb676c8",
                 "notrace": "064f75b3704213ca0cb0442ff357949ba6dc25f06e428017767dfe9fdad4f192"}
SCHEMA_1_KEYS = {"format", "schema_version", "has_trace", "metrics", "meta", "steps", "tables", "table_basis",
                 "slowest", "text", "roi", "e2e", "counter_gaps", "ttft_us", "tpot_us", "tokens", "spans"}


def events(*rows):
    """Rows from (tick, hart, kind, name[, value]) tuples; ticks are microseconds at TPS."""
    return [dio_events.Row(r[0], r[1], r[2], r[3], r[4] if len(r) > 4 else 0, i) for i, r in enumerate(rows, 2)]


def spans(*items):
    """(begin, end, name[, hart]) -> begin and end rows, in tick order."""
    out = []
    for a, b, name, *rest in items:
        hart = rest[0] if rest else 0
        out += [(a, hart, "span_begin", name), (b, hart, "span_end", name)]
    return out


def ordered(*groups):
    """Rows in tick order; at one tick span ends come first, otherwise the written order holds."""
    rows = [row for group in groups for row in group]
    rows.sort(key=lambda r: (r[0], r[2] != "span_end"))
    return events(*rows)


class StructureTest(unittest.TestCase):

    def build(self, rows, trace=None):
        if trace is None:
            return dio_studio.build(rows, "", "", ticks_per_second=TPS)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "trace.json"
            path.write_text(json.dumps(trace))
            return dio_studio.build(rows, "", "", path, ticks_per_second=TPS)

    def layout(self, **kwargs):
        rows, trace = structure_layout(**kwargs)
        return rows, trace, self.build(rows, trace)[0]

    @staticmethod
    def find(rows, **keys):
        found = [row for row in rows if all(row.get(k) == v for k, v in keys.items())]
        assert len(found) == 1, (keys, found)
        return found[0]

    def test_rows_are_keyed_by_layer_part_node_op_and_conserve_step_time(self) -> None:
        rows, _, report = self.layout()
        self.assertEqual(report["schema_version"], 2)
        self.assertLessEqual(SCHEMA_1_KEYS, set(report))
        decode = report["structure"]["decode"]
        self.assertEqual([(r["layer"], r["part"], r["node"], r["op"]) for r in decode], [
            (0, "attn", "q_proj", "mul_mat"), (0, "attn", "q_proj", "add"), (0, "ffn", "ffn_up", "mul_mat"),
            (1, "attn", "q_proj", "mul_mat"), (1, "attn", "q_proj", "add"), (1, "ffn", "ffn_up", "mul_mat"),
            (None, "output", "lm_head", "mul_mat")])
        self.assertEqual(report["layer_count"], 2)
        for phase, n in (("prefill", 1), ("decode", 2)):
            step_us = report["totals"][phase]["us"] / n
            layers = report["structure_layers"][phase]
            self.assertEqual([row["layer"] for row in layers], [0, 1, None])
            self.assertAlmostEqual(sum(row["us"] for row in layers), step_us, delta=1e-6)

        # Per-step mean node time per layer from the fixture's own spans: decode steps 1 (scale 1) and 2 (scale 2).
        logical, _, windows = dio_events.intervals(rows)
        expected = defaultdict(float)
        for span in logical:
            if span.name.startswith("dio.node.") and span.step and span.name != "dio.node.lm_head":
                expected[(span.layer, span.name.removeprefix("dio.node."))] += (span.end - span.begin) / 2
        got = defaultdict(float)
        for row in decode:
            if row["layer"] is not None:
                got[(row["layer"], row["node"])] += row["us"]
        self.assertEqual(dict(got), dict(expected))
        self.assertEqual(expected[(1, "q_proj")], 24)
        nodes = report["structure_nodes"]["decode"]
        self.assertEqual(self.find(nodes, layer=1, node="q_proj")["us"], 24)
        self.assertEqual(self.find(nodes, node="lm_head")["layer"], None)

    def test_legacy_tables_are_unchanged(self) -> None:
        rows, trace = structure_layout()
        for name, given in (("trace", trace), ("notrace", None)):
            report, timeline = self.build(rows, given)
            text = json.dumps(report["tables"], sort_keys=True, separators=(",", ":"))
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), LEGACY_TABLES[name], name)
            self.assertEqual(timeline["schema_version"], 1)
            # The legacy layer table still books the output head to the last layer.
            self.assertEqual(report["tables"]["decode"]["layer"][1]["nodes"], 4)

    def test_range_rows_carry_their_own_layer_values(self) -> None:
        _, _, report = self.layout()
        stages = report["op_stages"]["decode"]
        cores = report["op_cores"]["decode"]
        for layer, kk in ((0, 1.5), (1, 3.0)):  # mean of k * (layer + 1) over decode scales 1 and 2
            row = self.find(report["structure"]["decode"], layer=layer, node="q_proj", op="mul_mat")
            self.assertEqual((row["us"], row["npu_busy_us"], row["cpu_us"], row["parked_us"], row["calls"]),
                             (7 * kk, 2 * kk, 5 * kk, 2 * kk, 1))
            self.assertEqual(row["DMA_READ_bytes"], 256 * kk)
            stage = self.find(stages, layer=layer, node="q_proj", op="mul_mat")
            self.assertEqual(stage["stages"], {
                "quant": {"quant.scale": kk, "quant.activation": kk},
                "npu": {"npu.submit": kk, "npu.issue": kk}})
            self.assertEqual(stage["other_us"], kk)
            self.assertEqual(sum(sum(v.values()) for v in stage["stages"].values()) + stage["other_us"], row["cpu_us"])
        # Hart 0 waits two of seven stages; hart 1 runs beside layer 1's mul_mat only.
        self.assertAlmostEqual(self.find(cores, layer=0, node="q_proj", op="mul_mat")["active_cores"], 5 / 7)
        self.assertAlmostEqual(self.find(cores, layer=1, node="q_proj", op="mul_mat")["active_cores"], 12 / 7)
        for row in cores:
            self.assertTrue(0 <= row["active_cores"] <= 3, row)

    def test_stage_on_another_hart_needs_one_overlapping_op(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (20, 0, "roi_end", "dio.roi")],
                       spans((2, 10, "op.mul_mat", 1), (2, 10, "op.mul_mat", 2), (4, 7, "npu.issue", 0)))
        report, _ = self.build(rows)
        self.assertEqual(report["stages_unattributed_us"], {"prefill": 3})
        # Both ops share one (layer, part, node, op) row, which owns no stage time.
        self.assertEqual([(row["stages"], row["op"]) for row in report["op_stages"]["prefill"]], [({}, "mul_mat")])
        self.assertEqual(report["structure"]["prefill"][0]["calls"], 2)

    def test_stages_partition_core_time_and_reconcile_per_call(self) -> None:
        rows = events((0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (10, 0, "span_begin", "op.mul_mat"),
                      (10, 0, "span_begin", "npu.submit"), (20, 0, "span_end", "npu.submit"),
                      (20, 0, "span_end", "op.mul_mat"), (30, 0, "roi_end", "dio.roi"))
        trace = [{"ph": "M", "name": "thread_name", "tid": 2, "args": {"name": "EXECUTE"}},
                 {"ph": "X", "name": "compute", "tid": 2, "ts": 11, "dur": 8}]
        report, _ = self.build(rows, trace)
        row = report["structure"]["prefill"][0]
        stage = report["op_stages"]["prefill"][0]
        self.assertEqual((row["us"], row["npu_busy_us"], row["cpu_us"]), (10, 8, 2))
        self.assertEqual(stage["stages"], {"npu": {"npu.submit": 2}})
        self.assertEqual(stage["stages"]["npu"]["npu.submit"] + stage["other_us"], 2)
        per_call = {name: us / row["calls"] for name, us in stage["stages"]["npu"].items()}
        self.assertEqual(sum(per_call.values()) + stage["other_us"] / row["calls"], row["cpu_us"] / row["calls"])

    def test_standalone_node_keeps_its_label_without_an_op(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (30, 0, "roi_end", "dio.roi")],
                       spans((10, 20, "dio.node.custom"), (12, 14, "npu.submit")))
        report, _ = self.build(rows)
        keys = ("layer", "part", "node", "us", "calls")
        self.assertEqual([{k: row[k] for k in keys} for row in report["structure_nodes"]["prefill"]],
                         [{"layer": None, "part": None, "node": "custom", "us": 10, "calls": 1}])
        self.assertEqual([(r["node"], r["op"]) for r in report["structure"]["prefill"]], [("custom", None)])
        self.assertEqual(report["op_stages"], {})

    def test_node_elapsed_time_is_the_union_of_its_ops(self) -> None:
        def node_us(second_begin, hart):
            rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"),
                            (40, 0, "roi_end", "dio.roi")],
                           [(10, 0, "span_begin", "op.mul_mat"), (10, 0, "span_begin", "dio.node.n"),
                            (20, 0, "span_end", "dio.node.n"), (20, 0, "span_end", "op.mul_mat")],
                           [(second_begin, hart, "span_begin", "op.add"),
                            (second_begin, hart, "span_begin", "dio.node.n"),
                            (second_begin + 10, hart, "span_end", "dio.node.n"),
                            (second_begin + 10, hart, "span_end", "op.add")])
            report, _ = self.build(rows)
            ops = sum(row["us"] for row in report["structure"]["prefill"])
            return report["structure_nodes"]["prefill"][0]["us"], ops

        self.assertEqual(node_us(10, 1), (10, 20))
        self.assertEqual(node_us(20, 0), (20, 20))

    def test_split_classifies_each_instant_once(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (60, 0, "roi_end", "dio.roi")],
                       spans((5, 15, "dio.part.gap"), (20, 30, "dio.part.serial"), (40, 50, "dio.part.parallel"),
                             (2, 5, "op.a"), (15, 18, "op.b"), (20, 25, "op.c", 1), (25, 30, "op.d", 1),
                             (40, 45, "op.e", 1), (40, 45, "op.f", 2)))
        trace = [{"ph": "M", "name": "thread_name", "tid": 2, "args": {"name": "EXECUTE"}},
                 {"ph": "X", "name": "compute", "tid": 2, "ts": 7, "dur": 4}]
        report, _ = self.build(rows, trace)
        parts = {row["part"]: row["split"] for row in report["structure_parts"]["prefill"]}
        self.assertEqual(parts["gap"], {"npu_busy_us": 4, "host_ops_us": 0, "host_npu_ops_us": 0, "other_ops_us": 0,
                                        "between_ops_us": 6})
        self.assertEqual(parts["serial"], {"npu_busy_us": 0, "host_ops_us": 10, "host_npu_ops_us": 0,
                                           "other_ops_us": 10, "between_ops_us": 0})
        self.assertEqual(parts["parallel"], {"npu_busy_us": 0, "host_ops_us": 5, "host_npu_ops_us": 0,
                                             "other_ops_us": 5, "between_ops_us": 5})

        rows_off = [row for row in rows if not row.name.startswith("op.")]
        split = self.build(rows_off, trace)[0]["structure_parts"]["prefill"][0]["split"]
        self.assertEqual(split, {"npu_busy_us": 4, "reasons": dict.fromkeys(
            ("host_ops_us", "host_npu_ops_us", "other_ops_us", "between_ops_us"), "no-op-spans")})

    def test_ops_off_layout_keeps_busy_without_host_buckets(self) -> None:
        _, _, report = self.layout(ops=False)
        self.assertEqual(report["table_basis"], "top_level_spans")
        split = report["totals_e2e"]["split"]
        self.assertEqual(split["npu_busy_us"], 2 * (1 + 2) * (1 + 1 + 2))  # 2 stages x layers' 1 + 2 x scales
        self.assertEqual(split["reasons"], dict.fromkeys(
            ("host_ops_us", "host_npu_ops_us", "other_ops_us", "between_ops_us"), "no-op-spans"))
        self.assertNotIn("host_ops_us", split)

    def test_time_before_step0_is_e2e_only(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (10, 0, "step", "dio.step"), (20, 0, "roi_end", "dio.roi")],
                       spans((12, 16, "op.mul_mat")))
        trace = [{"ph": "M", "name": "thread_name", "tid": 2, "args": {"name": "EXECUTE"}},
                 {"ph": "X", "name": "compute", "tid": 2, "ts": 2, "dur": 4}]
        report, _ = self.build(rows, trace)
        self.assertEqual(report["totals_e2e"]["us"], 20)
        self.assertEqual(report["totals_e2e"]["split"], {"npu_busy_us": 4, "host_ops_us": 4, "host_npu_ops_us": 0,
                                                         "other_ops_us": 4, "between_ops_us": 12})
        self.assertEqual(report["totals"]["prefill"]["npu_busy_us"], 0)
        self.assertEqual(report["totals"]["prefill"]["split"],
                         {"npu_busy_us": 0, "host_ops_us": 4, "host_npu_ops_us": 0, "other_ops_us": 4,
                          "between_ops_us": 6})

    def core_rows(self, *, states=True):
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (20, 0, "roi_end", "dio.roi")],
                       [(0, 0, "state", "dio.state.idle"), (0, 1, "state", "dio.state.run")] if states else [],
                       spans((5, 15, "op.mul_mat", 1)))
        trace = [{"ph": "X", "name": "FENCE_WAIT", "tid": HART_TID_BASE + 1, "ts": 7, "dur": 4}]
        return rows, trace

    def test_active_cores_exclude_trace_waits_and_need_the_trace(self) -> None:
        rows, trace = self.core_rows()
        report, _ = self.build(rows, trace)
        self.assertEqual(report["op_cores"]["prefill"][0]["active_cores"], 0.6)
        report, _ = self.build(rows)
        self.assertNotIn("op_cores", report)
        self.assertEqual(report["unavailable"], {"op_cores": "no-trace"})

    def test_active_cores_need_hart_states(self) -> None:
        rows, trace = self.core_rows(states=False)
        report, _ = self.build(rows, trace)
        self.assertNotIn("op_cores", report)
        self.assertEqual(report["unavailable"], {"op_cores": "no-states"})
        row = report["structure"]["prefill"][0]
        self.assertEqual((row["npu_busy_us"], row["parked_us"]), (0, 4))

    def test_no_trace_rows_keep_time_and_calls_only(self) -> None:
        rows, _ = structure_layout()
        report, _ = self.build(rows)
        self.assertFalse(report["has_trace"])
        for row in report["structure"]["decode"]:
            self.assertIs(row["trace"], False)
            self.assertIn("us", row)
            self.assertIn("calls", row)
            for key in ("cpu_us", "npu_busy_us", "parked_us", "DMA_READ_bytes"):
                self.assertNotIn(key, row)
        stage = self.find(report["op_stages"]["decode"], layer=0, node="q_proj", op="mul_mat")
        self.assertNotIn("other_us", stage)
        self.assertEqual(report["totals_e2e"]["split"]["reasons"]["npu_busy_us"], "no-trace")

    def test_rows_overlapping_a_missing_trace_range_have_no_hardware_values(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (50, 0, "roi_end", "dio.roi"),
                        (0, 0, "state", "dio.state.run")],
                       spans((5, 10, "op.mul_mat"), (30, 40, "op.add")))
        trace = [{"ph": "M", "name": "thread_name", "tid": 2, "args": {"name": "EXECUTE"}},
                 {"ph": "X", "name": "compute", "tid": 2, "ts": 6, "dur": 2},
                 {"ph": "i", "name": "diollama_unfinished", "ts": 20, "args": {"command_id": 3, "hart": 0}}]
        report, _ = self.build(rows, trace)
        early, late = report["structure"]["prefill"]
        self.assertEqual((early["op"], early["npu_busy_us"], early["cpu_us"]), ("mul_mat", 2, 3))
        self.assertEqual((late["op"], late["us"], late["trace"]), ("add", 10, False))
        self.assertNotIn("cpu_us", late)
        cores = {row["op"]: row for row in report["op_cores"]["prefill"]}
        self.assertEqual(cores["mul_mat"]["active_cores"], 1)
        self.assertEqual(cores["add"]["reason"], "no-trace")
        self.assertNotIn("active_cores", cores["add"])
        self.assertNotIn("npu_busy_us", report["totals_e2e"])
        self.assertEqual(report["totals_e2e"]["split"]["reasons"]["npu_busy_us"], "no-trace")

    def test_occurrence_crossing_a_layer_edge_is_split_by_time(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (1, 0, "layer", "dio.layer", 0),
                        (5, 0, "layer", "dio.layer", 1), (20, 0, "roi_end", "dio.roi")],
                       spans((3, 8, "op.mul_mat")))
        report, _ = self.build(rows)
        self.assertEqual([(r["layer"], r["us"], r["calls"]) for r in report["structure"]["prefill"]],
                         [(0, 2, 1), (1, 3, 0)])
        self.assertEqual(report["totals_e2e"]["split"]["reasons"]["host_ops_us"], "no-trace")
        rows_trace = self.build(rows, [])[0]
        self.assertEqual(rows_trace["totals_e2e"]["split"]["host_ops_us"], 5)
        self.assertEqual(sum(r["us"] for r in rows_trace["structure"]["prefill"]), 5)

    def test_one_node_label_over_several_ops_keeps_one_row_per_op(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (30, 0, "roi_end", "dio.roi")],
                       *([(a, 0, "span_begin", "op." + op), (a, 0, "span_begin", "dio.node.q_proj"),
                          (b, 0, "span_end", "dio.node.q_proj"), (b, 0, "span_end", "op." + op)]
                         for a, b, op in ((2, 7, "mul_mat"), (7, 9, "add"), (9, 10, "reshape"))))
        report, _ = self.build(rows)
        self.assertEqual([(r["op"], r["us"], r["calls"]) for r in report["structure"]["prefill"]],
                         [("mul_mat", 5, 1), ("add", 2, 1), ("reshape", 1, 1)])
        self.assertEqual(report["structure_nodes"]["prefill"][0]["us"], 8)

    def test_f6_single_layer_end_is_unknown(self) -> None:
        """(f6) One layer (attn, ffn) then an output part with DRAM 50: L0 and outside have no values."""
        dram = "dio.counter.dram_rank0_energy_pj"

        def mark(tick, kind, name, value=0):
            return [(tick, 0, kind, name, value), (tick, 0, "counter", dram, 50 if tick == 9 else 0)]

        rows = events(*mark(0, "roi_begin", "dio.roi"), *mark(0, "step", "dio.step"), *mark(0, "layer", "dio.layer"),
                      *mark(0, "span_begin", "dio.part.attn"), *mark(1, "span_end", "dio.part.attn"),
                      *mark(2, "span_begin", "dio.part.ffn"), *mark(3, "span_end", "dio.part.ffn"),
                      *mark(7, "span_begin", "dio.part.output"), (7, 0, "span_begin", "op.mul_mat"),
                      (8, 0, "span_end", "op.mul_mat"), *mark(9, "span_end", "dio.part.output"),
                      (9, 0, "counter", dram, 50), (9, 0, "roi_end", "dio.roi"))
        report, timeline = self.build(rows)
        self.assertEqual(timeline["layers"], [[0, 9, "L0"]])
        self.assertEqual(timeline["parts"], [[0, 1, "attn", 0], [2, 3, "ffn", 0], [7, 9, "output", 0]])
        self.assertEqual(report["structure_layers"]["prefill"],
                         [{"layer": 0, "reason": "layer-end-unknown"}, {"layer": None, "reason": "layer-end-unknown"}])
        output = self.find(report["structure_parts"]["prefill"], part="output")
        self.assertEqual((output["layer"], output["reason"], output["us"]), (None, "layer-end-unknown", 2))
        self.assertEqual(output["counters"], {dram: {0: 50}})
        row = report["structure"]["prefill"][0]
        self.assertEqual((row["layer"], row["part"], row["reason"]), (None, "output", "layer-end-unknown"))

    def test_f7_non_repeating_part_inside_a_layer_belongs_to_it(self) -> None:
        """(f7) L0 = a, x, b (b ends at 6), L1 = a, b from 8: x is under L0, outside layers holds ticks 6-8."""
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (0, 0, "step", "dio.step"), (0, 0, "layer", "dio.layer", 0),
                        (8, 0, "layer", "dio.layer", 1), (12, 0, "roi_end", "dio.roi")],
                       spans((1, 2, "dio.part.a"), (2, 4, "dio.part.x"), (4, 6, "dio.part.b"),
                             (8, 9, "dio.part.a"), (9, 10, "dio.part.b")),
                       [(2, 0, "span_begin", "op.mul_mat"), (3, 0, "span_end", "op.mul_mat")])
        report, timeline = self.build(rows)
        self.assertEqual([(r["layer"], r["part"]) for r in report["structure"]["prefill"]], [(0, "x")])
        self.assertEqual(self.find(report["structure_parts"]["prefill"], part="x")["layer"], 0)
        self.assertIn([2, 4, "x", 0], timeline["parts"])
        layers = {row["layer"]: row for row in report["structure_layers"]["prefill"]}
        self.assertEqual((layers[0]["us"], layers[1]["us"], layers[None]["us"]), (6, 4, 2))
        self.assertEqual(report["steps"][0]["outside_layers"]["segments"], [[6, 8]])

    def test_events_without_parts_give_null_part_rows(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (1, 0, "step", "dio.step"), (1, 0, "layer", "dio.layer", 0),
                        (20, 0, "roi_end", "dio.roi")],
                       spans((3, 8, "op.mul_mat")))
        report, _ = self.build(rows)
        self.assertEqual([(r["layer"], r["part"]) for r in report["structure"]["prefill"]], [(0, None)])
        self.assertEqual(report["structure_parts"], {})


DIM = 16
HARDWARE = {"npu": {"geometry": {"dim": DIM, "input_bits": 8, "accumulator_bits": 32}}}
TRACKS = [{"ph": "M", "name": "thread_name", "tid": 2, "args": {"name": "EXECUTE"}},
          {"ph": "M", "name": "thread_name", "tid": 3, "args": {"name": "CONFIG"}},
          {"ph": "M", "pid": 1, "name": "diollama_counts", "args": {"version": 1}}]
COMMAND_IDS = itertools.count(1)
C = "dio.counter."


def loop(ts, posted, *, hart=0, busy=1, blocks=(1, 1, 1), pads=(0, 0, 0), c=0, stride=0, macs=0, rows=(0, 0, 0, 0),
         resadd=0, df: str | None = "ws", read=0, write=0, faulted=False):
    """One LOOP_WS slice as the NPU trace writes it, with one generated child (its busy time) and its DMA."""
    cid = next(COMMAND_IDS)
    args = {"command_id": cid, "hart": hart, "parent_id": 0, "faulted": faulted, "macs": macs,
            **dict(zip(("spad_reads", "spad_writes", "acc_reads", "acc_writes"), rows)),
            **dict(zip(("i", "j", "k"), blocks)), **dict(zip(("pad_i", "pad_j", "pad_k"), pads)),
            "c": c, "c_stride": stride, "full_c": 0, "resadd": resadd}
    if posted is not None:
        args["posted"] = posted
    if df:
        args["df"] = df
    out = [{"ph": "X", "name": "LOOP_WS", "tid": 2, "ts": ts, "dur": busy, "args": args},
           {"ph": "X", "name": "COMPUTE", "tid": 2, "ts": ts, "dur": busy,
            "args": {"command_id": 10**6 + cid, "parent_id": cid}}]
    for name, size in (("DMA_READ", read), ("DMA_WRITE", write)):
        if size:
            out += [{"ph": "b", "name": name, "id": f"{name}{cid}", "ts": ts, "args": {"bytes": size, "command_id": cid}},
                    {"ph": "e", "name": name, "id": f"{name}{cid}", "ts": ts + busy}]
    return out


def gemm(m, n, k, split, *, at, hart=0, every=1.0, base=0x10000, **kwargs):
    """The LOOP_WS slices of one WS matmul tiled as ggml-gemmini's tiling.cpp lays them out (k innermost; C is set
    on a k chain's last tile), posted and started every `every` us from `at`; MACs are each tile's own."""
    blocks = [-(-x // DIM) for x in (m, n, k)]
    tile = [-(-b // s) for b, s in zip(blocks, split)]
    count = [-(-b // t) for b, t in zip(blocks, tile)]
    out, t = [], at
    for index in itertools.product(*map(range, count)):
        last = [index[d] == count[d] - 1 for d in range(3)]
        sizes = [blocks[d] - tile[d] * (count[d] - 1) if last[d] else tile[d] for d in range(3)]
        pads = [blocks[d] * DIM - (m, n, k)[d] if last[d] else 0 for d in range(3)]
        extent = [sizes[d] * DIM - pads[d] for d in range(3)]
        c = base + index[0] * tile[0] * DIM * n + index[1] * tile[1] * DIM if last[2] else 0
        out += loop(t, t, hart=hart, blocks=sizes, pads=pads, c=c, stride=n, macs=extent[0] * extent[1] * extent[2],
                    **kwargs)
        t += every
    return out


def op(a, b, name, node=None, hart=0, inner=()):
    """An op span (with a nested node label) around inner (tick, hart, kind, name) rows."""
    rows = [(a, hart, "span_begin", "op." + name)] + ([(a, hart, "span_begin", "dio.node." + node)] if node else [])
    rows += list(inner)
    rows += ([(b, hart, "span_end", "dio.node." + node)] if node else []) + [(b, hart, "span_end", "op." + name)]
    return rows


def roi(end, *layers):
    """roi_begin and step 0 at 0, hart-0 layer markers at the given ticks, roi_end at `end`."""
    return [(0, 0, "roi_begin", "dio.roi"), (0, 0, "step", "dio.step"),
            *((t, 0, "layer", "dio.layer", n) for n, t in enumerate(layers)), (end, 0, "roi_end", "dio.roi")]


def snap(tick, detailed, macs):
    return [(tick, 0, "counter", C + "detailed", detailed), (tick, 0, "counter", C + "gemmini_macs", macs)]


SHAPE = "48x96x64|ws"
SHAPE_MACS = 48 * 96 * 64


class KernelTest(unittest.TestCase):

    def build(self, rows, trace=(), view=None, hardware=HARDWARE):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "trace.json"
            path.write_text(json.dumps([*TRACKS, *trace]))
            if view is not None:
                path = view(path)
            return dio_studio.build(rows, "", "", path, TPS, hardware)[0]

    @staticmethod
    def rows(report, phase="prefill", **keys):
        return [r for r in report["kernels"].get(phase, []) if all(r.get(k) == v for k, v in keys.items())]

    def one_gemm(self, **kwargs):
        rows = ordered(roi(60, 0, 50), spans((1, 45, "dio.part.attn"), (51, 55, "dio.part.attn")),
                       op(2, 40, "mul_mat", "q_proj", inner=spans((5, 20, "npu.submit"))))
        return self.build(rows, gemm(48, 96, 64, (2, 3, 2), at=5, **kwargs))

    def test_one_gemm_is_rebuilt_from_its_tiles(self) -> None:
        report = self.one_gemm(read=64)
        row, = report["kernels"]["prefill"]
        self.assertEqual((row["layer"], row["part"], row["node"], row["op"]), (0, "attn", "q_proj", "mul_mat"))
        self.assertEqual((row["shape"], row["rebuilt"], row["calls"], row["loop_ws"]), (SHAPE, True, 1, 12))
        self.assertEqual((row["macs"], row["npu_busy_us"], row["DMA_READ_bytes"]), (SHAPE_MACS, 12, 12 * 64))
        call, = report["kernel_calls"]["prefill"]
        self.assertEqual((call["shape"], call["step"], call["complete"], call["reason"], call["macs"], call["busy_us"]),
                         (SHAPE, 0, True, None, SHAPE_MACS, 12))
        self.assertEqual(report["kernels_unattributed"], {"e2e": {"tiles": 0}, "prefill": {"tiles": 0, "ranges": []}})
        self.assertEqual(report["trace_coverage"]["e2e"], True)
        self.assertNotIn("kernel_reason", report["totals_e2e"])
        # Range totals of MACs come from counters only; node rows carry what their commands did.
        self.assertNotIn("macs", report["totals_e2e"])
        self.assertEqual(self.find(report["structure"]["prefill"], op="mul_mat")["macs"], SHAPE_MACS)

    def test_records_without_c_are_not_rebuilt(self) -> None:
        trace = gemm(48, 96, 64, (2, 3, 2), at=5)
        for e in trace:
            if e["name"] == "LOOP_WS":
                e["args"]["c"] = 0
        rows = ordered(roi(60, 0), op(2, 40, "mul_mat", "q_proj", inner=spans((5, 20, "npu.submit"))))
        row, = self.build(rows, trace)["kernels"]["prefill"]
        self.assertEqual((row["shape"], row["rebuilt"], row["calls"]), ("tiles:2x2x2|ws", False, 1))
        no_dim = self.build(rows, gemm(48, 96, 64, (2, 3, 2), at=5), hardware=None)
        self.assertEqual(no_dim["kernels"]["prefill"][0]["rebuilt"], False)

    @staticmethod
    def find(rows, **keys):
        found = [row for row in rows if all(row.get(k) == v for k, v in keys.items())]
        assert len(found) == 1, (keys, found)
        return found[0]

    def test_same_shape_under_two_nodes_and_two_layers(self) -> None:
        rows = ordered(roi(60, 0, 30), spans((1, 25, "dio.part.attn"), (31, 55, "dio.part.attn")),
                       op(2, 10, "mul_mat", "q_proj", inner=spans((3, 8, "npu.submit"))),
                       op(10, 20, "mul_mat", "k_proj", inner=spans((11, 18, "npu.submit"))),
                       op(32, 45, "mul_mat", "q_proj", inner=spans((33, 40, "npu.submit"))))
        trace = [*gemm(16, 16, 16, (1, 1, 1), at=4), *gemm(16, 16, 16, (1, 1, 1), at=12),
                 *loop(34, 34, blocks=(1, 1, 1), c=0x100, stride=16, macs=777)]
        report = self.build(rows, trace)
        layer0 = self.rows(report, layer=0, shape="16x16x16|ws")
        self.assertEqual(sorted((r["node"], r["calls"]) for r in layer0), [("k_proj", 1), ("q_proj", 1)])
        self.assertEqual(sum(r["calls"] for r in layer0), 2)
        self.assertEqual(self.find(report["kernels"]["prefill"], layer=1, node="q_proj")["macs"], 777)
        self.assertEqual(self.find(report["kernels"]["prefill"], layer=0, node="q_proj")["macs"], 16**3)

    def issuer(self, *workers):
        """Worker harts submit (op > npu.submit); hart 0 issues each tile inside its own npu.issue (no op)."""
        rows = [*roi(60, 0)]
        for hart, (a, b, submits) in workers:
            rows += op(a, b, "mul_mat", f"w{hart}", hart, spans(*((x, y, "npu.submit", hart) for x, y in submits)))
        return rows

    def test_dedicated_issuer_tiles_belong_to_the_worker_submission(self) -> None:
        rows = ordered(self.issuer((1, (2, 40, [(5, 15), (20, 30)]))), spans((6, 7, "npu.issue"), (21, 22, "npu.issue")))
        report = self.build(rows, [*gemm(16, 16, 16, (1, 1, 1), at=6), *gemm(16, 16, 16, (1, 1, 1), at=21)])
        row, = report["kernels"]["prefill"]
        self.assertEqual((row["node"], row["layer"], row["calls"], row["shape"]), ("w1", 0, 2, "16x16x16|ws"))
        self.assertEqual(report["kernels_unattributed"]["prefill"]["tiles"], 0)

    def test_issuer_tile_during_two_submissions_is_unattributed(self) -> None:
        trace = gemm(16, 32, 16, (1, 2, 1), at=11, every=9)  # tiles posted at 11 and 20
        issue = spans((11, 12, "npu.issue"), (20, 21, "npu.issue"))
        both = ordered(self.issuer((1, (2, 50, [(10, 40)])), (2, (2, 50, [(15, 25)]))), issue)
        report = self.build(both, trace)
        self.assertEqual(report["kernels_unattributed"]["prefill"]["tiles"], 1)
        row, = report["kernels"]["prefill"]
        self.assertEqual((row["node"], row["incomplete"], row["kernel_reason"], row["shape"]),
                         ("w1", True, "ambiguous-tile", None))
        self.assertNotIn("calls", row)
        self.assertEqual([c["complete"] for c in report["kernel_calls"]["prefill"]], [False])
        self.assertEqual(report["totals"]["prefill"]["kernel_reason"], "incomplete-call")
        one = self.build(ordered(self.issuer((1, (2, 50, [(10, 40)]))), issue), trace)
        row, = one["kernels"]["prefill"]
        self.assertEqual((row["node"], row["calls"], row["shape"]), ("w1", 1, "16x32x16|ws"))
        self.assertEqual(one["kernels_unattributed"]["prefill"]["tiles"], 0)

    def test_posting_hart_context_wins(self) -> None:
        rows = ordered(roi(60, 0), spans((5, 15, "dio.node.custom"), (6, 8, "npu.issue")),
                       op(2, 20, "x", hart=1, inner=spans((5, 10, "npu.dequant", 1))))
        report = self.build(rows, gemm(16, 16, 16, (1, 1, 1), at=7))
        row, = report["kernels"]["prefill"]
        self.assertEqual((row["node"], row["op"], row["calls"]), ("custom", None, 1))

    def test_tile_belongs_to_the_submission_open_at_its_post_time(self) -> None:
        rows = ordered(roi(60, 0), op(2, 12, "a", inner=spans((4, 11, "npu.submit"))),
                       op(12, 20, "b", inner=spans((13, 19, "npu.submit"))))
        report = self.build(rows, loop(14, 10, c=0x100, stride=16, macs=16**3))
        row, = report["kernels"]["prefill"]
        self.assertEqual((row["op"], row["calls"]), ("a", 1))
        # The command's MACs and rows go to the op that posted it, never to the one running when it started.
        structure = report["structure"]["prefill"]
        self.assertEqual((self.find(structure, op="a")["macs"], self.find(structure, op="b")["macs"]), (16**3, 0))

    def test_ops_off_direct_issue_matches_ops_on(self) -> None:
        trace = gemm(48, 96, 64, (2, 3, 2), at=5)
        off = self.build(ordered(roi(60, 0, 50), spans((1, 45, "dio.part.attn"), (51, 55, "dio.part.attn"),
                                                      (5, 20, "npu.issue"))), trace)
        on = self.one_gemm()
        row, = off["kernels"]["prefill"]
        ref, = on["kernels"]["prefill"]
        self.assertEqual((row["node"], row["op"], row["layer"], row["part"]), (None, None, 0, "attn"))
        self.assertEqual({k: row[k] for k in ("shape", "calls", "macs")}, {k: ref[k] for k in ("shape", "calls", "macs")})
        self.assertEqual(off["kernels_unattributed"]["prefill"]["tiles"], 0)

    def test_ops_off_delayed_dispatch_is_still_attributed(self) -> None:
        rows = ordered(roi(60, 0), spans((9, 11, "npu.issue"), (12, 16, "npu.dequant", 1)))
        report = self.build(rows, loop(14, 10, c=0x100, stride=16, macs=1))
        self.assertEqual(report["kernels"]["prefill"][0]["calls"], 1)
        self.assertEqual(report["kernels_unattributed"]["prefill"]["tiles"], 0)

    def test_ops_off_tile_overlapping_another_harts_npu_span_is_unattributed(self) -> None:
        rows = ordered(roi(60, 0, 30), spans((1, 20, "dio.part.attn"), (31, 40, "dio.part.attn"),
                                              (5, 8, "npu.issue"), (5, 10, "npu.dequant", 1)))
        report = self.build(rows, loop(6, 6, c=0x100, stride=16))
        self.assertEqual(report["kernels"], {})
        self.assertEqual(report["kernels_unattributed"]["prefill"],
                         {"tiles": 1, "ranges": [{"layer": 0, "part": "attn", "step": 0, "tiles": 1}]})
        parts = {r["layer"]: r for r in report["structure_parts"]["prefill"]}
        self.assertEqual(parts[0]["kernel_reason"], "unattributed-kernels")
        self.assertNotIn("kernel_reason", parts[1])

    def test_ops_off_dedicated_issuer_leaves_tiles_unattributed(self) -> None:
        rows = ordered(roi(60, 0), spans((5, 30, "npu.submit", 1), (9, 11, "npu.issue")))
        report = self.build(rows, gemm(16, 16, 16, (1, 1, 1), at=10))
        self.assertEqual(report["kernels"], {})
        self.assertEqual(report["kernels_unattributed"]["prefill"]["tiles"], 1)

    def test_tile_outside_every_submission_is_unattributed(self) -> None:
        rows = ordered(roi(60, 0), op(2, 10, "mul_mat", inner=spans((3, 8, "npu.submit"))))
        report = self.build(rows, [*gemm(16, 16, 16, (1, 1, 1), at=4), *loop(20, 20, c=0x100, stride=16)])
        self.assertEqual(report["kernels"]["prefill"][0]["calls"], 1)
        self.assertEqual(report["kernels_unattributed"]["prefill"]["tiles"], 1)
        self.assertEqual(report["totals_e2e"]["kernel_reason"], "unattributed-kernels")

    def test_ops_on_issuer_without_context_or_other_submission_is_unattributed(self) -> None:
        # Hart 0 posts inside its own op-less npu.issue while the worker's op holds no npu.* span: no evidence.
        rows = ordered(roi(60, 0), op(2, 40, "mul_mat", "w1", 1, spans((20, 30, "npu.submit", 1))),
                       spans((5, 7, "npu.issue")))
        report = self.build(rows, gemm(16, 16, 16, (1, 1, 1), at=6))
        self.assertEqual((report["kernels"], report["kernel_calls"]), ({}, {}))
        self.assertEqual(report["kernels_unattributed"]["prefill"]["tiles"], 1)
        self.assertEqual(report["totals_e2e"]["kernel_reason"], "unattributed-kernels")

    def test_call_before_step_0_keeps_the_e2e_kernel_totals_unavailable(self) -> None:
        rows = ordered([(0, 0, "roi_begin", "dio.roi"), (20, 0, "step", "dio.step"), (60, 0, "roi_end", "dio.roi")],
                       op(2, 10, "mul_mat", "pre", inner=spans((3, 9, "npu.submit"))))
        report = self.build(rows, gemm(16, 16, 16, (1, 1, 1), at=4))
        self.assertEqual(report["kernels"], {})
        self.assertEqual(report["kernels_unattributed"],
                         {"e2e": {"tiles": 1}, "prefill": {"tiles": 0, "ranges": []}})
        self.assertEqual(report["totals_e2e"]["kernel_reason"], "unattributed-kernels")
        self.assertNotIn("kernel_reason", report["totals"]["prefill"])

    def test_standalone_node_owns_its_call(self) -> None:
        rows = ordered(roi(60, 0), spans((0, 10, "dio.node.custom"), (2, 5, "npu.issue")))
        row, = self.build(rows, gemm(16, 16, 16, (1, 1, 1), at=3))["kernels"]["prefill"]
        self.assertEqual((row["node"], row["op"], row["calls"]), ("custom", None, 1))

    def test_call_counts_in_the_layer_where_its_submission_begins(self) -> None:
        rows = ordered(roi(60, 0, 20), op(5, 25, "mul_mat", "q_proj", inner=spans((21, 24, "npu.submit"))))
        row, = self.build(rows, gemm(16, 16, 16, (1, 1, 1), at=22))["kernels"]["prefill"]
        self.assertEqual((row["layer"], row["calls"]), (1, 1))

    def test_residual_addition_is_no_gemm_call_but_counts_for_its_node(self) -> None:
        gemm_loop = loop(5, 4, busy=2, blocks=(3, 6, 4), c=0x10000, stride=96, macs=SHAPE_MACS, read=4096,
                         rows=(10, 0, 0, 10))
        resadd = loop(5, 5, busy=4, blocks=(3, 6, 1), c=0x20000, stride=96, resadd=1, df=None, read=8192,
                      rows=(5, 0, 5, 0))
        rows = ordered(roi(60, 0), op(2, 20, "mul_mat", "q_proj", inner=spans((3, 15, "npu.submit"))))
        report = self.build(rows, [*gemm_loop, *resadd])
        row, = report["kernels"]["prefill"]
        self.assertEqual((row["shape"], row["calls"], row["loop_ws"]), (SHAPE, 1, 1))
        self.assertEqual((row["macs"], row["DMA_READ_bytes"], row["npu_busy_us"]), (SHAPE_MACS, 4096, 2))
        self.assertEqual(len(report["kernel_calls"]["prefill"]), 1)
        node = self.find(report["structure"]["prefill"], op="mul_mat")
        self.assertEqual((node["SPAD_READ_rows"], node["ACC_READ_rows"], node["ACC_WRITE_rows"]), (15, 5, 10))

    def test_busy_is_the_union_of_a_calls_loops_and_of_a_shapes_calls(self) -> None:
        one = loop(5, 4, busy=5, c=0x100, stride=32) + loop(7, 4.5, busy=5, c=0x110, stride=32)
        rows = ordered(roi(60, 0), op(2, 20, "mul_mat", "q", inner=spans((3, 15, "npu.submit"))))
        row, = self.build(rows, one)["kernels"]["prefill"]
        self.assertEqual((row["shape"], row["npu_busy_us"]), ("16x32x16|ws", 7))
        # Two calls of one shape on two nodes, each busy 5 us, overlapping 3 us.
        rows = ordered(roi(60, 0), op(2, 20, "mul_mat", "a", inner=spans((3, 15, "npu.submit"))),
                       op(2, 20, "mul_mat", "b", 1, spans((3, 15, "npu.submit", 1))))
        trace = [*loop(5, 3, busy=5, c=0x100, stride=16, macs=10), *loop(7, 4, hart=1, busy=5, c=0x200, stride=16,
                                                                        macs=10)]
        report = self.build(rows, trace)
        self.assertEqual(sorted(r["npu_busy_us"] for r in report["kernels"]["prefill"]), [5, 5])
        for shapes in (report["kernel_shape_busy"]["e2e"],
                       self.find(report["kernel_shape_busy"]["prefill"], range="phase")["shapes"],
                       self.find(report["kernel_shape_busy"]["prefill"], range="layer", layer=0)["shapes"]):
            entry = self.find(shapes, shape="16x16x16|ws")
            self.assertEqual((entry["calls"], entry["busy_us"], entry["macs"]), (2, 7, 20))

    def test_unretired_final_tile_makes_its_call_and_owning_range_incomplete(self) -> None:
        rows = ordered(roi(60, 0, 20), op(2, 4, "mul_mat", "other", inner=spans((2, 4, "npu.submit"))),
                       op(5, 15, "mul_mat", "q", inner=spans((5, 15, "npu.submit"))))
        unfinished = {"ph": "i", "name": "diollama_unfinished", "ts": 22, "args": {
            "command_id": 999, "parent_id": 0, "name": "LOOP_WS", "hart": 0, "reason": "queued", "posted": 14,
            "queued": True}}
        report = self.build(rows, [*gemm(16, 16, 16, (1, 1, 1), at=3), *loop(6, 6, c=0, stride=16, macs=5),
                                   unfinished])
        calls = {c["node"]: c for c in report["kernel_calls"]["prefill"]}
        self.assertEqual((calls["q"]["complete"], calls["q"]["reason"], calls["q"]["shape"]), (False, "unfinished", None))
        self.assertNotIn("macs", calls["q"])
        self.assertEqual((calls["other"]["complete"], calls["other"]["shape"]), (True, "16x16x16|ws"))
        layers = {r["layer"]: r for r in report["structure_layers"]["prefill"]}
        self.assertEqual(layers[0]["kernel_reason"], "incomplete-call")  # the gap lies in L1
        self.assertEqual(layers[1]["kernel_reason"], "no-trace-counts")
        self.assertEqual(report["trace_coverage"]["prefill"]["layers"],  # outside layers: after L1's end
                         [{"layer": 0, "complete": True}, {"layer": 1, "complete": False},
                          {"layer": None, "complete": False}])
        self.assertEqual(report["trace_coverage"]["e2e"], False)
        q = self.find(report["kernels"]["prefill"], node="q")
        self.assertEqual((q["incomplete"], q["kernel_reason"]), (True, "unfinished"))

    def test_faulted_loop_makes_its_call_incomplete_and_leaves_clean_calls_alone(self) -> None:
        rows = ordered(roi(60, 0), op(2, 4, "mul_mat", "other", inner=spans((2, 4, "npu.submit"))),
                       op(5, 15, "mul_mat", "q", inner=spans((5, 15, "npu.submit"))))
        trace = [*gemm(16, 16, 16, (1, 1, 1), at=3), *loop(6, 6, c=0, stride=16, macs=5, faulted=True),
                 *loop(7, 7, c=0x100, stride=16, macs=5)]
        report = self.build(rows, trace)
        calls = {c["node"]: c for c in report["kernel_calls"]["prefill"]}
        self.assertEqual((calls["q"]["complete"], calls["q"]["reason"], calls["q"]["shape"]), (False, "faulted", None))
        self.assertNotIn("macs", calls["q"])
        self.assertEqual((calls["other"]["complete"], calls["other"]["shape"]), (True, "16x16x16|ws"))
        self.assertEqual([r["node"] for r in report["kernels"]["prefill"] if r["shape"]], ["other"])
        q = self.find(report["kernels"]["prefill"], node="q")
        self.assertEqual((q["incomplete"], q["kernel_reason"]), (True, "faulted"))
        # The faulted loop is still counted in the layer and op tables (4096 gemm + 5 + 5).
        tables = report["tables"]["prefill"]
        self.assertEqual(tables["layer"][0]["macs"], 16**3 + 10)
        self.assertEqual(tables["op"]["mul_mat"]["macs"], 16**3 + 10)

    def test_missing_shard_makes_its_calls_incomplete_and_keeps_recorded_layers(self) -> None:
        from npu_summary import merge_summaries, reduce_trace
        rows, trace = list(roi(100)), []
        for step, t in ((0, 0), (1, 30), (2, 60)):
            if step:
                rows.append((t, 0, "step", "dio.step", step))
            for layer, base in ((0, t + 1), (1, t + 15)):
                rows += [(base, 0, "layer", "dio.layer", layer), *spans((base + 1, base + 12, "dio.part.attn"))]
                rows += op(base + 2, base + 10, "mul_mat", "q", inner=spans((base + 3, base + 9, "npu.submit")))
                if (step, layer) != (2, 1):  # the shard holding step 2's L1 is missing
                    trace += gemm(16, 16, 16, (1, 1, 1), at=base + 4)

        def merged(path):
            reduce_trace(path, (0, 10**9))
            out = path.parent / "merged" / "npu-view.json"
            out.parent.mkdir()
            merge_summaries(out, [(path.with_name("npu-view.json"), 0)], missing=[(75, 90)])
            return out

        report = self.build(ordered(rows), trace, merged)
        decode = {r["layer"]: r for r in report["kernels"]["decode"]}
        self.assertEqual((decode[0]["calls"], decode[0]["macs"]), (1, 16**3))
        self.assertEqual((decode[1]["incomplete"], decode[1]["kernel_reason"]), (True, "shard-missing"))
        self.assertNotIn("calls", decode[1])
        self.assertEqual(report["trace_coverage"]["decode"]["layers"],
                         [{"layer": 0, "complete": True}, {"layer": 1, "complete": False},
                          {"layer": None, "complete": True}])
        self.assertFalse(report["trace_coverage"]["e2e"])
        self.assertEqual(report["totals_e2e"]["kernel_reason"], "no-trace-counts")
        self.assertEqual(sorted((c["step"], c["layer"], c["complete"]) for c in report["kernel_calls"]["decode"]),
                         [(1, 0, True), (1, 1, True), (2, 0, True), (2, 1, False)])
        # Two identical decode steps: twice the calls of one step, the same throughput (total ops / total busy).
        prefill = self.find(self.find(report["kernel_shape_busy"]["prefill"], range="layer", layer=0)["shapes"],
                            shape="16x16x16|ws")
        decoded = self.find(self.find(report["kernel_shape_busy"]["decode"], range="layer", layer=0)["shapes"],
                            shape="16x16x16|ws")
        self.assertEqual((decoded["calls"], prefill["calls"]), (2, 1))
        self.assertEqual(decoded["macs"] / decoded["busy_us"], prefill["macs"] / prefill["busy_us"])

    def test_units_mode_step_has_no_kernel_values(self) -> None:
        rows = events(
            (0, 0, "roi_begin", "dio.roi"), *snap(0, 0, 0), (0, 0, "step", "dio.step"), *snap(0, 0, 0),
            *op(10, 600, "mul_mat", "q", inner=spans((20, 50, "npu.submit"), (200, 300, "npu.submit"))),
            (100, 0, "counter", C + "handoff", 1), *snap(100, 0, 1000), *snap(110, 0, 1000),
            (110, 0, "counter", C + "epoch", 1), *snap(110, 1, 1000),
            (500, 0, "counter", C + "handoff", 2), *snap(500, 1, 1400), *snap(510, 1, 1400),
            (510, 0, "counter", C + "epoch", 2), *snap(510, 0, 1400), *snap(1000, 0, 1400), (1000, 0, "roi_end", "dio.roi"))
        rows.sort(key=lambda r: r.tick)
        report = self.build(rows, [*gemm(16, 16, 16, (1, 1, 1), at=30), *gemm(16, 16, 16, (1, 1, 1), at=250)])
        self.assertEqual([(c["complete"], c["reason"]) for c in report["kernel_calls"]["prefill"]],
                         [(False, "partial-detail"), (True, None)])
        self.assertEqual(report["totals"]["prefill"]["kernel_reason"], "partial-detail")
        row, = report["structure"]["prefill"]
        self.assertEqual((row["trace"], row["trace_reason"]), (False, "partial-detail"))

    def test_atomic_side_drain_work_is_excluded(self) -> None:
        def report(before):
            rows = events(
                (0, 0, "roi_begin", "dio.roi"), *snap(0, before, 0), (0, 0, "step", "dio.step"), *snap(0, before, 0),
                (100, 0, "step", "dio.step", 1), *snap(100, before, 100), (100, 0, "counter", C + "handoff", 1),
                (100, 0, "counter", C + "close_step", 100), *snap(100, before, 100), (100, 0, "counter", C + "epoch", 1),
                *snap(100, before, 0),
                *op(150, 290, "mul_mat", "q", inner=spans((150, 280, "npu.submit"))),
                *snap(200, before, 300), (200, 0, "counter", C + "epoch_cpu", 1), *snap(200, 1, 300),
                *snap(300, 1, 500), (300, 0, "roi_end", "dio.roi"))
            rows.sort(key=lambda r: r.tick)
            trace = [*loop(160, 155, c=0x100, stride=16, macs=300), *loop(260, 255, c=0x200, stride=16, macs=200)]
            return self.build(rows, trace)["kernel_calls"]["decode"][0]

        atomic, timed = report(0), report(1)
        self.assertEqual((atomic["complete"], atomic["macs"], atomic["busy_us"]), (True, 200, 1))
        self.assertEqual((timed["complete"], timed["macs"], timed["busy_us"]), (True, 500, 2))

    def test_split_separates_ops_that_post_npu_commands(self) -> None:
        def split(trace, submit=True):
            inner = spans((2, 4, "npu.submit")) if submit else []
            rows = ordered(roi(30), spans((0, 11, "dio.part.p")), op(1, 5, "a", inner=inner), op(5, 10, "b"))
            return self.find(self.build(rows, trace)["structure_parts"]["prefill"], part="p")["split"]

        expected = {"npu_busy_us": 0, "host_ops_us": 9, "host_npu_ops_us": 4, "other_ops_us": 5, "between_ops_us": 2}
        self.assertEqual(split(loop(12, 3, c=0x100, stride=16)), expected)
        # An op that posts only a FLUSH, dispatched after the next op began.
        flush = {"ph": "X", "name": "FLUSH", "tid": 3, "ts": 6, "dur": 0.5,
                 "args": {"command_id": 77, "hart": 0, "parent_id": 0, "posted": 3}}
        self.assertEqual(split([flush], submit=False), expected)
        self.assertEqual(sum(v for k, v in expected.items() if k != "host_ops_us"), 11)

    def test_command_without_a_unique_node_goes_to_its_part(self) -> None:
        rows = ordered(roi(60), spans((1, 30, "dio.part.p")), op(2, 20, "x", "a"), op(2, 20, "y", "b", 1))
        work = {"ph": "X", "name": "MVOUT", "tid": 2, "ts": 6, "dur": 1, "args": {
            "command_id": 88, "hart": 2, "parent_id": 0, "posted": 5, "macs": 500, "spad_reads": 60, "spad_writes": 0,
            "acc_reads": 0, "acc_writes": 60}}
        report = self.build(rows, [work])
        for row in report["structure"]["prefill"]:
            self.assertEqual((row["macs"], row["SPAD_READ_rows"]), (0, 0))
        part = self.find(report["structure_parts"]["prefill"], part="p")
        self.assertEqual((part["macs_unattributed"], part["sram_rows_unattributed"]), (500, 120))
        node_rows = sum(r[k] for r in report["structure"]["prefill"] for k in llama_breakdown.COUNT_KEYS[1:])
        self.assertEqual(node_rows + part["sram_rows_unattributed"], 120)

    def test_old_view_without_records_reports_no_kernels(self) -> None:
        def stale(path):
            view = path.with_name("npu-view.json")
            view.write_text(json.dumps({"busy": {u: [] for u in ("LOAD", "EXECUTE", "STORE")},
                                        "starts": {u: [] for u in ("LOAD", "EXECUTE", "STORE", "CONFIG")},
                                        "dma": {"DMA_READ": [], "DMA_WRITE": []}, "waits": {}}))
            return view

        rows = ordered(roi(60, 0), op(2, 40, "mul_mat", "q_proj", inner=spans((5, 20, "npu.submit"))))
        report = self.build(rows, view=stale)
        self.assertEqual(report["kernels"], {})
        self.assertEqual(report["trace_coverage"]["e2e"], False)
        self.assertEqual(report["totals_e2e"]["kernel_reason"], "no-trace-counts")


DRAM = C + "dram_rank0_energy_pj"
SRAM_ROWS = tuple(C + f"gemmini_{unit}_{op}_rows" for unit in ("spad", "acc") for op in ("read", "write"))
COEFFICIENTS = {"source": "CACTI 6.5", "node_nm": 22, "cell": "itrs-lstp",
                "spad": {"read_pj": 2.0, "write_pj": 3.0, "leak_mw_per_bank": 0.001, "banks": 4},
                "acc": {"read_pj": 5.0, "write_pj": 7.0, "leak_mw_per_bank": 0.003, "banks": 2}}
LEAK = 10  # pJ per us: (4 x 0.001 + 2 x 0.003) mW
NO_ROWS = (0, 0, 0, 0)


def snapshot(tick, dram, rows=NO_ROWS, detailed=None):
    """One recorder snapshot: DRAM rank 0 energy and the SRAM rows (spad read/write, acc read/write)."""
    out = [(tick, 0, "counter", DRAM, dram), *((tick, 0, "counter", name, v) for name, v in zip(SRAM_ROWS, rows))]
    return out + ([(tick, 0, "counter", C + "detailed", detailed)] if detailed is not None else [])


def measured(marks, *activity):
    """Marker groups (tick, kind, name, value, dram, rows) with the snapshot the recorder writes after the marker
    (before it for roi_end), and activity rows; at one tick activity span ends come first, then markers."""
    keyed = []
    for tick, kind, name, value, dram, rows in marks:
        group = [(tick, 0, kind, name, value)]
        group = [*snapshot(tick, dram, rows), *group] if kind == "roi_end" else [*group, *snapshot(tick, dram, rows)]
        keyed += [(1, row) for row in group]
    keyed += [(0 if row[2] == "span_end" else 2, row) for row in activity]
    keyed.sort(key=lambda item: (item[1][0], item[0]))
    return events(*(row for _, row in keyed))


def part_run(end, dram, rows=NO_ROWS, *activity, begin=0):
    """roi_begin and step 0 at 0, one part p from `begin` to `end` holding all the energy, roi_end at `end`."""
    return measured([(0, "roi_begin", "dio.roi", 0, 0, NO_ROWS), (0, "step", "dio.step", 0, 0, NO_ROWS),
                     (begin, "span_begin", "dio.part.p", 0, 0, NO_ROWS), (end, "span_end", "dio.part.p", 0, dram, rows),
                     (end, "roi_end", "dio.roi", 0, dram, rows)], *activity)


def work(ts, posted, name="MVOUT", hart=0, dur=1, rows=NO_ROWS, **args):
    return {"ph": "X", "name": name, "tid": 2, "ts": ts, "dur": dur, "args": {
        "command_id": next(COMMAND_IDS), "hart": hart, "parent_id": 0, "posted": posted, "macs": 0,
        **dict(zip(("spad_reads", "spad_writes", "acc_reads", "acc_writes"), rows)), **args}}


class EnergyTest(unittest.TestCase):

    def build(self, rows, trace=None, *, sram=(COEFFICIENTS, None), counts=True, view=None, **kwargs):
        if trace is None:
            return dio_studio.build(rows, "", "", None, TPS, HARDWARE, sram=sram, **kwargs)[0]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "trace.json"
            path.write_text(json.dumps([*(TRACKS if counts else TRACKS[:2]), *trace]))
            if view is not None:
                path = view(path)
            return dio_studio.build(rows, "", "", path, TPS, HARDWARE, sram=sram, **kwargs)[0]

    @staticmethod
    def find(rows, **keys):
        found = [row for row in rows if all(row.get(k) == v for k, v in keys.items())]
        assert len(found) == 1, (keys, found)
        return found[0]

    def two_layers(self, **kwargs):
        """L0 = attn [0, 1000], L1 = attn [1000, 2000], then output [2000, 3000]; DRAM 1000, 2000 and 600 pJ;
        100 SPAD reads in L0, 200 SPAD reads and 50 ACC writes in L1, 20 ACC reads in output."""
        r0, r1, r2 = (100, 0, 0, 0), (300, 0, 0, 50), (300, 0, 20, 50)
        rows = measured([(0, "roi_begin", "dio.roi", 0, 0, NO_ROWS), (0, "step", "dio.step", 0, 0, NO_ROWS),
                         (0, "layer", "dio.layer", 0, 0, NO_ROWS), (0, "span_begin", "dio.part.attn", 0, 0, NO_ROWS),
                         (1000, "span_end", "dio.part.attn", 0, 1000, r0), (1000, "layer", "dio.layer", 1, 1000, r0),
                         (1000, "span_begin", "dio.part.attn", 0, 1000, r0),
                         (2000, "span_end", "dio.part.attn", 0, 3000, r1),
                         (2000, "span_begin", "dio.part.output", 0, 3000, r1),
                         (3000, "span_end", "dio.part.output", 0, 3600, r2), (3000, "roi_end", "dio.roi", 0, 3600, r2)])
        return self.build(rows, **kwargs)

    def test_window_energy_is_exact_and_layers_plus_outside_equal_the_step(self) -> None:
        report = self.two_layers()
        layers = {row["layer"]: row["energy"] for row in report["structure_layers"]["prefill"]}
        self.assertEqual(layers[0], {"estimated": False, "dram_pj": 1000, "sram_pj": 100 * 2 + LEAK * 1000,
                                     "total_pj": 1000 + 10200})
        self.assertEqual((layers[1]["dram_pj"], layers[1]["sram_pj"]), (2000, 200 * 2 + 50 * 7 + LEAK * 1000))
        self.assertEqual((layers[None]["dram_pj"], layers[None]["sram_pj"]), (600, 20 * 5 + LEAK * 1000))
        step = report["totals"]["prefill"]["energy"]
        self.assertEqual((step["dram_pj"], step["sram_pj"]), (3600, 300 * 2 + 50 * 7 + 20 * 5 + LEAK * 3000))
        self.assertEqual(sum(e["dram_pj"] for e in layers.values()), step["dram_pj"])
        self.assertEqual(sum(e["sram_pj"] for e in layers.values()), step["sram_pj"])
        energy = report["energy"]
        self.assertEqual((energy["e2e_dram_pj"], energy["e2e_sram_pj"], energy["e2e_total_pj"]),
                         (3600, 31050, 34650))
        self.assertEqual((energy["dram_pj"], energy["sram_pj"]), ({"prefill": 3600}, {"prefill": 31050}))
        self.assertEqual(energy["coefficients"], COEFFICIENTS)
        self.assertNotIn("reasons", energy)
        self.assertEqual(self.find(report["structure_parts"]["prefill"], part="output")["energy"]["dram_pj"], 600)
        self.assertEqual(self.find(report["structure_parts"]["prefill"], part="attn", layer=1)["energy"]["dram_pj"],
                         2000)

    def test_no_counters_and_no_coefficients_say_why(self) -> None:
        rows, _ = structure_layout()
        report = self.build(rows)
        self.assertEqual(report["energy"]["reasons"], {"dram": "no-counters", "sram": "no-counters"})
        for key in ("e2e_dram_pj", "e2e_sram_pj", "e2e_total_pj"):
            self.assertNotIn(key, report["energy"])
        layer = report["structure_layers"]["decode"][0]["energy"]
        self.assertEqual(layer, {"estimated": False, "reasons": {"dram": "no-counters", "sram": "no-counters"}})
        missing = self.two_layers(sram=(None, "cacti-missing"))
        self.assertEqual(missing["energy"]["reasons"], {"sram": "cacti-missing"})
        self.assertEqual(missing["energy"]["e2e_dram_pj"], 3600)
        self.assertNotIn("e2e_total_pj", missing["energy"])
        self.assertNotIn("coefficients", missing["energy"])

    def test_each_sram_counter_is_required_for_window_energy_but_not_node_energy(self) -> None:
        rows = part_run(1000, 400, (10, 20, 30, 40), *op(100, 200, "mul_mat", "a"))
        trace = [work(120, 110, rows=(10, 20, 30, 40))]
        for name in SRAM_ROWS:
            with self.subTest(counter=name):
                report = self.build([row for row in rows if row.name != name], trace)
                self.assertEqual(report["totals_e2e"]["energy"], {
                    "estimated": False, "dram_pj": 400, "reasons": {"sram": "missing-sram-counters"},
                })
                part = self.find(report["structure_parts"]["prefill"], part="p")
                self.assertEqual(part["energy"], {
                    "estimated": False, "dram_pj": 400, "reasons": {"sram": "missing-sram-counters"},
                    "dram_unattributed_pj": 360,
                })
                node = self.find(report["structure_nodes"]["prefill"], node="a")
                self.assertEqual(node["energy"]["sram_pj"], 10 * 2 + 20 * 3 + 30 * 5 + 40 * 7 + LEAK * 100)

    def test_explicit_zero_sram_rows_keep_leakage_and_total(self) -> None:
        report = self.build(part_run(1000, 400, NO_ROWS))
        self.assertEqual(report["totals_e2e"]["energy"], {
            "estimated": False, "dram_pj": 400, "sram_pj": LEAK * 1000, "total_pj": 400 + LEAK * 1000,
        })

    def short_layout(self, k, dram):
        """The test_part_after_last_layer_is_outside_layers layout scaled by k: L1 measured [6k, 9k] holds `dram`."""
        z = NO_ROWS
        return measured([(0, "roi_begin", "dio.roi", 0, 0, z), (k, "step", "dio.step", 0, 0, z),
                         (2 * k, "layer", "dio.layer", 0, 0, z), (2 * k, "span_begin", "dio.part.attn", 0, 0, z),
                         (5 * k, "span_end", "dio.part.attn", 0, 0, z), (6 * k, "layer", "dio.layer", 1, 0, z),
                         (6 * k, "span_begin", "dio.part.attn", 0, 0, z), (9 * k, "span_end", "dio.part.attn", 0, dram, z),
                         (10 * k, "span_begin", "dio.part.output", 0, dram, z),
                         (14 * k, "span_end", "dio.part.output", 0, dram, z), (20 * k, "roi_end", "dio.roi", 0, dram, z)])

    def test_short_window_has_no_dram_energy(self) -> None:
        report = self.build(self.short_layout(1, 30))
        layer = self.find(report["structure_layers"]["prefill"], layer=1)["energy"]
        self.assertEqual(layer, {"estimated": False, "sram_pj": LEAK * 3, "reasons": {"dram": "window-too-short"}})
        # Scaled: L1 is 3 ms measured (14 ms to the next marker); its average power uses the measured 3 ms.
        report = self.build(self.short_layout(1000, 30000))
        row = self.find(report["structure_layers"]["prefill"], layer=1)
        self.assertEqual((row["us"], report["steps"][0]["layers"][1]["us"]), (3000, 14000))
        self.assertEqual((row["energy"]["dram_pj"], row["energy"]["sram_pj"]), (30000, LEAK * 3000))
        self.assertEqual(row["energy"]["total_pj"] / row["us"], 20)  # pJ/us = uW

    def test_part_with_equal_dram_snapshots_is_too_short_and_keeps_sram(self) -> None:
        """A 6.8 us part (as dio.part.embed) whose DRAM snapshots read the same although energy was consumed."""
        rows = measured([(0, "roi_begin", "dio.roi", 0, 0, NO_ROWS), (0, "step", "dio.step", 0, 500, NO_ROWS),
                         (100, "span_begin", "dio.part.embed", 0, 500, NO_ROWS),
                         (107, "span_end", "dio.part.embed", 0, 500, (120, 0, 0, 0)),
                         (1000, "roi_end", "dio.roi", 0, 900, (120, 0, 0, 0))])
        part = self.find(self.build(rows)["structure_parts"]["prefill"], part="embed")["energy"]
        self.assertEqual(part, {"estimated": False, "sram_pj": 120 * 2 + LEAK * 7, "reasons": {"dram": "window-too-short"}})

    def test_e2e_energy_includes_the_time_before_step_0(self) -> None:
        rows = measured([(0, "roi_begin", "dio.roi", 0, 0, NO_ROWS), (2, "step", "dio.step", 0, 0, (80, 0, 0, 0)),
                         (1002, "roi_end", "dio.roi", 0, 500, (80, 0, 0, 0))])
        report = self.build(rows)
        energy = report["energy"]
        self.assertEqual((energy["e2e_dram_pj"], energy["e2e_sram_pj"]), (500, 80 * 2 + LEAK * 1002))
        self.assertEqual(report["totals"]["prefill"]["energy"]["sram_pj"], LEAK * 1000)
        per_token = energy["e2e_total_pj"] / report["totals_e2e"]["tokens"]
        self.assertEqual((per_token, energy["e2e_total_pj"] / report["totals_e2e"]["us"]), (10680, 10680 / 1002))

    def test_node_dram_is_shared_by_the_nodes_active_at_each_instant(self) -> None:
        def nodes(*ops):
            report = self.build(part_run(2000, 100, NO_ROWS, *ops))
            part = self.find(report["structure_parts"]["prefill"], part="p")["energy"]
            return {row["node"]: row["energy"] for row in report["structure_nodes"]["prefill"]}, part

        found, part = nodes(*op(0, 2000, "mul_mat", "A", 1), *op(0, 2000, "mul_mat", "B", 2))
        self.assertEqual((found["A"]["dram_pj"], found["B"]["dram_pj"], part["dram_unattributed_pj"]), (50, 50, 0))
        self.assertTrue(found["A"]["dram_apportioned"])
        found, part = nodes(*op(0, 1000, "mul_mat", "A", 1))
        self.assertEqual((found["A"]["dram_pj"], part["dram_unattributed_pj"]), (50, 50))
        self.assertEqual(found["A"]["dram_pj"] + part["dram_unattributed_pj"], part["dram_pj"])

    def test_node_dram_is_apportioned_per_part_occurrence(self) -> None:
        """Two decode steps: 2 ms part occurrences using 100 and 900 pJ, node A active 75% and 25% of them."""
        z = NO_ROWS
        rows = measured([(0, "roi_begin", "dio.roi", 0, 0, z), (0, "step", "dio.step", 0, 0, z),
                         (100, "step", "dio.step", 1, 0, z), (100, "span_begin", "dio.part.p", 0, 0, z),
                         (2100, "span_end", "dio.part.p", 0, 100, z), (2200, "step", "dio.step", 2, 100, z),
                         (2200, "span_begin", "dio.part.p", 0, 100, z), (4200, "span_end", "dio.part.p", 0, 1000, z),
                         (4300, "roi_end", "dio.roi", 0, 1000, z)],
                        *op(100, 1600, "mul_mat", "A", 1), *op(2200, 2700, "mul_mat", "A", 1))
        report = self.build(rows)
        node = self.find(report["structure_nodes"]["decode"], node="A")["energy"]
        self.assertEqual(node["dram_pj"], (75 + 225) / 2)
        part = self.find(report["structure_parts"]["decode"], part="p")["energy"]
        from_means = part["dram_pj"] * (0.75 + 0.25) / 2  # mean part energy x mean share
        self.assertEqual((part["dram_pj"], from_means), (500, 250))
        self.assertNotEqual(node["dram_pj"], from_means)

    def ownership_run(self, trace, counts=True):
        """Part p [0, 1000]: node a (hart 0) and b (hart 1) overlap over [10, 50], node c runs [60, 80]."""
        rows = part_run(1000, 400, (60, 0, 0, 60), *op(10, 50, "x", "a"), *op(10, 50, "y", "b", 1),
                        *op(60, 80, "z", "c"))
        return self.build(rows, trace, counts=counts)

    def test_access_without_a_unique_owner_leaves_its_candidates_without_sram(self) -> None:
        report = self.ownership_run([work(21, 20, hart=2, rows=(60, 0, 0, 60))])
        nodes = {row["node"]: row["energy"] for row in report["structure_nodes"]["prefill"]}
        self.assertEqual(nodes["a"]["reasons"], {"sram": "unattributed-access"})
        self.assertEqual(nodes["b"]["reasons"], {"sram": "unattributed-access"})
        self.assertNotIn("total_pj", nodes["a"])
        self.assertEqual(nodes["c"]["sram_pj"], LEAK * 20)  # recorded zero accesses: leakage only
        part = self.find(report["structure_parts"]["prefill"], part="p")
        self.assertEqual(part["sram_rows_unattributed"], 120)
        self.assertEqual(part["energy"]["sram_pj"], 60 * 2 + 60 * 7 + LEAK * 1000)

    def test_node_without_recorded_counts_has_no_sram_while_its_layer_keeps_it(self) -> None:
        recorded = self.ownership_run([])
        unrecorded = self.ownership_run([], counts=False)
        self.assertEqual(self.find(recorded["structure_nodes"]["prefill"], node="c")["energy"]["sram_pj"], LEAK * 20)
        node = self.find(unrecorded["structure_nodes"]["prefill"], node="c")["energy"]
        self.assertEqual((node["reasons"], node["dram_pj"]), ({"sram": "no-trace-counts"}, 400 * 20 / 1000))
        for report in (recorded, unrecorded):
            part = self.find(report["structure_parts"]["prefill"], part="p")["energy"]
            self.assertEqual(part["sram_pj"], 60 * 2 + 60 * 7 + LEAK * 1000)

    def test_convolution_node_charges_its_conv_rows(self) -> None:
        conv = work(120, 110, "LOOP_CONV_WS", dur=10, rows=(100, 100, 0, 100), conv=1)
        report = self.build(part_run(1000, 400, (100, 100, 0, 100), *op(100, 200, "conv", "d")), [conv])
        node = self.find(report["structure_nodes"]["prefill"], node="d")
        self.assertEqual(sum(node[k] for k in llama_breakdown.COUNT_KEYS[1:]), 300)
        self.assertEqual(node["energy"]["sram_pj"], 100 * 2 + 100 * 3 + 100 * 7 + LEAK * 100)
        self.assertEqual((report["kernels"], report["kernel_calls"]), ({}, {}))

    def test_command_whose_accesses_leave_its_range_crosses_range(self) -> None:
        """Node e in L0 posts an MVOUT at 150 whose 50 ACC reads happen at 600, in L1."""
        z, r = NO_ROWS, (0, 0, 50, 0)
        rows = measured([(0, "roi_begin", "dio.roi", 0, 0, z), (0, "step", "dio.step", 0, 0, z),
                         (0, "layer", "dio.layer", 0, 0, z), (500, "layer", "dio.layer", 1, 100, z),
                         (1000, "roi_end", "dio.roi", 0, 200, r)], *op(100, 200, "mul_mat", "e"))
        report = self.build(rows, [work(600, 150, rows=r)])
        node = self.find(report["structure_nodes"]["prefill"], node="e")["energy"]
        self.assertEqual(node["reasons"], {"dram": "no-part-window", "sram": "crosses-range"})
        layers = {row["layer"]: row["energy"]["sram_pj"] for row in report["structure_layers"]["prefill"]}
        self.assertEqual((layers[0], layers[1]), (LEAK * 500, 50 * 5 + LEAK * 500))

    def test_node_spanning_a_unit_switch_has_no_sram(self) -> None:
        """Detailed until a dio_unit_off at 500 (drain to 510), atomic after; x [200, 700] crosses it."""
        rows = events(
            (0, 0, "roi_begin", "dio.roi"), *snapshot(0, 0, detailed=1), (0, 0, "step", "dio.step"),
            *snapshot(0, 0, detailed=1), *op(10, 100, "y", "y"), *op(200, 700, "x", "x"),
            (500, 0, "counter", C + "handoff", 1), *snapshot(500, 0, detailed=1), *snapshot(510, 0, detailed=1),
            (510, 0, "counter", C + "epoch", 1), *snapshot(510, 0, detailed=0), *snapshot(1000, 0, detailed=0),
            (1000, 0, "roi_end", "dio.roi"))
        rows.sort(key=lambda r: r.tick)
        report = self.build(rows, [work(300, 250, rows=(40, 0, 0, 0))])
        nodes = {row["node"]: row["energy"] for row in report["structure_nodes"]["prefill"]}
        self.assertEqual(nodes["x"]["reasons"]["sram"], "partial-detail")
        self.assertNotIn("sram_pj", nodes["x"])
        self.assertEqual(nodes["y"]["sram_pj"], LEAK * 90)
        self.assertEqual(report["energy"]["reasons"], {"dram": "partial-detail", "sram": "partial-detail"})

    def test_node_in_a_missing_shard_has_no_sram(self) -> None:
        from npu_summary import merge_summaries, reduce_trace

        def merged(path):
            reduce_trace(path, (0, 10**9))
            out = path.parent / "merged" / "npu-view.json"
            out.parent.mkdir()
            merge_summaries(out, [(path.with_name("npu-view.json"), 0)], missing=[(500, 1000)])
            return out

        rows = part_run(1000, 400, NO_ROWS, *op(100, 200, "mul_mat", "r"), *op(600, 700, "mul_mat", "m"))
        report = self.build(rows, [], view=merged)
        nodes = {row["node"]: row for row in report["structure_nodes"]["prefill"]}
        self.assertEqual(nodes["m"]["energy"]["reasons"], {"sram": "no-trace-counts"})
        self.assertEqual(nodes["r"]["energy"]["sram_pj"], LEAK * 100)
        op_row = self.find(report["structure"]["prefill"], node="m")
        self.assertIs(op_row["trace"], False)
        self.assertNotIn("cpu_us", op_row)
        self.assertIn("cpu_us", self.find(report["structure"]["prefill"], node="r"))

    def test_unfinished_commands_leave_their_node_without_sram(self) -> None:
        # A loop posted at 180 by node u's submission, started at 250 and cut before it retired.
        tile = loop(250, 180, c=0x100, stride=16, rows=(10, 0, 0, 0))
        cut = {"ph": "i", "name": "diollama_unfinished", "ts": 300, "args": {
            "command_id": tile[0]["args"]["command_id"], "parent_id": 0, "name": "LOOP_WS", "hart": 0, "posted": 180}}
        rows = part_run(1000, 400, (10, 0, 0, 0), *op(20, 80, "add", "v"),
                        *op(100, 200, "mul_mat", "u", inner=spans((110, 190, "npu.submit"))))
        report = self.build(rows, [*tile, cut])
        nodes = {row["node"]: row["energy"] for row in report["structure_nodes"]["prefill"]}
        self.assertEqual(nodes["u"]["reasons"], {"sram": "unfinished-command"})
        self.assertEqual(nodes["v"]["sram_pj"], LEAK * 60)
        self.assertEqual(self.find(report["structure_parts"]["prefill"], part="p")["energy"]["sram_pj"],
                         10 * 2 + LEAK * 1000)
        # An MVOUT posted by node u at 150, accepted after u ended and cut while it read the accumulator.
        cut = {"ph": "i", "name": "diollama_unfinished", "ts": 300, "args": {
            "command_id": 4242, "parent_id": 0, "name": "MVOUT", "hart": 0, "posted": 150}}
        report = self.build(part_run(1000, 400, (0, 0, 10, 0), *op(20, 80, "add", "v"),
                                     *op(100, 200, "mul_mat", "u")), [cut])
        nodes = {row["node"]: row["energy"] for row in report["structure_nodes"]["prefill"]}
        self.assertEqual(nodes["u"]["reasons"], {"sram": "unfinished-command"})
        self.assertEqual(nodes["v"]["sram_pj"], LEAK * 60)

    def test_part_npu_activity_between_nodes_stays_in_the_part(self) -> None:
        """Busy 4 us and 120 SPAD reads between nodes a [10, 50] and c [60, 80] (no node runs at 52)."""
        busy = {"ph": "X", "name": "compute", "tid": 2, "ts": 52, "dur": 4}
        report = self.build(part_run(1000, 400, (120, 0, 0, 0), *op(10, 50, "x", "a"), *op(60, 80, "z", "c")),
                            [busy, work(52, 51, hart=2, rows=(120, 0, 0, 0))])
        part = self.find(report["structure_parts"]["prefill"], part="p")
        self.assertEqual((part["npu_busy_us"], part["energy"]["sram_pj"]), (4, 120 * 2 + LEAK * 1000))
        nodes = [row["energy"]["sram_pj"] for row in report["structure_nodes"]["prefill"]]
        self.assertLess(sum(nodes), part["energy"]["sram_pj"])
        self.assertEqual((part["energy"]["dram_pj"] + part["energy"]["sram_pj"]) / part["us"], (400 + 10240) / 1000)

    def sampled(self, kinds, marks=(1000, 2000, 2999), layers=False):
        """Three 1 ms steps using 500 pJ DRAM each; `kinds` are the windows' roles [(begin, end, kind)]."""
        z = NO_ROWS
        groups = [(0, "roi_begin", "dio.roi", 0, 0, z)]
        for step in range(3):
            groups.append((1000 * step, "step", "dio.step", step, 500 * step, z))
            if layers:
                groups += [(1000 * step, "layer", "dio.layer", 0, 500 * step, z),
                           (1000 * step + 500, "layer", "dio.layer", 1, 500 * step + 250, z)]
        groups.append((3000, "roi_end", "dio.roi", 0, 1500, z))
        rows = measured(groups, *((t, 0, "mark", dio_report.TOKEN_MARK) for t in marks))
        intervals = [{"begin": a, "end": b, "kind": kind, "source_ticks": b - a, "mismatch_ticks": []}
                     for a, b, kind in kinds]
        return self.build(rows, intervals=intervals)

    def test_reused_windows_are_estimated(self) -> None:
        report = self.sampled([(0, 1000, "detailed"), (1000, 2000, "reused"), (2000, 3000, "reused")])
        self.assertEqual([(s["estimated"], s["dram_pj"]) for s in report["steps"]],
                         [(False, 500), (True, 500), (True, 500)])
        self.assertEqual((report["energy"]["e2e_dram_pj"], report["energy"]["estimated"]), (1500, True))
        self.assertEqual((report["totals"]["prefill"]["energy"]["estimated"],
                          report["totals"]["decode"]["energy"]["estimated"]), (False, True))
        self.assertEqual((report["ttft_estimated"], report["tpot_estimated"]), (False, True))
        modeled = self.sampled([(0, 1000, "modeled"), (1000, 3000, "detailed")])
        self.assertEqual([s["estimated"] for s in modeled["steps"]], [True, False, False])
        self.assertEqual((modeled["ttft_estimated"], modeled["tpot_estimated"]), (True, False))

    def test_reused_prefill_tail_makes_tpot_estimated(self) -> None:
        report = self.sampled([(0, 900, "detailed"), (900, 1000, "reused"), (1000, 3000, "detailed")],
                              marks=(900, 2000, 2999))
        self.assertEqual((report["ttft_estimated"], report["tpot_estimated"]), (False, True))
        plain = self.sampled([(0, 3000, "detailed")])
        self.assertEqual((plain["ttft_estimated"], plain["tpot_estimated"]), (False, False))

    def test_layer_mean_is_estimated_when_any_step_reused_it(self) -> None:
        mixed = self.sampled([(0, 2000, "detailed"), (2000, 3000, "reused")], layers=True)
        layer = self.find(mixed["structure_layers"]["decode"], layer=1)
        self.assertEqual((layer["estimated"], layer["energy"]["estimated"], layer["energy"]["dram_pj"]),
                         (True, True, 250))
        detailed = self.sampled([(0, 3000, "detailed")], layers=True)
        layer = self.find(detailed["structure_layers"]["decode"], layer=1)
        self.assertEqual((layer["estimated"], layer["energy"]["estimated"]), (False, False))

    def test_modeled_window_uses_its_source_length_for_the_short_test(self) -> None:
        rows = measured([(0, "roi_begin", "dio.roi", 0, 0, NO_ROWS), (0, "step", "dio.step", 0, 0, NO_ROWS),
                         (100, "span_begin", "dio.part.p", 0, 0, NO_ROWS),
                         (610, "span_end", "dio.part.p", 0, 50, NO_ROWS), (1000, "roi_end", "dio.roi", 0, 60, NO_ROWS)])
        window = {"begin": 100, "end": 610, "kind": "modeled", "mismatch_ticks": []}
        part = self.find(self.build(rows, intervals=[{**window, "source_ticks": 490}])["structure_parts"]["prefill"],
                         part="p")["energy"]
        self.assertEqual((part["estimated"], part["reasons"]), (True, {"dram": "window-too-short"}))
        part = self.find(self.build(rows, intervals=[{**window, "source_ticks": 510}])["structure_parts"]["prefill"],
                         part="p")["energy"]
        self.assertEqual(part["dram_pj"], 50)

    def test_part_edge_without_a_donor_snapshot_is_a_boundary_mismatch(self) -> None:
        rows = measured([(0, "roi_begin", "dio.roi", 0, 0, NO_ROWS), (0, "step", "dio.step", 0, 0, NO_ROWS),
                         (1000, "roi_end", "dio.roi", 0, 60, NO_ROWS)], *spans((100, 700, "dio.part.p")))
        plain = self.find(self.build(rows)["structure_parts"]["prefill"], part="p")
        self.assertEqual(plain["energy"]["reasons"]["dram"], "no-boundary-snapshot")
        window = {"begin": 0, "end": 1000, "kind": "reused", "source_ticks": 1000, "mismatch_ticks": [100, 700]}
        part = self.find(self.build(rows, intervals=[window])["structure_parts"]["prefill"], part="p")
        self.assertEqual(part["unavailable"][DRAM], dio_studio.DONOR_MISMATCH)
        self.assertEqual(part["energy"]["reasons"], {"dram": dio_studio.DONOR_MISMATCH,
                                                     "sram": dio_studio.DONOR_MISMATCH})

    def test_forced_reconstruction_without_steps_says_why_e2e_target_counts_are_absent(self) -> None:
        rows = events((0, 0, "roi_begin", "dio.roi"), (10, 0, "counter", C + "insts", 100),
                      (10, 0, "counter", C + "gemmini_commands", 3), (10, 0, "roi_end", "dio.roi"))
        report = self.build(rows, step0_baseline={C + "insts": {0: 5}})
        self.assertEqual(report["e2e"]["unavailable"], {C + "insts": "no-steps", C + "gemmini_commands": "no-steps"})

    def test_write_reports_reads_the_sidecar_step0_baseline_with_int_harts(self) -> None:
        """A reconstruction: the target's insts sit before the step rows and count from roi_begin, so step 0
        holds the 5 instructions before its marker unless the sidecar's baseline (hart keys as text) is applied."""
        sram = ["\t".join(map(str, row)) for row in snapshot(0, 0)[1:]]
        lines = ["0\t0\troi_begin\tdio.roi\t0", *sram, f"10\t0\tcounter\t{C}insts\t5", "10\t0\tstep\tdio.step\t0",
                 f"20\t0\tcounter\t{C}insts\t105", "20\t0\tstep\tdio.step\t1", f"30\t0\tcounter\t{C}insts\t205",
                 *(line.replace("0\t", "30\t", 1) for line in sram), "30\t0\troi_end\tdio.roi\t0"]
        sidecar = ["begin\tend\tstep\tlayer\tkind\tsource\tsource_ticks\treason\tmismatch_ticks\tstep0_baseline",
                   "0\t20\t0\t\tdetailed\ts0\t20\t\t\t" + json.dumps({C + "insts": {"0": 5}}),
                   "20\t30\t1\t\treused\ts0\t10\t\t\t"]
        with TemporaryDirectory() as temp:
            run = Path(temp)
            (run / dio_events.EVENTS).write_text("\n".join([dio_events.HEADER, *lines]) + "\n")
            (run / "diollama-intervals.tsv").write_text("\n".join(sidecar) + "\n")
            dio_studio.write_reports(run, "")
            report = json.loads((run / "report.json").read_text())
        self.assertEqual(report["steps"][0]["counters"][C + "insts"], {"0": 100 - 5})
        self.assertEqual(report["e2e"]["counters"][C + "insts"], {"0": 200})
        self.assertEqual([s["estimated"] for s in report["steps"]], [False, True])
        self.assertEqual(report["energy"]["reasons"]["sram"], "no-geometry")
