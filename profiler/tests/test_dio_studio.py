"""Studio event projection tests, independent of Docker and the guest."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dio_events
import dio_studio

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
        self.assertEqual(timeline["stages"]["quantize"][0], [1753.993, 2286.686, []])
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
        self.assertEqual(timeline["stages"]["quantize"], [[3, 8, [["quant.exsia.local", 3, 3, 6]]]])
        self.assertEqual([(s["hart"], s["depth"]) for s in timeline["spans"]], [(0, 0), (0, 1), (0, 2), (1, 0)])
        self.assertIsNone(report["ttft_us"])

    def test_incomplete_roi_is_not_published_as_measured(self) -> None:
        with self.assertRaisesRegex(dio_events.FormatError, "complete llama ROI"):
            dio_studio.build(self.rows[:-1], self.simout, PROMPT)
