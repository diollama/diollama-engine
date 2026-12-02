import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dio_events
import dio_report

TPS = 10**6  # one tick is one microsecond

COUNTERS = {
    100: (1000, 500, 10, 0),
    200: (3000, 1500, 50, 7),
    400: (5000, 2000, 90, 10),
}


def counters(tick):
    cycles0, cycles1, insts0, gemmini = COUNTERS[tick]
    return [
        (tick, 0, "counter", "dio.counter.cycles", cycles0),
        (tick, 1, "counter", "dio.counter.cycles", cycles1),
        (tick, 0, "counter", "dio.counter.insts", insts0),
        (tick, 0, "counter", "dio.counter.gemmini_commands", gemmini),
    ]


SPECS = [
    (100, 0, "version", "dio.version", 65536),
    (100, 0, "roi_begin", "roi", 0),
    (100, 0, "step", "step", 0),
    *counters(100),
    (100, 0, "layer", "layer", 0),
    (110, 0, "span_begin", "quant.activation", 0),
    (120, 0, "span_begin", "quant.exsia.scale", 0),
    (130, 0, "span_end", "quant.exsia.scale", 0),
    (150, 0, "span_end", "quant.activation", 0),
    (160, 0, "layer", "layer", 1),
    (180, 1, "span_begin", "quant.activation", 0),
    (190, 1, "span_end", "quant.activation", 0),
    (200, 0, "mark", "llama.token", 0),
    (200, 0, "metric", "llama.token_id", 42),
    (200, 0, "metric", "rmd.outliers", 3),
    (200, 0, "step", "step", 1),
    *counters(200),
    (200, 0, "layer", "layer", 0),
    (300, 0, "layer", "layer", 1),
    (350, 0, "mark", "llama.token", 0),
    (350, 0, "metric", "llama.token_id", 7),
    (350, 0, "metric", "rmd.outliers", 5),
    (400, 0, "roi_end", "roi", 0),
    *counters(400),
]


def rows_of(specs):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "e.tsv"
        path.write_text("\n".join([dio_events.HEADER, *("\t".join(map(str, s)) for s in specs)]) + "\n")
        return dio_events.parse(path)


def make(specs=SPECS):
    return dio_report.report(rows_of(specs), TPS)


class ReportTest(unittest.TestCase):
    def test_roi(self):
        self.assertEqual(make()["roi"], {"begin": 100, "end": 400, "us": 300})

    def test_ttft_tpot_and_tokens(self):
        rep = make()
        self.assertEqual(rep["ttft_us"], 100)
        self.assertEqual(rep["tpot_us"], 150)
        self.assertEqual(rep["tokens"], [42, 7])

    def test_tpot_is_mean_of_intervals(self):
        extra = [(380, 0, "mark", "llama.token", 0)]
        specs = sorted(SPECS + extra, key=lambda s: s[0])
        self.assertEqual(make(specs)["tpot_us"], (150 + 30) / 2)

    def test_missing_token_marks(self):
        specs = [s for s in SPECS if s[3] not in ("llama.token", "llama.token_id")]
        rep = make(specs)
        self.assertIsNone(rep["ttft_us"])
        self.assertIsNone(rep["tpot_us"])
        self.assertEqual(rep["tokens"], [])

    def test_single_token_mark_has_no_tpot(self):
        specs = [s for s in SPECS if s[:4] != (350, 0, "mark", "llama.token")]
        rep = make(specs)
        self.assertEqual(rep["ttft_us"], 100)
        self.assertIsNone(rep["tpot_us"])

    def test_steps_and_layer_windows(self):
        steps = make()["steps"]
        self.assertEqual([(s["step"], s["begin_tick"], s["end_tick"], s["us"]) for s in steps],
                         [(0, 100, 200, 100), (1, 200, 400, 200)])
        self.assertEqual(steps[0]["layers"], [{"layer": 0, "us": 60}, {"layer": 1, "us": 40}])
        self.assertEqual(steps[1]["layers"], [{"layer": 0, "us": 100}, {"layer": 1, "us": 100}])

    def test_layer_markers_on_other_harts_are_ignored(self):
        specs = sorted(SPECS + [(170, 1, "layer", "layer", 5)], key=lambda s: s[0])
        self.assertEqual(make(specs)["steps"][0]["layers"], make()["steps"][0]["layers"])

    def test_counter_deltas(self):
        steps = make()["steps"]
        self.assertEqual(steps[0]["counters"], {
            "dio.counter.cycles": {0: 2000, 1: 1000},
            "dio.counter.insts": {0: 40},
            "dio.counter.gemmini_commands": {0: 7},
        })
        self.assertEqual(steps[1]["counters"], {
            "dio.counter.cycles": {0: 2000, 1: 500},
            "dio.counter.insts": {0: 40},
            "dio.counter.gemmini_commands": {0: 3},
        })

    def test_span_totals_and_self_time(self):
        spans = make()["spans"]
        self.assertEqual(spans["quant.activation"], {"count": 2, "total_us": 40 + 10, "self_us": 30 + 10,
                                                     "harts": [0, 1]})
        self.assertEqual(spans["quant.exsia.scale"], {"count": 1, "total_us": 10, "self_us": 10, "harts": [0]})

    def test_top_level_span_totals_per_step(self):
        steps = make()["steps"]
        self.assertEqual(steps[0]["spans"], {"quant.activation": 50})
        self.assertEqual(steps[1]["spans"], {})

    def test_metrics(self):
        metrics = make()["metrics"]
        self.assertEqual(metrics["rmd.outliers"], {"count": 2, "sum": 8, "min": 3, "max": 5})
        self.assertEqual(metrics["llama.token_id"], {"count": 2, "sum": 49, "min": 7, "max": 42})

    def test_ticks_per_second_scales_times(self):
        rep = dio_report.report(rows_of(SPECS), 10**12)
        self.assertAlmostEqual(rep["ttft_us"], 100e-6)
        self.assertAlmostEqual(rep["roi"]["us"], 300e-6)

    def test_render_mentions_missing_token_marks(self):
        specs = [s for s in SPECS if s[3] not in ("llama.token", "llama.token_id")]
        text = dio_report.render(make(specs))
        self.assertIn("TTFT: n/a", text)
        self.assertIn("step 0: 100.000 us", text)


if __name__ == "__main__":
    unittest.main()
