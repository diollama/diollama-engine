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
    *counters(400),
    (400, 0, "roi_end", "roi", 0),
]


def rows_of(specs):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "e.tsv"
        path.write_text("\n".join([dio_events.HEADER, *("\t".join(map(str, s)) for s in specs)]) + "\n")
        return dio_events.parse(path)


def make(specs=SPECS):
    return dio_report.report(rows_of(specs), TPS)


class ReportTest(unittest.TestCase):
    def test_incomplete_recorder_group_only_invalidates_its_side_of_seam(self) -> None:
        rank = "dio.counter.dram_rank0_energy_pj"
        sram = "dio.counter.gemmini_acc_write_rows"
        start, end, seam = 100, 300, 200

        def snapshot(tick: int, dram: int, writes: int) -> list[dio_events.Row]:
            return [dio_events.Row(tick, 0, "counter", rank, dram, 0),
                    dio_events.Row(tick, 0, "counter", sram, writes, 0)]

        left, right = "shard0/recorder", "shard1/recorder"
        epoch = dio_events.Row(seam, 0, "counter", dio_events.EPOCH, 1, 0)
        rows = [
            dio_events.Row(start, 0, "roi_begin", "dio.roi", 0, 0),
            dio_events.Row(start, 0, "step", "dio.step", 0, 0),
            *dio_events.group_rows(snapshot(start, 0, 0), left, "roi_begin"),
            *dio_events.group_rows(snapshot(seam, 10, 3), left, "close_step", 1),
            *dio_events.group_rows([epoch], "seam0", "epoch"),
            dio_events.Row(seam, 0, "step", "dio.step", 1, 0),
            *dio_events.group_rows(snapshot(seam, 0, 0), right, "close_step"),
            *dio_events.group_rows(snapshot(end, 20, 7), right, "exit", 1),
            dio_events.Row(end, 0, "roi_end", "dio.roi", 0, 0),
        ]
        baseline = dio_report.report(rows, TPS)["steps"]
        self.assertEqual([(s["dram_pj"], s["sram_rows_detailed"]) for s in baseline], [(10, 3), (20, 7)])
        for affected, scope in enumerate((left, right)):
            with self.subTest(scope=scope):
                deleted = next(i for i, r in enumerate(rows) if (r.scope, r.tick, r.name) == (scope, seam, rank))
                damaged = dio_report.report(rows[:deleted] + rows[deleted + 1:], TPS)["steps"]
                step = damaged[affected]
                self.assertEqual(step["reasons"], {"dram": "incomplete-snapshot", "sram": "incomplete-snapshot"})
                self.assertNotIn("dram_pj", step)
                self.assertNotIn("sram_rows_detailed", step)
                self.assertEqual(damaged[1 - affected], baseline[1 - affected])

    def test_missing_settlement_rank_does_not_invalidate_opening_side_or_sram(self):
        rows = rows_of([
            (100, 0, "roi_begin", "dio.roi", 0),
            (100, 0, "step", "dio.step", 0),
            (100, 0, "counter", "dio.counter.dram_rank0_energy_pj", 0, "left"),
            (100, 0, "counter", "dio.counter.gemmini_acc_write_rows", 0, "left"),
            (100, 0, "counter", "dio.counter.group_index", 0, "left", "roi_begin"),
            (100, 0, "counter", "dio.counter.group", 0, "left", "roi_begin",
             "dram_rank0_energy_pj@0,gemmini_acc_write_rows@0"),
            (200, 0, "counter", "dio.counter.dram_rank0_energy_pj", 10, "left"),
            (200, 0, "counter", "dio.counter.gemmini_acc_write_rows", 3, "left"),
            (200, 0, "counter", "dio.counter.group_index", 1, "left", "close_step"),
            (200, 0, "counter", "dio.counter.group", 1, "left", "close_step",
             "dram_rank0_energy_pj@0,gemmini_acc_write_rows@0"),
            (200, 0, "counter", "dio.counter.close_step", 200, "exit/settle"),
            (200, 0, "counter", "dio.counter.group_index", 0, "exit/settle", "settle"),
            (200, 0, "counter", "dio.counter.group", 0, "exit/settle", "settle",
             "close_step@0,dram_rank0_energy_pj@0"),
            (200, 0, "counter", "dio.counter.epoch", 1, "seam"),
            (200, 0, "counter", "dio.counter.group_index", 0, "seam", "epoch"),
            (200, 0, "counter", "dio.counter.group", 0, "seam", "epoch", "epoch@0"),
            (200, 0, "step", "dio.step", 1),
            (200, 0, "counter", "dio.counter.dram_rank0_energy_pj", 0, "right"),
            (200, 0, "counter", "dio.counter.gemmini_acc_write_rows", 0, "right"),
            (200, 0, "counter", "dio.counter.group_index", 0, "right", "close_step"),
            (200, 0, "counter", "dio.counter.group", 0, "right", "close_step",
             "dram_rank0_energy_pj@0,gemmini_acc_write_rows@0"),
            (300, 0, "counter", "dio.counter.dram_rank0_energy_pj", 20, "right"),
            (300, 0, "counter", "dio.counter.gemmini_acc_write_rows", 7, "right"),
            (300, 0, "roi_end", "dio.roi", 0),
            (300, 0, "counter", "dio.counter.group_index", 1, "right", "exit"),
            (300, 0, "counter", "dio.counter.group", 1, "right", "exit",
             "dram_rank0_energy_pj@0,gemmini_acc_write_rows@0"),
        ])
        report = dio_report.report(rows, TPS)
        left, right = report["steps"]
        self.assertEqual(left["reasons"]["dram"], "incomplete-snapshot")
        self.assertNotIn("dram_pj", left)
        self.assertEqual(left["sram_rows_detailed"], 3)
        self.assertEqual(right["dram_pj"], 20)
        self.assertEqual(right["sram_rows_detailed"], 7)
        self.assertEqual(report["e2e"]["reasons"]["dram"], "incomplete-snapshot")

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
        legacy = [[{k: x[k] for k in ("layer", "us")} for x in s["layers"]] for s in steps]
        self.assertEqual(legacy[0], [{"layer": 0, "us": 60}, {"layer": 1, "us": 40}])
        self.assertEqual(legacy[1], [{"layer": 0, "us": 100}, {"layer": 1, "us": 100}])
        measured = [[(x["measured_begin_tick"], x["measured_end_tick"], x["measured_us"], x["counters"])
                     for x in s["layers"]] for s in steps]
        # Without part spans a layer ends at the next marker; no layer marker has a snapshot here.
        self.assertEqual(measured, [[(100, 160, 60, {}), (160, 200, 40, {})],
                                    [(200, 300, 100, {}), (300, 400, 100, {})]])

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


C = "dio.counter."
DRAM = C + "dram_rank0_energy_pj"
CYCLES = C + "cycles"
INSTS = C + "insts"
MACS = C + "gemmini_macs"
NAMES = {"dram": DRAM, "cycles": CYCLES, "insts": INSTS, "macs": MACS, "spad": C + "gemmini_spad_read_rows",
         "cmds": C + "gemmini_commands"}
MARKER_NAMES = {"roi_begin": "dio.roi", "roi_end": "dio.roi", "step": "dio.step", "layer": "dio.layer"}


def snap(tick, detailed=None, **values):
    """One counter snapshot; a value is for hart 0, or a {hart: value} dict."""
    rows = [] if detailed is None else [(tick, 0, "counter", C + "detailed", detailed)]
    for short, value in values.items():
        for hart, v in (value.items() if isinstance(value, dict) else [(0, value)]):
            rows.append((tick, hart, "counter", NAMES[short], v))
    return rows


def ctl(tick, name, value=0):
    return [(tick, 0, "counter", C + name, value)]


def m(tick, kind, arg: int | str = 0, detailed=None, **values):
    """A marker row with the recorder's snapshot: after it, before it for roi_end. kind begin/end = a part."""
    if kind in ("begin", "end"):
        row = (tick, 0, f"span_{kind}", f"dio.part.{arg}", 0)
    else:
        row = (tick, 0, kind, MARKER_NAMES[kind], arg)
    rows = snap(tick, detailed, **values)
    return [*rows, row] if kind == "roi_end" else [row, *rows]


def rep(*groups, **kwargs):
    return dio_report.report(rows_of([row for group in groups for row in group]), TPS, **kwargs)


def merged(*shards):
    """dio_events.merge over shard files [(rows, a, b)]."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, (rows, a, b) in enumerate(shards):
            path = Path(d) / f"s{i}.tsv"
            path.write_text("\n".join([dio_events.HEADER, *("\t".join(map(str, r)) for r in rows)]) + "\n")
            paths.append((path, a, b))
        return dio_events.merge(paths)


def dram(window):
    return window["counters"].get(DRAM, {}).get(0)


def layer_parts(*layers, step=0, start=0, base=0):
    """One step from tick `start`: layers of [part names] (2 ticks per part, layers 10 ticks apart) then an
    output part that alone adds 50 to DRAM, which is `base` before it; returns (rows, end tick)."""
    rows = [*m(start, "step", step, dram=base)]
    for n, names in enumerate(layers):
        t = start + 10 * n
        rows += m(t, "layer", n, dram=base)
        for i, name in enumerate(names):
            rows += [*m(t + 2 * i, "begin", name, dram=base), *m(t + 2 * i + 1, "end", name, dram=base)]
    t = start + 10 * len(layers) - 3
    rows += [*m(t, "begin", "output", dram=base), *m(t + 2, "end", "output", dram=base + 50)]
    return rows, t + 2


class CounterProtocolTest(unittest.TestCase):
    def assertNoGaps(self, report):
        self.assertEqual(report["counter_gaps"], [])

    def test_a_seam_cut_step_sums_its_layers(self):
        """(a) Step 0 is cut by a seam at layer 1; the right shard restarts cycles near 0. The old rule took
        counters[step 1 tick] - counters[step 0 tick] = 250 - 1000 = -750 cycles for step 0."""
        rows = merged(
            ([*m(100, "roi_begin"), *m(100, "step", 0, cycles=1000), *m(100, "layer", 0),
              *m(160, "layer", 1, cycles=3000)], 100, 160),
            ([*m(900, "layer", 1, cycles=50), *m(920, "step", 1, cycles=250), *m(940, "roi_end", cycles=300)],
             900, 940))
        report = dio_report.report(rows, TPS)
        step = report["steps"][0]
        layers = [x["counters"][CYCLES][0] for x in step["layers"]]
        self.assertEqual(layers, [2000, 200])
        self.assertEqual(step["counters"][CYCLES][0], sum(layers))
        self.assertEqual(report["steps"][1]["counters"][CYCLES][0], 50)
        self.assertNoGaps(report)

    def test_b_same_tick_epoch_is_not_crossed(self):
        """(b) pre-reset snapshot, epoch, post-reset snapshot at one tick: neither window crosses it."""
        report = rep(m(0, "roi_begin"), m(0, "step", 0, dram=100),
                     m(100, "step", 1, dram=500), ctl(100, "epoch", 1), snap(100, dram=0),
                     m(200, "roi_end", dram=30))
        self.assertEqual([dram(s) for s in report["steps"]], [400, 30])
        self.assertEqual(dram(report["e2e"]), 430)
        self.assertNoGaps(report)

    def test_c_missing_begin_snapshot_gives_no_delta(self):
        """(c) Step 1's marker has no DRAM snapshot: neither step around it has a DRAM delta."""
        report = rep(m(0, "roi_begin"), m(0, "step", 0, dram=0, cycles=0), m(100, "step", 1, cycles=10),
                     m(200, "roi_end", dram=70, cycles=30))
        self.assertEqual([dram(s) for s in report["steps"]], [None, None])
        self.assertEqual([s["unavailable"] for s in report["steps"]], [{DRAM: "no-boundary-snapshot"}] * 2)
        self.assertEqual([s["counters"][CYCLES][0] for s in report["steps"]], [10, 20])
        self.assertEqual(dram(report["e2e"]), 70)
        self.assertNoGaps(report)

    def test_d_negative_pair_invalidates_enclosing_windows(self):
        """(d) 100 -> 130 -> 5 -> 15 inside step 1 without an epoch: no value (not 40), listed as gaps."""
        report = rep(m(0, "roi_begin"), m(0, "step", 0, dram=0), m(100, "step", 1, dram=100),
                     m(120, "begin", "x", dram=130), m(150, "end", "x", dram=5), m(200, "roi_end", dram=15))
        self.assertEqual(dram(report["steps"][0]), 100)
        self.assertIsNone(dram(report["steps"][1]))
        self.assertIsNone(dram(report["e2e"]))
        gaps = report["counter_gaps"]
        for window in ("step:1", "e2e", "step:1/part:x@120"):
            self.assertIn({"name": DRAM, "hart": 0, "window": window}, gaps)
        self.assertNotIn("step:0", [g["window"] for g in gaps])

    F = [*m(0, "roi_begin", dram=0), *m(0, "step", 0, dram=0), *m(0, "layer", 0, dram=0),
         *m(0, "begin", "attn", dram=0), *m(3, "end", "attn", dram=0),
         *m(6, "layer", 1, dram=0), *m(6, "begin", "attn", dram=0), *m(9, "end", "attn", dram=5),
         *m(10, "begin", "output", dram=5), *m(20, "end", "output", dram=705), *m(20, "roi_end", dram=705)]

    def test_f_output_head_is_outside_layers(self):
        """(f) Two layers then an output part; DRAM rises by 700 only during the output part."""
        step = rep(self.F)["steps"][0]
        self.assertEqual([dram(x) for x in step["layers"]], [0, 5])
        self.assertEqual(dram(step["outside_layers"]), 700)
        self.assertEqual(step["outside_layers"]["segments"], [[9, 20]])
        self.assertEqual(dram(step), 705)

    def test_f3_measured_layer_window_beside_legacy_us(self):
        """(f3) L1's legacy us spans ticks 6-20; its measured window and counters cover 6-9."""
        layer = rep(self.F)["steps"][0]["layers"][1]
        self.assertEqual(layer["us"], 14)
        self.assertEqual((layer["measured_begin_tick"], layer["measured_end_tick"], layer["measured_us"]), (6, 9, 3))
        self.assertEqual(dram(layer), 5)

    def test_f7_non_repeating_part_inside_a_layer(self):
        """(f7) L0 = A, X, B (B ends at 6), L1 at 8; DRAM 60 only in X, 25 only in ticks 6-8."""
        report = rep(m(0, "roi_begin", dram=0), m(0, "step", 0, dram=0), m(0, "layer", 0, dram=0),
                     m(1, "begin", "a", dram=0), m(2, "end", "a", dram=0), m(2, "begin", "x", dram=0),
                     m(4, "end", "x", dram=60), m(4, "begin", "b", dram=60), m(6, "end", "b", dram=60),
                     m(8, "layer", 1, dram=85), m(8, "begin", "a", dram=85), m(9, "end", "a", dram=85),
                     m(9, "begin", "b", dram=85), m(10, "end", "b", dram=85), m(12, "roi_end", dram=85))
        step = report["steps"][0]
        self.assertEqual(step["layers"][0]["measured_end_tick"], 6)
        self.assertEqual([dram(x) for x in step["layers"]], [60, 0])
        self.assertEqual(step["outside_layers"]["segments"], [[6, 8]])
        self.assertEqual(dram(step["outside_layers"]), 25)

    def test_f6_single_layer_end_is_unknown(self):
        """(f6) One layer (attn, ffn) then an output part with DRAM 50: no layer or outside value."""
        rows, end = layer_parts(["attn", "ffn"])
        step = rep(m(0, "roi_begin", dram=0), rows, m(end, "roi_end", dram=50))["steps"][0]
        self.assertEqual(step["layers"][0]["reason"], "layer-end-unknown")
        self.assertNotIn("counters", step["layers"][0])
        self.assertEqual(step["outside_layers"], {"reason": "layer-end-unknown"})
        output = next(p for p in step["parts"] if p["part"] == "output")
        self.assertEqual(dram(output), 50)
        self.assertEqual(dram(step), 50)

    def test_f10_tail_is_not_repeating_across_steps(self):
        """(f10) Step 0 ends at L1, step 1 at L2, each with an output part of DRAM 50: never charged to a layer."""
        first, end0 = layer_parts(["attn"], ["attn"])
        second, end1 = layer_parts(["attn"], ["attn"], ["attn"], step=1, start=end0 + 10, base=50)
        report = rep(m(0, "roi_begin", dram=0), first, second, m(end1, "roi_end", dram=100))
        for step in report["steps"]:
            self.assertEqual([dram(x) for x in step["layers"]], [0] * len(step["layers"]))
            self.assertEqual(dram(step["outside_layers"]), 50)
            self.assertEqual([dram(p) for p in step["parts"] if p["part"] == "output"], [50])
            self.assertEqual(dram(step), 50)

    def test_f9_last_layer_without_repeating_part(self):
        """(f9) L0: attn, L1: attn, L2: custom, then output with DRAM 50."""
        rows, end = layer_parts(["attn"], ["attn"], ["custom"])
        step = rep(m(0, "roi_begin", dram=0), rows, m(end, "roi_end", dram=50))["steps"][0]
        self.assertEqual([dram(x) for x in step["layers"][:2]], [0, 0])
        self.assertEqual(step["layers"][2]["reason"], "layer-end-unknown")
        self.assertEqual(step["outside_layers"], {"reason": "layer-end-unknown"})
        self.assertEqual([dram(p) for p in step["parts"] if p["part"] == "output"], [50])
        self.assertEqual(dram(step), 50)

    def test_f8_distinct_part_names_per_layer(self):
        """(f8) L0: p0, L1: p1, then output with DRAM 50."""
        rows, end = layer_parts(["p0"], ["p1"])
        step = rep(m(0, "roi_begin", dram=0), rows, m(end, "roi_end", dram=50))["steps"][0]
        self.assertEqual(dram(step["layers"][0]), 0)
        self.assertEqual(step["layers"][1]["reason"], "layer-end-unknown")
        self.assertEqual(step["outside_layers"], {"reason": "layer-end-unknown"})
        self.assertEqual([dram(p) for p in step["parts"] if p["part"] == "output"], [50])
        self.assertEqual(dram(step), 50)

    def test_f5_gap_between_layers_is_outside(self):
        """(f5) L0's measured window ends at 5, L1 begins at 8, 40 pJ only in ticks 5-8."""
        report = rep(m(0, "roi_begin", dram=0), m(0, "step", 0, dram=0), m(0, "layer", 0, dram=0),
                     m(0, "begin", "a", dram=0), m(2, "end", "a", dram=0), m(2, "begin", "x", dram=0),
                     m(3, "end", "x", dram=0), m(3, "begin", "b", dram=0), m(5, "end", "b", dram=0),
                     m(8, "layer", 1, dram=40), m(8, "begin", "a", dram=40), m(9, "end", "a", dram=40),
                     m(9, "begin", "b", dram=40), m(10, "end", "b", dram=40), m(10, "roi_end", dram=40))
        step = report["steps"][0]
        self.assertEqual([dram(x) for x in step["layers"]], [0, 0])
        self.assertEqual(dram(step["outside_layers"]), 40)
        self.assertEqual(sum(dram(x) for x in step["layers"]) + dram(step["outside_layers"]), dram(step))

    def test_f4_gap_inside_a_layer_keeps_outside(self):
        """(f4) DRAM decreases inside L1 and the output tail adds 700."""
        rows = [(t, h, k, n, v + 100 if k == "counter" and t < 9 else v) for t, h, k, n, v in self.F]
        rows = [(t, h, k, n, v + 85 if k == "counter" and t >= 9 else v) for t, h, k, n, v in rows]
        report = rep(rows)
        step = report["steps"][0]
        self.assertEqual(rows[next(i for i, r in enumerate(rows) if r[0] == 9 and r[2] == "counter")][4], 90)
        self.assertIsNone(dram(step["layers"][1]))
        self.assertIsNone(dram(step))
        self.assertEqual(dram(step["outside_layers"]), 700)
        self.assertIn({"name": DRAM, "hart": 0, "window": "step:0/layer:1"}, report["counter_gaps"])

    def test_f2_layer_ends_at_next_marker_for_time_and_counters(self):
        """(f2) test_dio_studio's layout: L0's part ends at 5, L0 ends at 6; DRAM 25 between 5 and 6."""
        report = rep(m(0, "roi_begin", dram=0), m(1, "step", 0, dram=0), m(2, "layer", 0, dram=0),
                     m(2, "begin", "attn", dram=0), m(5, "end", "attn", dram=0),
                     m(6, "layer", 1, dram=25), m(6, "begin", "attn", dram=25), m(9, "end", "attn", dram=25),
                     m(10, "begin", "output", dram=25), m(14, "end", "output", dram=25),
                     m(20, "roi_end", dram=25))
        layer = report["steps"][0]["layers"][0]
        self.assertEqual((layer["measured_end_tick"], layer["measured_us"]), (6, 4))
        self.assertEqual(dram(layer), 25)

    def test_g_timed_handoff_counts_drain_once(self):
        """(g) dio_switch between timed CPUs: 1,000-tick drain with DRAM +40 and old-CPU cycles +1000."""
        report = rep(m(0, "roi_begin", detailed=1, dram=0, cycles=0), m(0, "step", 0, 1, dram=0, cycles=0),
                     m(2000, "step", 1, 1, dram=100, cycles=5000), ctl(2000, "handoff", 1),
                     ctl(2000, "close_step", 2000), snap(2000, 1, dram=100, cycles=5000), ctl(2000, "epoch", 1),
                     snap(2000, 1, dram=0, cycles=0),
                     snap(3000, 1, dram=40, cycles=1000), ctl(3000, "epoch_cpu", 1), snap(3000, 1, dram=40, cycles=3),
                     m(10000, "roi_end", detailed=1, dram=140, cycles=7003))
        e2e = report["e2e"]
        self.assertEqual(e2e["counter_coverage"], 1)
        self.assertEqual(dram(e2e), 240)
        self.assertEqual(e2e["counters"][CYCLES][0], 13000)
        self.assertEqual(e2e["dram_pj"], 240)
        self.assertEqual([dram(s) for s in report["steps"]], [100, 140])
        self.assertNoGaps(report)

    def test_h2_units_step_counts_only_the_detailed_unit(self):
        """(h2) 1,000 MACs in the atomic stretch, 400 in the detailed unit."""
        report = rep(m(0, "roi_begin", detailed=0, macs=0), m(0, "step", 0, 0, macs=0),
                     ctl(100, "handoff", 1), snap(100, 0, macs=1000),
                     snap(110, 0, macs=1000), ctl(110, "epoch", 1), snap(110, 1, macs=1000),
                     ctl(500, "handoff", 2), snap(500, 1, macs=1400),
                     snap(510, 1, macs=1400), ctl(510, "epoch", 2), snap(510, 0, macs=1400),
                     m(1000, "roi_end", detailed=0, macs=1400))
        step = report["steps"][0]
        self.assertEqual(step["counters"][MACS][0], 400)
        self.assertLess(step["counter_coverage"], 1)

    def test_h_unit_switches_inside_a_span(self):
        """(h) --dio-units: atomic 900 pJ, atomic-side drain 30, timed unit 60, timed-side drain 20, atomic again."""
        report = rep(m(0, "roi_begin"), m(0, "step", 0), m(0, "layer", 0, 0, dram=0, spad=0, cycles=0),
                     [(10, 0, "span_begin", "op.x", 0)],
                     ctl(100, "handoff", 1), snap(100, 0, dram=900, spad=300, cycles=5000),
                     snap(110, 0, dram=930, spad=300, cycles=5100), ctl(110, "epoch", 1),
                     snap(110, 1, dram=930, spad=300, cycles=7),
                     ctl(400, "handoff", 2), snap(400, 1, dram=990, spad=340, cycles=507),
                     snap(420, 1, dram=1010, spad=340, cycles=600), ctl(420, "epoch", 2),
                     snap(420, 0, dram=1010, spad=340, cycles=5100),
                     [(900, 0, "span_end", "op.x", 0)], m(1000, "roi_end", detailed=0, dram=1500, spad=400, cycles=6000))
        layer = report["steps"][0]["layers"][0]
        self.assertEqual(layer["counter_coverage"], (400 - 110) / (1000 - 10 - 20))
        self.assertNotIn("dram_pj", layer)
        self.assertEqual(layer["dram_detailed_pj"], 80)
        self.assertEqual(layer["sram_rows_detailed"], 40)
        self.assertNotIn("sram_pj", layer)
        self.assertEqual(layer["reasons"], {"dram": "partial-detail", "sram": "partial-detail"})
        self.assertEqual(layer["counters"][CYCLES][0], 593)

    def test_l_increment_before_roi_end_counted_once(self):
        """(l) DRAM 12 between the last layer marker and roi_end, snapshot before the roi_end row."""
        report = rep(m(0, "roi_begin", dram=0), m(0, "step", 0, dram=0), m(0, "layer", 0, dram=0),
                     m(50, "layer", 1, dram=0), m(100, "roi_end", dram=12))
        step = report["steps"][0]
        self.assertEqual([dram(x) for x in step["layers"]], [0, 12])
        self.assertEqual(dram(step), 12)
        self.assertEqual(dram(report["e2e"]), 12)

    def test_m0_step0_baseline(self):
        """(m0) Sampled: 10 target instructions before step 0 and 90 inside it."""
        report = rep(m(0, "roi_begin"), snap(5, insts=0), m(5, "step", 0), snap(50, insts=100), m(50, "roi_end"),
                     step0_baseline={INSTS: {0: 10}})
        self.assertEqual(report["steps"][0]["counters"][INSTS][0], 90)
        self.assertEqual(report["e2e"]["counters"][INSTS][0], 100)

    def test_m_reconstructed_target_counts_per_step(self):
        """(m) Target counts written before the step rows; E2E is the sum of the step deltas."""
        report = rep(m(100, "roi_begin"), snap(400, insts=0, cmds=0), m(400, "step", 0),
                     snap(600, insts=700, cmds=3), m(600, "step", 1), snap(900, insts=1600, cmds=5),
                     m(900, "roi_end"), step0_baseline={})
        self.assertEqual([s["counters"][INSTS][0] for s in report["steps"]], [700, 900])
        self.assertEqual(report["e2e"]["counters"][INSTS][0], 1600)
        self.assertEqual(report["e2e"]["counters"][NAMES["cmds"]][0], 5)
        self.assertEqual(report["steps"][0]["layers"], [])
        self.assertNoGaps(report)

    # The layout of a real sampled Studio run (runs/20261209-170148-e9045f): the target-derived counts of every
    # hart are written just before each step row and before roi_end, and no other counter exists.
    SAMPLED = [(0, 0, "roi_begin", "dio.roi", 0), (0, 1, "state", "dio.state.run", 0),
               *snap(5, insts={0: 0, 1: 0}, cmds=0), (5, 0, "step", "dio.step", 0),
               (6, 0, "layer", "dio.layer", 0), (20, 0, "layer", "dio.layer", 1),
               *snap(30, insts={0: 700, 1: 4000}, cmds=24), (30, 0, "step", "dio.step", 1),
               (31, 0, "layer", "dio.layer", 0), *snap(50, insts={0: 1600, 1: 9000}, cmds=40),
               (50, 0, "roi_end", "dio.roi", 0)]

    def test_sampled_layout_is_detected_without_baseline(self):
        """A sampled reconstruction is recognised from its rows: build() keeps the step target counts."""
        import dio_studio

        report, _ = dio_studio.build(rows_of(self.SAMPLED), "", "", ticks_per_second=TPS)
        self.assertEqual([s["counters"][INSTS] for s in report["steps"]], [{0: 700, 1: 4000}, {0: 900, 1: 5000}])
        self.assertEqual([s["insts"] for s in report["steps"]], [700, 900])
        self.assertEqual([s["gemmini_commands"] for s in report["steps"]], [24, 16])
        self.assertEqual(report["e2e"]["counters"][INSTS], {0: 1600, 1: 9000})
        self.assertEqual(report["steps"][0]["layers"][0]["unavailable"],
                         {INSTS: "sampled-step-only", NAMES["cmds"]: "sampled-step-only"})
        self.assertNoGaps(report)

    def test_step0_baseline_above_step0_count_is_unavailable(self):
        """A step0_baseline larger than step 0's own count gives no negative value but a reason."""
        report = rep(self.SAMPLED, step0_baseline={INSTS: {0: 701}})
        step = report["steps"][0]
        self.assertEqual(step["counters"][INSTS], {1: 4000})
        self.assertEqual(step["unavailable"], {INSTS: "step0-baseline-exceeds-step"})
        self.assertEqual(report["e2e"]["counters"][INSTS], {0: 1600, 1: 9000})

    def test_n_replayed_energy_before_step0(self):
        """(n) 35 pJ of replayed DRAM before step 0, its snapshot after the step-0 row."""
        report = rep(m(0, "roi_begin", dram=0), snap(10, insts=0), m(10, "step", 0, dram=35),
                     snap(20, insts=500), m(20, "step", 1, dram=50), snap(30, insts=900),
                     m(30, "roi_end", dram=60), step0_baseline={})
        self.assertEqual(dram(report["e2e"]), 60)
        self.assertEqual([dram(s) for s in report["steps"]], [15, 10])
        self.assertEqual([s["counters"][INSTS][0] for s in report["steps"]], [500, 400])

    def test_k_dump_increment_belongs_to_ending_step(self):
        """(k) Timed-to-timed dio_switch: marker 1000, closing snapshot after the dump 1015, baseline 0."""
        report = rep(m(0, "roi_begin", detailed=1, dram=500), m(0, "step", 0, 1, dram=500),
                     m(100, "step", 1, 1, dram=1000), ctl(100, "handoff", 1), ctl(100, "close_step", 100),
                     snap(100, 1, dram=1015), ctl(100, "epoch", 1), snap(100, 1, dram=0),
                     snap(110, 1, dram=5), ctl(110, "epoch_cpu", 1), snap(110, 1, dram=5),
                     m(200, "roi_end", detailed=1, dram=105))
        steps = [dram(s) for s in report["steps"]]
        self.assertEqual(steps, [515, 105])
        self.assertEqual(sum(steps), dram(report["e2e"]))

    def test_s_same_tick_markers_share_the_closing_value(self):
        """(s) Step 1 and its layer 0 at one tick; a closing increment of 7 via close_step or close_layer."""
        for kind in ("step", "layer"):
            with self.subTest(kind):
                report = rep(m(0, "roi_begin", dram=0), m(0, "step", 0, dram=0), m(0, "layer", 0, dram=0),
                             m(50, "layer", 1, dram=20), m(100, "step", 1, dram=30), m(100, "layer", 0, dram=30),
                             ctl(100, f"close_{kind}", 100), snap(100, dram=37),
                             m(150, "layer", 1, dram=40), m(200, "roi_end", dram=50))
                first, second = report["steps"]
                self.assertEqual((dram(first), dram(first["layers"][1])), (37, 17))
                self.assertEqual((dram(second), dram(second["layers"][0])), (13, 3))
                self.assertEqual(dram(report["e2e"]), 50)

    def test_r_exit_closing_snapshot_counts_late_instruction_once(self):
        """(r) dio_exit: in-event snapshot reads hart 1 insts 500, the runner's closing snapshot 501."""
        rows = merged(
            ([*m(0, "roi_begin", insts={1: 0}), *m(0, "step", 0, insts={1: 0}), *m(100, "step", 1, insts={1: 500}),
              *ctl(100, "close_step", 100), *snap(100, insts={1: 501})], 0, 100),
            ([*m(900, "step", 1, insts={1: 501}), *m(950, "roi_end", insts={1: 601})], 900, 950))
        report = dio_report.report(rows, TPS)
        self.assertEqual([s["counters"][INSTS][1] for s in report["steps"]], [501, 100])
        self.assertEqual(report["e2e"]["counters"][INSTS][1], 601)

    def test_q_close_row_crosses_other_hart_rows_and_moves_with_merge(self):
        """(q) Marker snapshot 2000, another hart's span_begin, close row, closing snapshot 2009."""
        tail = [*m(920, "step", 2, dram=2000), (920, 1, "span_begin", "op.y", 0), *ctl(920, "close_step", 920),
                *snap(920, dram=2009), (930, 1, "span_end", "op.y", 0), *m(940, "roi_end", dram=2100)]
        report = rep(m(900, "roi_begin", dram=0), m(900, "step", 1, dram=0), tail)
        self.assertEqual([dram(s) for s in report["steps"]], [2009, 91])
        rows = merged(([*m(100, "roi_begin", dram=0), *m(100, "step", 0, dram=0), *m(160, "step", 1, dram=1000)],
                       100, 160),
                      ([*m(900, "step", 1, dram=1000), *tail], 900, 940))
        self.assertEqual([r.value for r in rows if r.name == C + "close_step"], [180])
        self.assertEqual([(r.tick, r.hart, r.kind) for r in rows if r.kind != "counter"],
                         [(100, 0, "roi_begin"), (100, 0, "step"), (160, 0, "step"), (180, 0, "step"),
                          (180, 1, "span_begin"), (190, 1, "span_end"), (200, 0, "roi_end")])
        report = dio_report.report(rows, TPS)
        self.assertEqual([dram(s) for s in report["steps"]], [1000, 1009, 91])

    def test_p_exit_closing_row_after_activity_samples(self):
        """(p) Cut marker snapshot 2000, stopActivity() sample rows, then the appended closing row 2009."""
        def sample(end, duration, insts):
            return [(end, 0, "sample", "dio.sample.duration_ticks", duration),
                    (end, 2, "sample", "dio.sample.insts", insts), (end, 2, "sample", "dio.sample.active_ticks", 5)]

        rows = merged(
            ([*m(100, "roi_begin", dram=0), *m(100, "step", 0, dram=0), *m(160, "step", 1, dram=2000),
              *sample(160, 60, 13), *snap(160, dram=2009)], 100, 160),
            ([*sample(900, 30, 999), *m(900, "step", 1, dram=2009), *sample(940, 40, 17),
              *m(940, "roi_end", dram=2100)], 900, 940))
        self.assertEqual([(r.kind, r.name) for r in rows if r.tick == 160],
                         [("counter", DRAM), ("sample", "dio.sample.duration_ticks"), ("sample", "dio.sample.insts"),
                          ("sample", "dio.sample.active_ticks"), ("counter", DRAM), ("counter", dio_events.EPOCH),
                          ("step", "dio.step"), ("counter", DRAM)])
        report = dio_report.report(rows, TPS)
        self.assertEqual([dram(s) for s in report["steps"]], [2009, 91])
        self.assertEqual(dram(report["e2e"]), 2100)

    def test_o_seam_warmup_is_owned_by_no_window(self):
        """(o) Left shard ends at a dio_exit (2000, closing 2009); the right shard's warm-up adds 15."""
        left = [*m(100, "roi_begin", dram=0), *m(100, "step", 0, dram=0), *m(160, "step", 1, dram=2000),
                *ctl(160, "close_step", 160), *snap(160, dram=2009)]
        right = [*m(900, "step", 1, dram=1990), *ctl(900, "handoff", 1), *ctl(900, "close_step", 900),
                 *snap(900, dram=2005), *ctl(900, "epoch", 1), *snap(900, dram=0),
                 *snap(910, dram=3), *ctl(910, "epoch_cpu", 1), *snap(910, dram=3), *m(940, "roi_end", dram=50)]
        rows = merged((left, 100, 160), (right, 900, 940))
        old = [(100, "roi_begin"), (100, "step"), (160, "step"), (200, "roi_end")]
        self.assertEqual([(r.tick, r.kind) for r in rows if r.kind != "counter"], old)
        report = dio_report.report(rows, TPS)
        self.assertEqual([dram(s) for s in report["steps"]], [2009, 50])
        self.assertEqual(dram(report["e2e"]), 2059)
        self.assertNoGaps(report)

    def test_j_energy_before_step0_is_e2e_only(self):
        """(j) DRAM +35 between roi_begin and the step-0 marker."""
        report = rep(m(0, "roi_begin", dram=0), m(10, "step", 0, dram=35), m(100, "roi_end", dram=60))
        self.assertEqual(dram(report["e2e"]), 60)
        self.assertEqual(dram(report["steps"][0]), 25)

    @staticmethod
    def switch_at_step1(before):
        """A dio_switch at step 1 from a CPU of detail `before` to a timed one; the 100-tick drain adds 300
        MACs and 30 pJ."""
        return rep(m(0, "roi_begin", detailed=before, macs=0, dram=0), m(0, "step", 0, before, macs=0, dram=0),
                   m(100, "step", 1, before, macs=100, dram=10), ctl(100, "handoff", 1), ctl(100, "close_step", 100),
                   snap(100, before, macs=100, dram=10), ctl(100, "epoch", 1), snap(100, before, macs=0, dram=0),
                   snap(200, before, macs=300, dram=30), ctl(200, "epoch_cpu", 1), snap(200, 1, macs=300, dram=30),
                   m(300, "roi_end", detailed=1, macs=500, dram=50))

    def test_i2_drain_macs_follow_the_detail_of_the_old_cpu(self):
        """(i2) An atomic-side drain's 300 MACs are excluded; a timed-to-timed drain's are kept."""
        atomic, timed = self.switch_at_step1(0), self.switch_at_step1(1)
        self.assertEqual(atomic["steps"][1]["counters"][MACS][0], 200)
        self.assertEqual(timed["steps"][1]["counters"][MACS][0], 500)

    def test_i_atomic_to_detailed_switch_keeps_full_coverage(self):
        """(i) dio_switch from atomic to detailed: drain excluded, coverage 1, later detail counted."""
        step = self.switch_at_step1(0)["steps"][1]
        self.assertEqual(step["counter_coverage"], 1)
        self.assertEqual(dram(step), 20)
        self.assertEqual(step["dram_pj"], 20)
        self.assertNotIn("reasons", step)


if __name__ == "__main__":
    unittest.main()
