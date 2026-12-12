import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dio_events

HEADER = dio_events.HEADER


def load(*rows, header=HEADER):
    """Parse an event file made of the given tab-joined rows."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "e.tsv"
        path.write_text("\n".join([header, *rows]) + "\n")
        return dio_events.parse(path)


def rows_of(*specs):
    return load(*("\t".join(map(str, s)) for s in specs))


class ParseTest(unittest.TestCase):
    def test_example(self):
        rows = load("100\t0\tversion\tdio.version\t65536", "253\t1\tmetric\trmd.residual_nnz\t-17")
        self.assertEqual([(r.tick, r.hart, r.kind, r.name, r.value) for r in rows],
                         [(100, 0, "version", "dio.version", 65536), (253, 1, "metric", "rmd.residual_nnz", -17)])

    def test_errors(self):
        bad = {
            "5 fields": "1\t0\tmark\tx",
            "kind": "1\t0\tspan\tx\t0",
            "name upper": "1\t0\tmark\tX\t0",
            "name dot": "1\t0\tmark\ta..b\t0",
            "name long": "1\t0\tmark\t" + "a" * 64 + "\t0",
            "float": "1\t0\tmark\tx\t1.5",
            "negative non-metric": "1\t0\tmark\tx\t-1",
            "tick sign": "+1\t0\tmark\tx\t0",
            "tick range": f"{1 << 64}\t0\tmark\tx\t0",
            "hart range": f"1\t{1 << 32}\tmark\tx\t0",
            "state name": "1\t0\tstate\tdio.state.wait\t0",
            "state payload": "1\t0\tstate\tdio.state.run\t1",
            "blank": "",
        }
        for why, row in bad.items():
            with self.subTest(why), self.assertRaises(dio_events.FormatError):
                load(row)

    def test_header_and_order(self):
        with self.assertRaises(dio_events.FormatError):
            load("1\t0\tmark\tx\t0", header="tick\thart\tkind\tname")
        with self.assertRaises(dio_events.FormatError):
            load("5\t0\tmark\tx\t0", "4\t0\tmark\tx\t0")
        self.assertEqual(len(load("5\t0\tmark\tx\t0", "5\t1\tmark\tx\t0")), 2)

    def test_name_limit(self):
        self.assertEqual(len(load("1\t0\tmark\t" + "a" * 63 + "\t0")), 1)


class ValidateTest(unittest.TestCase):
    def test_clean(self):
        rows = rows_of((1, 0, "version", "dio.version", 65536), (2, 0, "roi_begin", "dio.roi", 0),
                       (3, 0, "step", "dio.step", 0), (4, 0, "layer", "dio.layer", 0),
                       (5, 0, "span_begin", "a", 0), (6, 0, "span_begin", "b", 0), (7, 0, "span_end", "b", 0),
                       (8, 0, "span_end", "a", 0), (9, 0, "roi_end", "dio.roi", 0))
        self.assertEqual(dio_events.validate(rows), [])

    def test_span_mismatch_and_unclosed(self):
        rows = rows_of((1, 0, "roi_begin", "dio.roi", 0), (2, 0, "span_begin", "a", 0), (3, 1, "span_end", "a", 0),
                       (4, 0, "span_begin", "b", 0), (5, 0, "span_end", "a", 0), (6, 0, "roi_end", "dio.roi", 0))
        found = dio_events.validate(rows)
        self.assertEqual(len(found), 4, found)
        self.assertIn("no open span", found[0])
        self.assertIn("does not match", found[1])
        self.assertTrue(all("unclosed" in f for f in found[2:]))

    def test_step_layer_order(self):
        rows = rows_of((1, 0, "roi_begin", "dio.roi", 0), (2, 0, "layer", "dio.layer", 0),
                       (3, 0, "step", "dio.step", 1), (4, 0, "step", "dio.step", 1),
                       (5, 0, "layer", "dio.layer", 2), (6, 0, "layer", "dio.layer", 2))
        found = dio_events.validate(rows)
        self.assertEqual([f.split(":")[0] for f in found], ["line 3", "line 5"])
        self.assertEqual([(w.layer, w.begin, w.end) for w in dio_events.intervals(rows)[2]][-2:],
                         [(2, 5, 6), (2, 6, 6)])

    def test_outside_roi(self):
        rows = rows_of((1, 0, "version", "dio.version", 1), (2, 0, "mark", "early", 0),
                       (3, 0, "roi_begin", "dio.roi", 0), (4, 0, "roi_end", "dio.roi", 0),
                       (5, 0, "mark", "late", 0))
        found = dio_events.validate(rows)
        self.assertEqual(len(found), 2)
        self.assertIn("early", found[0])
        self.assertIn("late", found[1])


class CounterNameTest(unittest.TestCase):
    def test_independent_index_detects_loss_of_empty_final_or_only_manifest(self):
        index = "20\t0\tcounter\tdio.counter.group_index\t0\trecorder\texit"
        manifest = "20\t0\tcounter\tdio.counter.group\t0\trecorder\texit\t"
        self.assertEqual(dio_events.snapshot_damage(load(index, manifest)), ("verified", []))
        for survivor in (index, manifest):
            with self.subTest(survivor=survivor):
                self.assertEqual(dio_events.snapshot_damage(load(survivor)),
                                 ("incomplete", [dio_events.SnapshotDamage((20, 0), (20, 0), "recorder", "exit")]))

    def test_membership_counts_same_tick_rows_per_scope_and_preserves_zero(self):
        rows = load("10\t0\tcounter\tdio.counter.detailed\t0\tshard0/recorder",
                    "10\t0\tcounter\tdio.counter.detailed\t1\tshard0/recorder",
                    "10\t0\tcounter\tdio.counter.group_index\t0\tshard0/recorder\thandoff",
                    "10\t0\tcounter\tdio.counter.group\t0\tshard0/recorder\thandoff\tdetailed@0,detailed@0",
                    "10\t0\tcounter\tdio.counter.detailed\t1\tshard1/recorder",
                    "10\t0\tcounter\tdio.counter.group_index\t0\tshard1/recorder\tlayer_begin",
                    "10\t0\tcounter\tdio.counter.group\t0\tshard1/recorder\tlayer_begin\tdetailed@0")
        self.assertEqual(dio_events.snapshot_damage(rows), ("verified", []))
        damage = dio_events.SnapshotDamage((10, 0), (10, 0), "shard0/recorder", "handoff")
        self.assertEqual(dio_events.snapshot_damage(rows[1:]), ("incomplete", [damage]))
        extra_hart = rows[2:3] + [rows[1]._replace(hart=1)] + rows[3:]
        self.assertEqual(dio_events.snapshot_damage(rows[:2] + extra_hart),
                         ("incomplete", [damage._replace(end=(10, 3))]))

    def test_a_sequence_gap_covers_the_interval_between_neighboring_groups(self):
        rows = load("10\t0\tcounter\tdio.counter.group_index\t0\ta\tpart_begin",
                    "10\t0\tcounter\tdio.counter.group\t0\ta\tpart_begin\t",
                    "20\t0\tcounter\tdio.counter.group_index\t0\tb\tpart_begin",
                    "20\t0\tcounter\tdio.counter.group\t0\tb\tpart_begin\t",
                    "30\t0\tcounter\tdio.counter.group_index\t2\ta\tpart_close",
                    "30\t0\tcounter\tdio.counter.group\t2\ta\tpart_close\t")
        self.assertEqual(dio_events.snapshot_damage(rows),
                         ("incomplete", [dio_events.SnapshotDamage((10, 0), (30, 5), "a", "")]))

    def test_e_counter_protocol_names(self):
        """(e) Every counter protocol row name parses; a camel-case DRAM name is rejected."""
        names = ["cycles", "insts", "gemmini_commands", "gemmini_macs", "gemmini_spad_read_rows",
                 "gemmini_spad_write_rows", "gemmini_acc_read_rows", "gemmini_acc_write_rows",
                 "dram_rank0_energy_pj", "dram_rank15_energy_pj", "detailed", "handoff", "epoch", "epoch_cpu",
                 "close_step", "close_layer", "rebase_gemmini_spad_write_rows", "rebase_dram_rank0_energy_pj",
                 "epoch_replay", "handoff_replay", "close_step_replay", "close_layer_replay", "detailed_replay"]
        rows = load(*(f"1\t0\tcounter\tdio.counter.{name}\t0" for name in names))
        self.assertEqual([r.name for r in rows], [f"dio.counter.{name}" for name in names])
        with self.assertRaisesRegex(dio_events.FormatError, "bad name"):
            load("1\t0\tcounter\tdio.counter.dramRank0\t0")


class IntervalsTest(unittest.TestCase):
    def test_two_harts_nested(self):
        rows = rows_of((1, 0, "roi_begin", "dio.roi", 0), (2, 0, "step", "dio.step", 0),
                       (3, 0, "layer", "dio.layer", 0), (4, 0, "span_begin", "outer", 0),
                       (5, 1, "span_begin", "outer", 0), (6, 0, "span_begin", "inner", 0),
                       (7, 1, "metric", "m", -3), (8, 0, "span_end", "inner", 0),
                       (9, 0, "layer", "dio.layer", 1), (10, 1, "span_end", "outer", 0),
                       (11, 0, "span_end", "outer", 0), (12, 0, "step", "dio.step", 1),
                       (13, 0, "roi_end", "dio.roi", 0))
        spans, steps, layers = dio_events.intervals(rows)
        self.assertEqual(sorted(spans), sorted([
            dio_events.Span("inner", 0, 6, 8, 0, 0),
            dio_events.Span("outer", 1, 5, 10, 0, 0),
            dio_events.Span("outer", 0, 4, 11, 0, 0),
        ]))
        self.assertEqual([(w.step, w.begin, w.end) for w in steps], [(0, 2, 12), (1, 12, 13)])
        self.assertEqual([(w.step, w.layer, w.begin, w.end) for w in layers],
                         [(0, 0, 3, 9), (0, 1, 9, 12)])

    def test_metric_negative(self):
        (row,) = rows_of((1, 0, "metric", "m", -9223372036854775808))
        self.assertEqual(row.value, -(1 << 63))


class MergeTest(unittest.TestCase):
    def shards(self, d, left, right, a1=100, b1=160, a2=900, b2=940):
        paths = []
        for i, rows in enumerate((left, right)):
            path = Path(d) / f"s{i}.tsv"
            path.write_text("\n".join([HEADER, *("\t".join(map(str, r)) for r in rows)]) + "\n")
            paths.append(path)
        return [(paths[0], a1, b1), (paths[1], a2, b2)]

    def test_spec_example(self):
        with tempfile.TemporaryDirectory() as d:
            shards = self.shards(
                d,
                [(50, 0, "mark", "warm", 0), (100, 0, "roi_begin", "dio.roi", 0), (130, 0, "mark", "l", 0),
                 (160, 0, "step", "dio.step", 1), (170, 0, "mark", "after", 0)],
                [(10, 0, "mark", "warm", 0), (900, 0, "step", "dio.step", 1), (905, 0, "mark", "r", 0),
                 (940, 0, "roi_end", "dio.roi", 0), (941, 0, "mark", "late", 0)])
            rows = dio_events.merge(shards)
            self.assertEqual([(r.tick, r.name) for r in rows if r.kind != "counter"],
                             [(100, "dio.roi"), (130, "l"), (160, "dio.step"), (165, "r"), (200, "dio.roi")])
            self.assertEqual((rows[2].tick, rows[2].kind, rows[2].name), (160, "counter", dio_events.EPOCH))

    def test_boundary_marker_stays_when_different(self):
        with tempfile.TemporaryDirectory() as d:
            shards = self.shards(d, [(160, 0, "mark", "x", 0)], [(900, 0, "mark", "y", 0)])
            rows = dio_events.merge(shards)
            self.assertEqual([(r.tick, r.name) for r in rows if r.kind != "counter"], [(100 + 60, "x"), (160, "y")])
            self.assertEqual((rows[1].tick, rows[1].name), (160, dio_events.EPOCH))

    def test_simultaneous_rows_split_at_cut(self):
        with tempfile.TemporaryDirectory() as d:
            shards = self.shards(
                d, [(160, 1, "mark", "other", 0), (160, 0, "step", "dio.step", 2)],
                [(900, 0, "step", "dio.step", 2), (901, 0, "mark", "z", 0)])
            rows = dio_events.merge(shards)
            self.assertEqual([(r.tick, r.hart, r.name) for r in rows if r.kind != "counter"],
                             [(160, 1, "other"), (160, 0, "dio.step"), (161, 0, "z")])
            self.assertEqual((rows[1].tick, rows[1].name), (160, dio_events.EPOCH))

    def test_merge_keeps_cut_sample_and_drops_warmup_deltas(self) -> None:
        def sample(end: int, duration: int, insts: int) -> list[tuple[int, int, str, str, int]]:
            return [(end, 0, "sample", "dio.sample.duration_ticks", duration),
                    (end, 2, "sample", "dio.sample.insts", insts),
                    (end, 2, "sample", "dio.sample.active_ticks", 5)]

        with tempfile.TemporaryDirectory() as d:
            shards = self.shards(
                d,
                [(100, 0, "roi_begin", "dio.roi", 0), (160, 0, "step", "dio.step", 1), *sample(160, 60, 13)],
                [*sample(900, 30, 999), (900, 0, "step", "dio.step", 1), *sample(910, 20, 777),
                 *sample(940, 40, 17), (940, 0, "roi_end", "dio.roi", 0)],
            )
            rows = dio_events.merge(shards)
        self.assertEqual(dio_events.validate(rows), [])
        self.assertEqual([r.tick for r in rows if r.kind == "step"], [160])
        self.assertEqual(list(dio_events.activity(rows)), [(2, 100, 160, 13, 5), (2, 160, 200, 17, 5)])

    def test_exit_before_entry(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(dio_events.FormatError):
            dio_events.merge(self.shards(d, [], [], b1=99))

    def test_state_at_measured_start_wins_at_segment_seam(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            shards = self.shards(
                d,
                [(100, 0, "roi_begin", "dio.roi", 0), (100, 1, "state", "dio.state.run", 0),
                 (160, 0, "step", "dio.step", 1), (160, 1, "state", "dio.state.run", 0)],
                [(899, 1, "state", "dio.state.run", 0), (900, 1, "state", "dio.state.idle", 0),
                 (900, 0, "step", "dio.step", 1), (910, 1, "state", "dio.state.run", 0),
                 (940, 0, "roi_end", "dio.roi", 0)],
            )
            rows = dio_events.merge(shards)
        self.assertEqual(dio_events.validate(rows), [])
        self.assertEqual(dio_events.core_intervals(rows, (100, 200), {}),
                         {"1": [(100, 160, "run"), (160, 170, "idle"), (170, 200, "run")]})

    def test_write_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            shards = self.shards(d, [(100, 0, "metric", "m", -1)], [(900, 0, "mark", "x", 0)])
            out = Path(d) / "out.tsv"
            dio_events.write(out, dio_events.merge(shards))
            rows = dio_events.parse(out)
            self.assertEqual([(r.tick, r.value) for r in rows if r.kind != "counter"], [(100, -1), (160, 0)])
            self.assertEqual([(r.tick, r.kind, r.name) for r in rows],
                             [(100, "metric", "m"), (160, "counter", dio_events.EPOCH), (160, "mark", "x")])


if __name__ == "__main__":
    unittest.main()
