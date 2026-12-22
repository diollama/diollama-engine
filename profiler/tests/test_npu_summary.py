"""Windowed NPU projection and seam stitching."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llama_breakdown import hardware_lanes, npu_in, npu_view
from npu_summary import FILENAME, load_view, merge_summaries, reduce_trace, trace_input

LOAD = {"ph": "M", "name": "thread_name", "tid": 2, "args": {"name": "LOAD"}}
CONFIG = {"ph": "M", "name": "thread_name", "tid": 1, "args": {"name": "CONFIG"}}
STORE = {"ph": "M", "name": "thread_name", "tid": 4, "args": {"name": "STORE"}}


EXECUTE = {"ph": "M", "name": "thread_name", "tid": 3, "args": {"name": "EXECUTE"}}
COUNTS = {"ph": "M", "name": "diollama_counts", "args": {"version": 1}}


def core(view):
    """A raw trace has no window, so the ranges where counts are unknown are only comparable between reduced views."""
    return {k: v for k, v in view.items() if k != "counts_missing"}


def command(ts, dur, cid, name, tid=3, parent=0, hart=0, **args):
    return {"ph": "X", "tid": tid, "name": name, "ts": ts, "dur": dur,
            "args": {"command_id": cid, "parent_id": parent, "hart": hart, **args}}


def loop(ts, dur, cid, hart=0, posted=None, **args):
    geometry = dict(i=3, j=2, k=4, pad_i=0, pad_j=1, pad_k=2, c=1, c_stride=64, full_c=0, resadd=0, df="ws",
                    macs=1000, spad_reads=10, spad_writes=20, acc_reads=30, acc_writes=40)
    if posted is not None:
        geometry["posted"] = posted
    return command(ts, dur, cid, "LOOP_WS", tid=1, hart=hart, **{**geometry, **args})


def unfinished(ts, cid, name, parent=0, hart=1, posted=None, **args):
    return {"ph": "i", "name": "diollama_unfinished", "ts": ts,
            "args": {"command_id": cid, "parent_id": parent, "name": name, "hart": hart, "posted": posted, **args}}


def reduced(run, name, events, window):
    shard = run / name
    shard.mkdir()
    raw = shard / "trace.json"
    raw.write_text("[\n" + ",\n".join(map(json.dumps, events)) + "\n]\n")
    reduce_trace(raw, window)
    return shard / FILENAME


def merged(run, events, window, name="s0"):
    """The view a report reads: one shard reduced, then merged."""
    summary = reduced(run, name, events, window)
    merge_summaries(run / FILENAME, [(summary, 0)])
    return load_view(run / FILENAME)


def box(ts, dur, tid=2, name="MVIN"):
    return {"ph": "X", "tid": tid, "name": name, "ts": ts, "dur": dur}


def dma(ts, phase, ident=1, name="DMA_READ"):
    return {"ph": phase, "ts": ts, "name": name, "id": ident, "args": {"bytes": 64, "requests": 2}}


class NpuSummaryTest(unittest.TestCase):
    maxDiff = None

    def test_stage_overlaps_parent_and_unused_unit_survives_merge(self):
        tracks = [{"ph": "M", "name": "thread_name", "tid": tid,
                   "args": {"name": name, "unit_id": tid, "kind": kind}}
                  for tid, name, kind in [(6, "shift", "stage"), (7, "requant", "command")]]
        events = [CONFIG, EXECUTE, COUNTS, *tracks, loop(10, 8, 1),
                  command(10, 4, 2, "COMPUTE", parent=1),
                  command(12, 3, 2, "shift", tid=6, parent=1),
                  command(13, 3, 2, "shift", tid=6, parent=1)]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            raw = run / "trace.json"
            raw.write_text(json.dumps(events))
            view = merged(run, events, (0, 20e6))
            self.assertEqual(view, npu_view(raw))
            self.assertEqual(view["kernels"][0][8], [[10, 16]])
            totals = npu_in(view, 0, 20)
            self.assertEqual((totals["npu_busy_us"], totals["gemmini_commands"], totals["macs"]), (6, 1, 1000))
            self.assertEqual(totals["npu_tracks"]["shift"], {
                "tid": 6, "unit_id": 6, "kind": "stage", "count": 2, "busy_us": 4})
            self.assertEqual(totals["npu_tracks"]["requant"]["count"], 0)
            self.assertEqual(hardware_lanes(view, 0, [])["lane_commands"]["shift"], [2])
            bad = reduced(run, "bad", [{**tracks[0], "tid": 8}], (0, 20e6))
            with self.assertRaisesRegex(ValueError, "duplicate.*shift"):
                merge_summaries(run / FILENAME, [(run / "s0" / FILENAME, 0), (bad, 20_000_000)])

    def test_dma_track_cannot_be_reassigned(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "tid 5 reserved for DMA"):
            reduced(Path(tmp), "bad", [{"ph": "M", "name": "thread_name", "tid": 5,
                                         "args": {"name": "shift", "unit_id": 1, "kind": "stage"}}], (0, 10))

    def test_touching_intervals_are_unioned_only_after_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            raw = run / "trace.json"
            raw.write_text(json.dumps([LOAD, box(10.1, 0.3), box(10.4, 0.1)]))
            reduce_trace(raw, (10_000_000, 11_000_000))
            shard = run / FILENAME
            merge_summaries(shard, [(shard, -8_000_000)])
            raw.write_text(json.dumps([LOAD, box(10.1 - 8, 0.3), box(10.4 - 8, 0.1)]))
            self.assertEqual(core(npu_view(shard)), core(npu_view(raw)))
            self.assertEqual(len(npu_view(shard)["LOAD"]["busy"]), 2)

    def test_window_and_merge_match_an_equivalent_raw_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            paths = []
            for k, (lo, hi, events) in enumerate([
                (10, 14, [box(9, 1), box(11, 3), box(13, 1, 1), box(12, 2, 16, "FENCE_WAIT"),
                          dma(8, "b", 2), dma(11, "e", 2), dma(13, "b"), dma(16, "e")]),
                (30, 34, [box(30, 2), box(31, 2, 17, "FENCE_WAIT"), dma(31, "b"), dma(33, "e"), box(35, 1)]),
            ]):
                shard = run / f"s{k}"
                shard.mkdir()
                raw = shard / "trace.json"
                raw.write_text("[\n" + ",\n".join(map(json.dumps, [LOAD, CONFIG, *events])) + "\n]\n")
                reduce_trace(raw, (lo * 1e6, hi * 1e6))
                self.assertFalse(raw.exists())
                paths.append(shard / FILENAME)

            summary = run / FILENAME
            raw = run / "trace.json"
            raw.write_text(json.dumps([LOAD, CONFIG, box(11, 3), box(13, 1, 1), box(12, 2, 16, "FENCE_WAIT"),
                                       box(14, 2), box(15, 2, 17, "FENCE_WAIT"),
                                       dma(13, "b"), dma(14, "e"), dma(15, "b", 2), dma(17, "e", 2)]))
            self.assertEqual(trace_input(run), raw)
            merge_summaries(summary, [(paths[0], 0), (paths[1], -16_000_000)])
            self.assertEqual(trace_input(run), summary)
            compact, legacy = npu_view(summary), npu_view(raw)
            self.assertEqual(core(compact), core(legacy))
            self.assertEqual(compact["waits_by_hart"], {"0": [[12, 14]], "1": [[15, 17]]})
            self.assertEqual(hardware_lanes(compact, 10, []), hardware_lanes(legacy, 10, []))
            self.assertEqual(npu_in(compact, 13, 14)["gemmini_commands"], 1)  # CONFIG only
            self.assertEqual(npu_in(compact, 13, 14)["DMA_READ"], {"us": 1, "bytes": 64, "requests": 2})
            self.assertEqual(npu_in(compact, 14, 17)["LOAD"], {"us": 2, "commands": 1})

    def test_lanes_say_how_many_commands_each_interval_joins_and_the_bytes_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "trace.json"
            # Three mvin commands make two intervals: the second starts while the first runs. The read and
            # the write share bin 2.
            raw.write_text(json.dumps([LOAD, STORE, box(11, 3), box(12, 2), box(16, 1), box(13.5, 1, 4, "MVOUT"),
                                       dma(11, "b"), dma(13, "e"),
                                       dma(12.5, "b", 2, "DMA_WRITE"), dma(14.5, "e", 2, "DMA_WRITE")]))
            view = npu_view(raw)
        projected = hardware_lanes(view, 10, [])
        self.assertEqual(projected["lanes"]["LOAD"], [[1, 4], [6, 7]])
        self.assertEqual(projected["lane_commands"], {"LOAD": [2, 1], "EXECUTE": [], "STORE": [1]})
        self.assertEqual(projected["dma"], [[1, 32], [2, 48], [3, 32], [4, 16]])
        self.assertEqual(projected["dma_write"], [[2, 16], [3, 32], [4, 16]])
        # An interval's commands are those the report counts over it.
        self.assertEqual(npu_in(view, 11, 14)["LOAD"]["commands"], 2)


LOOP_EVENTS = [LOAD, CONFIG, EXECUTE, COUNTS,
               loop(11, 4, 7, posted=10.5, macs=1000),
               command(11, 2, 8, "COMPUTE", parent=7), command(12, 1, 9, "MVIN", tid=2, parent=7),
               command(10, 0.5, 20, "MVIN", tid=2, posted=10.2, spad_writes=4),
               command(10.6, 0.1, 21, "FLUSH", tid=1, posted=10.6),
               command(15.5, 1, 22, "LOOP_CONV_WS", tid=1, posted=15.4, conv=1, macs=50, spad_reads=5),
               dma(11.5, "b", 1), dma(12.5, "e", 1)]
LOOP_EVENTS[-2]["args"].update(command_id=9)
LOOP_EVENTS += [{**dma(13.5, "b", 2, "DMA_WRITE"), "args": {"bytes": 32, "requests": 1, "command_id": 8}},
                dma(14.5, "e", 2, "DMA_WRITE")]
KERNEL = [11, 15, 0, 10.5, "ws", 0, 64, 32, [[11, 13], [13.5, 14.5]], 3, 2, 4, 0, 1, 2, 1, 64, 0,
          1000, 10, 20, 30, 40, 0]


class CommandRecordsTest(unittest.TestCase):
    maxDiff = None

    def test_kernel_conv_work_and_posts_are_reduced_and_loops_stay_out_of_unit_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            view = merged(run, LOOP_EVENTS, (10e6, 20e6))
            raw = run / "trace.json"
            raw.write_text(json.dumps(LOOP_EVENTS))
            legacy = npu_view(raw)
        self.assertEqual(view["kernels"], [KERNEL])
        self.assertEqual(view["conv"], [[15.5, 16.5, 0, 15.4, 50, 5, 0, 0, 0]])
        self.assertEqual(view["work"], [[10, 10.5, 0, 10.2, 0, 0, 4, 0, 0]])
        self.assertEqual(view["posts"], [[10.6, 0]])
        self.assertTrue(view["counts_recorded"])
        self.assertEqual(view["EXECUTE"]["busy"], [[11, 13]])
        for key in ("kernels", "conv", "work", "posts", "counts_recorded"):
            self.assertEqual(view[key], legacy[key], key)

    def test_npu_in_sums_counts_by_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            view = merged(Path(tmp), LOOP_EVENTS, (10e6, 20e6))
        self.assertEqual(npu_in(view, 11, 15)["macs"], 1000)
        self.assertEqual(npu_in(view, 11, 15)["SPAD_WRITE_rows"], 20)
        self.assertEqual(npu_in(view, 10, 11)["SPAD_WRITE_rows"], 4)
        self.assertEqual(npu_in(view, 15, 20)["SPAD_READ_rows"], 5)
        self.assertEqual(npu_in(view, 12, 15)["macs"], 0)  # the loop started at 11, outside [12, 15)

    def test_merge_shifts_and_scales_times_but_never_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            events = [*LOOP_EVENTS, unfinished(12, 30, "LOOP_WS", posted=11.9)]
            summary = reduced(run, "s0", events, (10e6, 20e6))
            merge_summaries(run / FILENAME, [(summary, 2_000_000, 10_000_000, 2)])
            view = load_view(run / FILENAME)
        at = lambda t: 10 + (t - 10) * 2 + 2
        [kernel] = view["kernels"]
        self.assertEqual(kernel[:4], [at(11), at(15), 0, at(10.5)])
        self.assertEqual(kernel[8], [[at(11), at(13)], [at(13.5), at(14.5)]])
        self.assertEqual(kernel[8][0][1] - kernel[8][0][0], 4)  # 2 us of busy time became 4
        self.assertEqual(kernel[18:23], [1000, 10, 20, 30, 40])
        self.assertEqual(view["work"][0][:4], [at(10), at(10.5), 0, at(10.2)])
        self.assertEqual(view["conv"][0][:4], [at(15.5), at(16.5), 0, at(15.4)])
        self.assertEqual(view["posts"], [[at(10.6), 0]])
        self.assertEqual(view["placeholders"][0]["ts"], at(12))
        self.assertEqual(view["placeholders"][0]["posted"], at(11.9))
        self.assertEqual(view["counts_missing"], [[at(12), at(20), "unfinished:30"]])

    def test_unfinished_commands_keep_identity_and_hide_counts_and_busy_after_acceptance(self):
        events = [LOAD, EXECUTE, COUNTS, box(12, 1),
                  unfinished(40, 5, "LOOP_WS", posted=39),
                  unfinished(41, 6, "COMPUTE", parent=5, hart=1),
                  unfinished(45, 7, "MVOUT", posted=44.5, reason="dma_outstanding")]
        with tempfile.TemporaryDirectory() as tmp:
            view = merged(Path(tmp), events, (10e6, 90e6))
        self.assertEqual([(p["kind"], p["command_id"], p["ts"], p["hart"], p["posted"]) for p in view["placeholders"]],
                         [("kernel", 5, 40, 1, 39), ("work", 7, 45, 1, 44.5)])
        self.assertEqual([r[:2] for r in view["counts_missing"]], [[40, 90], [41, 90], [45, 90]])
        self.assertEqual({r[2] for r in view["trace_missing"]}, {"unfinished:5", "unfinished:6", "unfinished:7"})
        self.assertFalse(view["counts_recorded"])
        self.assertEqual(npu_in(view, 50, 80).keys(), set())
        self.assertEqual(npu_in(view, 10, 30)["macs"], 0)
        self.assertEqual(npu_in(view, 10, 30)["LOAD"]["commands"], 1)

    def test_a_loop_with_a_slice_stays_a_kernel_and_is_flagged_unfinished(self):
        events = [LOAD, CONFIG, EXECUTE, COUNTS, loop(11, 4, 7), unfinished(11, 7, "LOOP_WS", at="roi_end")]
        with tempfile.TemporaryDirectory() as tmp:
            view = merged(Path(tmp), events, (10e6, 20e6))
        self.assertEqual(view["placeholders"], [])
        self.assertEqual(view["kernels"][0][-1], 1)
        self.assertEqual(view["kernels"][0][18], 1000)

    def test_a_faulted_loop_keeps_its_flag_through_merge_and_a_clean_row_has_none(self):
        events = [LOAD, CONFIG, EXECUTE, COUNTS, loop(11, 4, 7, faulted=True), loop(16, 2, 8, faulted=False),
                  loop(19, 1, 9)]
        with tempfile.TemporaryDirectory() as tmp:
            view = merged(Path(tmp), events, (10e6, 20e6))
        self.assertEqual([row[-1] for row in view["kernels"]], [2, 0, 0])
        self.assertEqual({len(row) for row in view["kernels"]}, {24})
        with tempfile.TemporaryDirectory() as tmp:
            alone = merged(Path(tmp), [LOAD, CONFIG, EXECUTE, COUNTS, loop(11, 4, 7, faulted=True)], (10e6, 20e6))
        counts = npu_in(alone, 0, 1e12)
        self.assertEqual([counts[k] for k in ("macs", "SPAD_READ_rows", "SPAD_WRITE_rows", "ACC_READ_rows", "ACC_WRITE_rows")],
                         [1000, 10, 20, 30, 40])

    def test_missing_and_uncounted_shards_hide_only_their_own_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            counted = reduced(run, "s0", [LOAD, EXECUTE, COUNTS, loop(11, 2, 7, df="ws")], (10e6, 14e6))
            plain = reduced(run, "s1", [LOAD, EXECUTE, box(31, 1)], (30e6, 34e6))
            merge_summaries(run / FILENAME, [(counted, 0), (plain, -6_000_000)], missing=[(40, 44)])
            view = load_view(run / FILENAME)
        self.assertFalse(view["counts_recorded"])
        self.assertEqual(view["counts_missing"], [[24, 28, "no-counts-metadata"], [40, 44, "shard-missing"]])
        self.assertEqual(view["trace_missing"], [[40, 44, "shard-missing"]])
        self.assertEqual(npu_in(view, 11, 13)["macs"], 1000)
        self.assertNotIn("macs", npu_in(view, 25, 27))
        self.assertIn("LOAD", npu_in(view, 25, 27))
        self.assertNotIn("macs", npu_in(view, 41, 43))
        self.assertNotIn("LOAD", npu_in(view, 41, 43))
        self.assertNotIn("npu_busy_us", npu_in(view, 41, 43))

    def test_counts_metadata_without_count_args_means_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            view = merged(Path(tmp), [LOAD, COUNTS, box(11, 1)], (10e6, 14e6))
        self.assertTrue(view["counts_recorded"])
        self.assertEqual(npu_in(view, 10, 14)["macs"], 0)
        self.assertEqual(view["work"], [])

    def test_a_view_file_from_before_counts_loads_without_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            merged(run, [LOAD, box(11, 1)], (10e6, 14e6))
            old = run / FILENAME
            data = json.loads(old.read_text())
            for key in ("kernels", "conv", "work", "posts", "placeholders", "counts_recorded", "counts_missing",
                        "trace_missing"):
                del data[key]
            old.write_text(json.dumps(data))
            view = load_view(old)
        self.assertFalse(view["counts_recorded"])
        self.assertEqual((view["kernels"], view["work"], view["counts_missing"]), ([], [], []))
        out = npu_in(view, 10, 14)
        self.assertEqual(out["LOAD"]["commands"], 1)
        self.assertNotIn("macs", out)


    def test_raw_trace_unfinished_range_runs_to_the_end_and_hides_what_follows(self):
        events = [LOAD, EXECUTE, COUNTS, box(12, 1), unfinished(40, 5, "LOOP_WS", posted=39)]
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "trace.json"
            raw.write_text(json.dumps(events))
            view = npu_view(raw)
        self.assertEqual(view["counts_missing"], [[40, float("inf"), "unfinished:5"]])
        self.assertEqual(view["trace_missing"], view["counts_missing"])
        self.assertEqual(npu_in(view, 50, 80).keys(), set())
        self.assertIn("macs", npu_in(view, 10, 30))

    def test_an_unfinished_conv_loop_and_its_child_make_one_work_placeholder_and_no_kernel(self):
        events = [LOAD, EXECUTE, COUNTS,
                  unfinished(40, 5, "LOOP_CONV_WS", posted=39),
                  unfinished(41, 6, "COMPUTE", parent=5)]
        with tempfile.TemporaryDirectory() as tmp:
            view = merged(Path(tmp), events, (10e6, 90e6))
        self.assertEqual([(p["kind"], p["command_id"], p["ts"]) for p in view["placeholders"]], [("work", 5, 40)])

    def test_malformed_loop_and_unfinished_records_are_skipped_not_fatal(self):
        partial = loop(11, 4, 7)
        del partial["args"]["full_c"]
        events = [LOAD, CONFIG, EXECUTE, COUNTS, partial,
                  {"ph": "i", "name": "diollama_unfinished", "ts": 40}]
        with tempfile.TemporaryDirectory() as tmp:
            view = merged(Path(tmp), events, (10e6, 90e6))
        self.assertEqual((view["kernels"], view["placeholders"]), ([], []))
        self.assertEqual(view["counts_missing"], [[40, 90, "unfinished:unknown"]])
        self.assertEqual(view["trace_missing"], view["counts_missing"])
