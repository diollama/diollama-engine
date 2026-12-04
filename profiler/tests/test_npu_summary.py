"""Windowed NPU projection and seam stitching."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llama_breakdown import hardware_lanes, npu_in, npu_view
from npu_summary import FILENAME, merge_summaries, reduce_trace, trace_input

LOAD = {"ph": "M", "name": "thread_name", "tid": 2, "args": {"name": "LOAD"}}
CONFIG = {"ph": "M", "name": "thread_name", "tid": 1, "args": {"name": "CONFIG"}}
STORE = {"ph": "M", "name": "thread_name", "tid": 4, "args": {"name": "STORE"}}


def box(ts, dur, tid=2, name="MVIN"):
    return {"ph": "X", "tid": tid, "name": name, "ts": ts, "dur": dur}


def dma(ts, phase, ident=1, name="DMA_READ"):
    return {"ph": phase, "ts": ts, "name": name, "id": ident, "args": {"bytes": 64, "requests": 2}}


class NpuSummaryTest(unittest.TestCase):
    maxDiff = None

    def test_touching_intervals_are_unioned_only_after_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            raw = run / "trace.json"
            raw.write_text(json.dumps([LOAD, box(10.1, 0.3), box(10.4, 0.1)]))
            reduce_trace(raw, (10_000_000, 11_000_000))
            shard = run / FILENAME
            merge_summaries(shard, [(shard, -8_000_000)])
            raw.write_text(json.dumps([LOAD, box(10.1 - 8, 0.3), box(10.4 - 8, 0.1)]))
            self.assertEqual(npu_view(shard), npu_view(raw))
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
            self.assertEqual(compact, legacy)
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
