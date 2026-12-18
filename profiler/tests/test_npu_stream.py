"""Byte ordering and bounded workspace for sampled windows."""

import json
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from npu_summary import FILENAME, merge_summaries


def test_reused_window_order_and_touching_seams(tmp_path: Path) -> None:
    shard = tmp_path / "shard.json"
    shard.write_text(json.dumps({
        "busy": {"LOAD": [[1, 1, 1], [3, 3, 1]]}, "starts": {"LOAD": [1, 3]},
        "dma": {"DMA_READ": [[1, 3, 16, 1], [2, 4, 32, 2]]},
        "posts": [[2, 5], [1, 3]], "counts": True,
    }))
    out = tmp_path / FILENAME
    merge_summaries(out, [(shard, 1_000_000), (shard, 0)])
    assert out.read_bytes() == (
        b'{"busy":{"LOAD":[[1.0,5.0]]},"waits":{},"waits_by_hart":{},'
        b'"starts":{"LOAD":[1.0,2.0,3.0,4.0]},"dma":{"DMA_READ":'
        b'[[1.0,3.0,16,1],[2.0,4.0,16,1],[2.0,4.0,32,2],[3.0,5.0,32,2]]},'
        b'"counts_recorded":true,"counts_missing":[],"trace_missing":[],'
        b'"kernels":[],"conv":[],"work":[],"posts":[[1.0,3],[2.0,3],[2.0,5],[3.0,5]],"placeholders":[]}'
    )


def test_reuse_does_not_allocate_an_expanded_start_list(tmp_path: Path) -> None:
    shard = tmp_path / "shard.json"
    shard.write_text(json.dumps({"starts": {"LOAD": list(range(1024))}, "dma": {}}))
    out = tmp_path / FILENAME
    tracemalloc.start()
    try:
        merge_summaries(out, [(shard, i * 1024_000_000) for i in range(160)])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024**2
    assert json.loads(out.read_bytes())["starts"]["LOAD"] == list(range(160 * 1024))
