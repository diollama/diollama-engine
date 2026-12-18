"""Byte ordering and bounded workspace for sampled windows."""

import gzip
import json
import shutil
import subprocess
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llama_breakdown import hardware_lanes, npu_in
from npu_summary import FILENAME, load_view, merge_summaries
from studio_timeline import write_timeline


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


def test_dense_lanes_keep_ranges_and_chunk_seams(tmp_path: Path) -> None:
    starts = list(range(0, 20000, 2))
    view_file = tmp_path / FILENAME
    view_file.write_text(json.dumps({
        "starts": {"LOAD": starts, "STORE": [], "EXECUTE": []},
        "busy": {"LOAD": [[s, s + 1] for s in starts], "STORE": [], "EXECUTE": []},
        "dma": {"DMA_READ": [[s, s + 1, 32, 2] for s in starts], "DMA_WRITE": []},
        "waits": {},
    }))
    view = load_view(view_file)
    projected = hardware_lanes(view, 0.5, [])
    write_timeline(tmp_path, dict(projected, end=20000, nodes=[]))
    counts = npu_in(view, 9999.5, 10004)
    assert counts["DMA_READ"] == {"us": 2, "bytes": 64, "requests": 4}
    assert counts["gemmini_commands"] == 2
    directory = next(tmp_path.glob("timeline-detail-*"))
    for index, edge in [(0, -1), (1, 0)]:
        with gzip.open(directory / f"{index}.json.gz") as f:
            detail = json.load(f)
        assert detail["lanes"]["LOAD"][edge] == [9999.5, 10000.5]
        assert detail["lane_commands"]["LOAD"][edge] == 1


def test_failed_run_keeps_donors_even_if_reporting_succeeds(tmp_path: Path) -> None:
    profiler = Path(__file__).resolve().parents[1]
    guest = profiler.parent / "app/studio/service/guest/llama_report.py"
    shutil.copytree(profiler / "tests/fixtures/dio_studio", tmp_path, dirs_exist_ok=True)
    shard = tmp_path / "seg/0.1" / FILENAME
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"donor")
    subprocess.run([sys.executable, str(guest), str(tmp_path), str(profiler), "", "", "", "failed"],
                   check=True, timeout=30)
    assert (tmp_path / "report.json").is_file()
    assert shard.read_bytes() == b"donor"
    subprocess.run([sys.executable, str(guest), str(tmp_path), str(profiler), "", "", "", "succeeded"],
                   check=True, timeout=30)
    assert not shard.exists()
