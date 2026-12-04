"""Compare baseline and compact Studio artifacts for one real run (not unittest discovery)."""

import gzip
import json
import sys
from collections import defaultdict
from math import floor, fsum
from pathlib import Path


def load(run, name):
    return json.loads((run / f"{name}.json").read_bytes())


def check(baseline, compact):
    old = load(baseline, "timeline")
    overview = load(compact, "timeline")
    lod = overview["lod"]
    width = lod["chunk_us"]
    dma_width = old["dma_bin_us"]
    for key in old.keys() - {"lanes", "lane_commands", "dma", "dma_write", "dma_bin_us", "nodes", "spans"}:
        assert old[key] == overview[key], key

    restored = defaultdict(list)
    for index in lod["chunks"]:
        with gzip.open(compact / lod["directory"] / f"{index}.json.gz", "rt") as handle:
            chunk = json.load(handle)
        counted = chunk.get("lane_commands", {})
        for name, rows in chunk.get("lanes", {}).items():
            own = [floor(row[0] / width) == index for row in rows]
            restored["lanes", name].extend(row for row, mine in zip(rows, own) if mine)
            restored["lane_commands", name].extend(n for n, mine in zip(counted.get(name, []), own) if mine)
        for group, start in [
            ("spans", lambda row: row["begin_us"]),
            ("nodes", lambda row: row[0]),
            ("dma", lambda row: row[0] * dma_width),
            ("dma_write", lambda row: row[0] * dma_width),
        ]:
            restored[group].extend(row for row in chunk.get(group, []) if floor(start(row) / width) == index)
    for key in ("spans", "nodes", "dma", "dma_write"):
        assert old.get(key, []) == restored[key], key
    for group in ("lanes", "lane_commands"):
        for name, rows in old.get(group, {}).items():
            assert restored[group, name] == rows, (group, name)
    for name, counts in old.get("lane_commands", {}).items():
        assert sum(counts) == sum(overview["lane_commands"][name]), name
    for name, rows in old["lanes"].items():
        assert fsum(b - a for a, b in rows) == overview["lane_busy_us"][name], name
    assert sum(size for _, size in old["dma"]) == sum(size for _, size in overview["dma"])
    del old, restored

    def without_text(report):
        for key in ("text", "prompt", "generated"):
            report.pop(key, None)
        for step in report["steps"]:
            if step.get("token"):
                step["token"][1] = None
        return report

    assert without_text(load(baseline, "report")) == without_text(load(compact, "report")), "report"
    assert [e for e in load(baseline, "perfetto") if e["pid"] != 9100] == [
        e for e in load(compact, "perfetto") if e["pid"] != 9100
    ], "application track"
    print(f"EXACT {compact.name}: report, application tracks, timeline intervals, and overview measurements")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:3]))
