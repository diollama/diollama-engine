#!/usr/bin/env bash
# bash simulator/npu/tests/gates/perf_ab.sh <reference build> <candidate build>
set -eu
exec python3 - "$@" <<'PY'
import resource
import statistics
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit("usage: bash perf_ab.sh <build A> <build B>")

golden = Path.home() / "aisa-lab/DynDNN/llama.cpp-gemmini/ggml/src/ggml-gemmini/tests/golden"
files = sorted(golden.glob("*.golden"))
if len(files) != 4:
    raise SystemExit(f"expected four streams under {golden}")


def measure(build):
    # Only this replay runs between samples of cumulative child CPU time.
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = subprocess.run(
        [Path(build) / "npu_trace_replay", "--check",
         "simulator/npu/tests/replay/baseline.sha256", *files],
        check=True, stdout=subprocess.PIPE, text=True,
    )
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if result.stdout.strip() != "REPLAY_PASS 168 SKIPPED 0":
        raise SystemExit(result.stdout)
    return (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)


a, b = [], []
for pairs in (7, 14):
    while len(a) < pairs:
        a.append(measure(sys.argv[1]))
        b.append(measure(sys.argv[2]))
        print(f"pair {len(a)} A={a[-1]:.6f}s B={b[-1]:.6f}s", flush=True)
    ma, mb = statistics.median(a), statistics.median(b)
    print(f"{pairs} pairs median A={ma:.6f}s median B={mb:.6f}s B/A={mb/ma:.6f}", flush=True)
    if mb / ma <= 1.03:
        sys.exit(0)
raise SystemExit("confirmed slowdown above 3%")
PY
