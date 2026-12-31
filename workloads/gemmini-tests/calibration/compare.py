#!/usr/bin/env python3
"""Compare gem5 Gemmini-region cycle counts against the RTL reference.

usage: compare.py <rtl-reference.tsv> <gem5 run dir> [--tol 5]
       compare.py --emit-reference <rtl log dir>  > rtl-reference.tsv

The gem5 run dir holds one sub-directory per test with gem5's simout.txt
(e.g. .omo/g2/bm); the RTL log dir holds <test>.log Verilator outputs.
Metrics are matched by test, metric name and print order. Exit status is 1
when a calibration-set metric is out of tolerance.
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

CALIBRATION = """mvin_mvout mvin_mvout_acc matmul_ws matmul_os tiled_matmul_ws
tiled_matmul_os tiled_matmul_ws_At tiled_matmul_ws_perf conv conv_rect
conv_first_layer conv_with_pool conv_dw resadd global_average matrix_add
calib_micro""".split()

# The directed gate is end-to-end, including CONFIG_EX. Single-operation
# micro points are reported separately because the brief permits explanations.
NOT_GATED = re.compile(r"^(cpu_.*|ideal|.*_1)$")

PATTERNS = [
    (re.compile(r"^CALIB (\S+) (\d+)"), lambda m, side: m[1]),
    (re.compile(r"Gemmini (\S+) took (\d+) cycles"), lambda m, side: f"gemmini_{m[1]}"),
    (re.compile(r"CPU (\S+) took (\d+) cycles"), lambda m, side: f"cpu_{m[1]}"),
    # "Cycles taken" belongs to the most recent "Starting ... CPU/gemmini".
    (re.compile(r"Cycles taken: (\d+)"), lambda m, side: f"{side}_cycles"),
    (re.compile(r"Ideal cycles: (\d+)"), lambda m, side: "ideal"),
]
STARTING = re.compile(r"Starting (.*)", re.IGNORECASE)


def parse_output(text: str) -> dict[str, list[int]]:
    found: defaultdict[str, list[int]] = defaultdict(list)
    side = "gemmini"
    for line in text.replace("\r", "").splitlines():
        start = STARTING.search(line)
        if start:
            side = "cpu" if "cpu" in start[1].lower() else "gemmini"
            continue
        for regex, name in PATTERNS:
            m = regex.search(line)
            if m and name(m, side) != "done":
                found[name(m, side)].append(int(m.groups()[-1]))
                break
    return found


def emit_reference(logdir):
    for log in sorted(Path(logdir).glob("*.log")):
        text = log.read_text(errors="replace")
        status = re.search(r"RTL_EXIT=(\d+)", text)
        if not status:
            continue
        if status[1] != "0":
            print(f"{log.stem}\trtl_exit\t{status[1]}")
            continue
        for metric, values in parse_output(text).items():
            for v in values:
                print(f"{log.stem}\t{metric}\t{v}")


def parse_reference(path):
    ref = defaultdict(lambda: defaultdict(list))
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        test, metric, cycles = line.split("\t")
        ref[test][metric].append(int(cycles))
    return ref


def main():
    if sys.argv[1:2] == ["--rocket"]:
        # Keep isolated (-I) historical invocations independent of the new judge.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from runpy import run_path

        _ = run_path(str(Path(__file__).with_name("rocket_gate.py")), run_name="__main__")
    if len(sys.argv) == 3 and sys.argv[1] == "--emit-reference":
        emit_reference(sys.argv[2])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("rundir")
    ap.add_argument("--tol", type=float, default=5.0)
    args = ap.parse_args()

    ref = parse_reference(args.reference)
    failed = False
    print(f"{'set':5} {'test':28} {'metric':22} {'rtl':>9} {'gem5':>9} {'err%':>7}")
    for test in sorted(ref, key=lambda t: (t not in CALIBRATION, t)):
        out = Path(args.rundir) / test / "simout.txt"
        model = parse_output(out.read_text(errors="replace")) if out.exists() else {}
        kind = "calib" if test in CALIBRATION else "held"
        for metric, rtl_values in ref[test].items():
            for i, rtl in enumerate(rtl_values):
                values = model.get(metric, [])
                if i >= len(values):
                    print(f"{kind:5} {test:28} {metric:22} {rtl:9d} {'-':>9} {'missing':>7}")
                    failed |= kind == "calib" and not NOT_GATED.match(metric)
                    continue
                err = (values[i] - rtl) / rtl * 100
                gated = kind == "calib" and not NOT_GATED.match(metric)
                flag = "" if not gated or abs(err) <= args.tol else "  OUT"
                failed |= bool(flag)
                print(f"{kind:5} {test:28} {metric:22} {rtl:9d} {values[i]:9d} {err:7.1f}{flag}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
