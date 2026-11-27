#!/usr/bin/env python3
"""Sweep SoCmulator gem5 runs over config-flag axes and compare them.

    sweep.py --gem5 <gem5.opt> --config <config.py> --root <out root>
             --axis NAME=frag1,frag2,... [--axis ...] [--jobs N] [--dry-run]
             <workload binary> [<workload binary> ...]

Each --axis is a name and comma-separated config flag fragments (an empty
fragment means "no flags"). The cartesian product of the axes, times the
workloads, is run as

    gem5 -re --outdir=<root>/<point-id>/<workload> <config> <flags> \\
         --trace trace.json <binary>

in a pool of --jobs processes (default min(cores, 4)); <point-id> is built
from the axis values, e.g. cpu-cpu-minor_mem-default. Every finished run
is passed to analyze.analyze(). <root>/sweep.json gets all points (flags,
exit code, wall time, key metrics) and a Markdown table is printed: exit,
wall s, sim us, NPU active span us, EXECUTE utilization over that span,
DMA read GB/s while active, and core stall us per reason. A run with a
nonzero exit or a missing/unreadable trace stays in the table, flagged in
the exit column; the script exits 1 if any run failed.

    sweep.py --gem5 build/RISCV/gem5.opt --config configs/soc/riscv_gemmini_se.py \\
        --root out/sweep --jobs 4 \\
        --axis cpu='--cpu minor','--cpu timing' --axis mem='','--caches' \\
        --axis mode='','--bare-metal' tests/matmul tests/conv

--dry-run prints the command lines and runs nothing. Only the Python
standard library is used.
"""

import argparse
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# analyze.py sits beside this file; python3 -I leaves the script directory
# off sys.path, so add it explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402


def parse_axis(text):
    name, sep, values = text.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"--axis wants NAME=v1,v2,..., got {text!r}")
    return name, values.split(",")


def slug(fragment):
    return re.sub(r"[^A-Za-z0-9]+", "-", fragment).strip("-") or "default"


def build_points(axes):
    """One (point id, {axis: fragment}) per cartesian-product point."""
    points = []
    for combo in itertools.product(*(values for _, values in axes)):
        flags = {name: frag for (name, _), frag in zip(axes, combo)}
        points.append(("_".join(f"{n}-{slug(f)}" for n, f in flags.items()) or "base",
                       flags))
    ids = [pid for pid, _ in points]
    if len(set(ids)) != len(ids):
        sys.exit("sweep: axis values collide after slugging; make them distinct")
    return points


def command(args, outdir, flags, binary):
    cmd = [args.gem5, "-re", f"--outdir={outdir}", args.config]
    for frag in flags.values():
        cmd += shlex.split(frag)
    return cmd + ["--trace", args.trace, binary]


def key_metrics(report):
    t, units, waits = report["time"], report["units"], report["waits"]
    return {
        "sim_us": t["sim_us"],
        "npu_active_span_us": t["npu_active_span_us"],
        "execute_util_active": units["EXECUTE"]["utilization_active"],
        "dma_read_gbps_while_active": report["dma"]["DMA_READ"]["bandwidth_gbps_while_active"],
        "core_stall_us": {k: w["us"] for k, w in sorted(waits.items())},
    }


def run_one(job):
    args, run = job
    outdir = Path(run["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        with open(outdir / "gem5.log", "w") as log:
            run["exit"] = subprocess.run(run["cmd"], stdout=log,
                                         stderr=subprocess.STDOUT).returncode
    except OSError as e:
        run["exit"], run["error"] = 127, f"cannot run gem5: {e}"
    run["wall_s"] = time.monotonic() - start

    trace, stats = outdir / args.trace, outdir / "stats.txt"
    if not trace.exists() or not stats.exists():
        run.setdefault("error", f"missing {args.trace if not trace.exists() else 'stats.txt'}")
        return run
    try:
        run["metrics"] = key_metrics(analyze.analyze(trace, stats))
    except (ValueError, KeyError, OSError) as e:
        run["error"] = f"analyze failed: {e!r}"
    return run


def exit_cell(run):
    if run["exit"] == 0 and "metrics" in run:
        return "0"
    return f"{run['exit']} ({run['error']})" if "error" in run else str(run["exit"])


def table(runs):
    lines = ["| point | workload | exit | wall s | sim us | NPU active span us | "
             "EXECUTE util (NPU span) | DMA read GB/s active | core stall us |",
             "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for r in runs:
        m = r.get("metrics")
        if m:
            stall = " ".join(f"{k}={v:.3f}" for k, v in m["core_stall_us"].items()) or "none"
            cells = [f"{m['sim_us']:.3f}", f"{m['npu_active_span_us']:.3f}",
                     f"{100 * m['execute_util_active']:.1f}%",
                     f"{m['dma_read_gbps_while_active']:.3f}", stall]
        else:
            cells = ["-"] * 5
        lines.append(f"| {r['point']} | {r['workload']} | {exit_cell(r)} | "
                     f"{r['wall_s']:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gem5", required=True, help="gem5 binary")
    p.add_argument("--config", required=True, help="gem5 config script")
    p.add_argument("--root", type=Path, required=True, help="output root directory")
    p.add_argument("--axis", action="append", default=[], type=parse_axis,
                   metavar="NAME=v1,v2,...", help="repeatable; values are flag fragments")
    p.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 4))
    p.add_argument("--trace", default="trace.json", help="trace file name in each outdir")
    p.add_argument("--dry-run", action="store_true", help="print command lines only")
    p.add_argument("workloads", nargs="+", help="workload binaries")
    args = p.parse_args(argv)

    names = [Path(w).name for w in args.workloads]
    if len(set(names)) != len(names):
        sys.exit("sweep: workload binaries need distinct file names")

    runs = []
    for pid, flags in build_points(args.axis):
        for binary, name in zip(args.workloads, names):
            outdir = args.root / pid / name
            runs.append({"point": pid, "flags": flags, "workload": name,
                         "binary": binary, "outdir": str(outdir),
                         "cmd": command(args, outdir, flags, binary)})

    if args.dry_run:
        for run in runs:
            print(shlex.join(run["cmd"]))
        return 0

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        runs = list(pool.map(run_one, [(args, run) for run in runs]))

    (args.root / "sweep.json").write_text(json.dumps(
        {"gem5": args.gem5, "config": args.config, "axes": dict(args.axis),
         "points": runs}, indent=2))
    print(table(runs), end="")
    return 0 if all(r["exit"] == 0 and "metrics" in r for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
