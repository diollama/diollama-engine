#!/usr/bin/env python3
"""One llama run in gem5, its timed part split into segments that run at once.

    segments.py --gem5 GEM5 --runner RUNNER --outdir DIR --cache DIR [--jobs N] [--layers-per N]
                RUNNER_ARGS... -- BENCH -m MODEL RUN_ARGS...

RUNNER_ARGS are what configs/soc/riscv_gemmini_se.py takes for a whole run (--cpu atomic
--switch-to minor, the hardware, --trace, --function-trace ...); BENCH -m MODEL RUN_ARGS is the
bench's command line. The run is cut at the first node of a layer (an event, step * 256 + layer), into one
piece per job of about equal estimated host cost (balanced_starts), or with --layers-per N every N prefill
layers and at each decode step. Then:

1. load: the model loaded on the atomic CPU and checkpointed (the bench's --request point),
   kept in --cache under a key of the bench, model, gem5 and system, so a later run with the
   same ones starts here at once. A run then reads what it is asked from a request file.
2. atomic pass: from the load checkpoint, a checkpoint one layer before each segment's start;
   it ends at its last checkpoint.
3. segments: each starts as soon as its checkpoint is written (at most --jobs at a time,
   bounded by the container's memory and CPU count), runs the one layer before it on the
   atomic CPU to warm the caches, switches to the timed CPU at its start and exits at the
   next segment's start. The first starts from the load checkpoint, the last runs to the end.
4. merge: the segments' records, Gemmini summaries, function trace and stats become one run's,
   each segment's cycles and ticks moved to follow the previous segment's end, in --outdir
   under the names one gem5 run writes (diollama_records.tsv via the bench's --records, stats.txt,
   npu-view.json (instead of trace.json), ftrace.system.switch_cpus[0], simout.txt, simerr.txt).

A bench built with DioLlama instrumentation on (its .diollama record, docs/diollama-sdk.md section 8) is
cut at the same places by its coordinator's markers instead: "S" (step S) or "S.L" (layer L of step S).
The request has no --checkpoints, fastforward.py checkpoints at the warm-up markers (--checkpoint-at),
each segment runs with --instrumentation on --dio-switch-at <its cut> --dio-exit-at <the next>, and the
merge moves each segment's ticks from its switch to its exit to follow the previous one's: the segments'
diollama-events.tsv become one, and the bench's own records (if --records is given) are the last
segment's.

progress.json in --outdir says how far it is. The exit code is the first failed gem5's, else 0.
"""

import argparse
import gzip
import hashlib
import itertools
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiler"))
import dio_events
import npu_summary

REQUEST = "/tmp/diollama-llama-request"
TRACE_ARGS = {"--trace": 1, "--function-trace": 0, "--function-trace-scope": 1, "--trace-dma-requests": 0}
LAYER = re.compile(r"-(\d+)$")
# Per-shard stats totals beside the merged run: a QA oracle for the event-file counters, never a source.
SEG_ENERGY = "seg-energy.tsv"
SEG_ENERGY_FIELDS = ("shard", "begin_tick", "end_tick", "begin_kind", "end_kind", "macs", "dram_pj",
                     "drain_macs", "drain_dram_pj", "roi_baseline_macs", "roi_baseline_dram_pj")
RANK_ENERGY = re.compile(r"(?:^|\.)mem_ctrl\.dram\.rank(\d+)\.totalEnergy$")
COUNTER_MACS = "dio.counter.gemmini_macs"
COUNTER_RANK = re.compile(r"dio\.counter\.dram_rank(\d+)_energy_pj$")
# What one segment holds of its own: gem5, the KV cache, activations and the pages it writes.
# Restored from a raw image (mapped copy-on-write) a Qwen2.5-0.5B I8 segment kept 303-306 MiB
# private and shared the weight pages it read with the others (12 at once: 324 MB each).
SEGMENT_BYTES = 380_000_000
SEGMENT_NICE = 10
FASTFORWARD_BYTES = 300_000_000


def gguf_layers(path):
    """<arch>.block_count of a GGUF file."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(read("Q")).decode("utf-8", "replace")

        def skip(kind):
            if kind == 8:
                f.seek(read("Q"), 1)
            elif kind == 9:
                inner, count = read("I"), read("Q")
                if inner == 8:
                    for _ in range(count):
                        f.seek(read("Q"), 1)
                else:
                    f.seek(sizes[inner] * count, 1)
            else:
                f.seek(sizes[kind], 1)

        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path} is not a GGUF file")
        read("I")
        read("Q")
        for _ in range(read("Q")):
            key, kind = string(), read("I")
            if key.endswith(".block_count") and kind in (4, 5, 10, 11):
                return read({4: "I", 5: "i", 10: "Q", 11: "q"}[kind])
            skip(kind)
    raise SystemExit(f"{path} has no block_count")


def option(args, name, default=None):
    return args[args.index(name) + 1] if name in args else default


def without(args, names):
    """args with each of names (and the values they take) left out."""
    out, i = [], 0
    while i < len(args):
        if args[i] in names:
            i += 1 + names[args[i]]
        else:
            out.append(args[i])
            i += 1
    return out


def default_jobs(model):
    limit = Path("/sys/fs/cgroup/memory.max")
    text = limit.read_text().strip() if limit.is_file() else "max"
    memory = int(text) if text.isdigit() else os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    # The weights are file pages every segment shares: count them once, at most the whole model.
    free = memory - 512_000_000 - FASTFORWARD_BYTES - Path(model).stat().st_size
    return max(1, min(os.cpu_count() or 1, free // SEGMENT_BYTES))


def fixed_starts(layers, steps, per):
    """Segment start events: -1 (the usual ROI start), prefill every `per` layers, each decode step."""
    return [-1] + [l for l in range(per, layers, per)] + [s * 256 for s in range(1, steps)]


# Host cost of simulating one layer, in decode layers (Qwen2.5-0.5B, 128 prompt tokens, Minor + Gemmini:
# 2 prefill layers ran 830 s, a decode step of 24 layers 480 s). A prefill layer costs about this much per
# prompt token; a segment adds its start (restore, gem5 setup) and its warm-up, the layer before it on
# the atomic CPU; the last one runs the output and the end of the program too.
PREFILL_LAYER_PER_TOKEN = 0.16
SEGMENT_START = 1.0
WARM_UP = 0.15
TAIL = 2.0
# The checkpoint pass's own time per layer, in the same units: a later piece can only start when the pass
# has reached it.
PASS_PREFILL_LAYER_PER_TOKEN = 0.0021
PASS_DECODE_LAYER = 0.1


def balanced_starts(layers, steps, n_prompt, segments):
    """At most `segments` start events cutting the run's layers so that one wave of jobs ends together:
    a piece ends at the time the checkpoint pass reaches its start plus its own host cost, and the
    latest end is the least possible (bisection on it). Later pieces are smaller, as they start later."""
    prefill = max(1.0, PREFILL_LAYER_PER_TOKEN * n_prompt)
    units = [(-1 if l == 0 else l, prefill, PASS_PREFILL_LAYER_PER_TOKEN * n_prompt) for l in range(layers)]
    units += [(s * 256 + l, 1.0, PASS_DECODE_LAYER) for s in range(1, steps) for l in range(layers)]
    return balance(units, segments)


def balance(units, segments):
    units[-1] = (units[-1][0], units[-1][1] + TAIL, units[-1][2])
    reached = [0.0]
    for _, _, pass_cost in units:
        reached.append(reached[-1] + pass_cost)

    def cut(limit):
        starts, end = [units[0][0]], 0.0
        for i, (event, cost, _) in enumerate(units):
            if i and end + cost > limit:
                starts.append(event)
                end = reached[i] + SEGMENT_START + WARM_UP * units[i - 1][1]
            end += cost
            if end > limit:
                return None
        return starts

    def fits(limit):
        starts = cut(limit)
        return starts is not None and len(starts) <= segments

    low = 0.0
    high = reached[-1] + sum(cost for _, cost, _ in units) + SEGMENT_START
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (low, mid) if fits(mid) else (mid, high)
    return cut(high) or [units[0][0]]


def plan(layers, starts):
    """The starts and the checkpoint event one layer before each later start."""
    def before(event):
        step, layer = divmod(event, 256)
        return event - 1 if layer else (step - 1) * 256 + layers - 1
    return starts, [before(e) for e in starts[1:]]


def dio_plan(rows, jobs, per):
    """Plan in observed window order. A cut and its warm checkpoint are independent
    selectors: checkpoint occurrences count from the previous export, exits from restore."""
    if not rows:
        return [0], [None], [None], []
    layers = [f"{w['step']}.{w['layer']}" for w in rows]
    if per:
        starts = [i for i, w in enumerate(rows) if
                  (w["step"] == rows[0]["step"] and i % per == 0) or
                  (i and w["step"] != rows[i - 1]["step"])]
    else:
        work = [max(1, sum(w["instructions"])) for w in rows]
        scale = min(work)
        starts = balance([(i, cost / scale, PASS_DECODE_LAYER * cost / scale)
                          for i, cost in enumerate(work)], jobs)
    def qualified(mark, count):
        return f"{mark}@{count}" if count > 1 else mark
    cuts = [rows[i]["cut"] for i in starts]
    exits, checkpoints = [], []
    for i, j in zip(starts, starts[1:]):
        mark = layers[j - 1]
        checkpoints.append(qualified(mark, layers[i:j].count(mark)))
        cut = rows[j]["cut"]
        exits.append(qualified(cut, layers[i:j + 1].count(cut)))
    return [rows[i]["step"] for i in starts], cuts, [*exits, None], checkpoints


def instrumented(bench):
    """Whether the bench's .diollama record says it was built with instrumentation on."""
    sys.path.insert(0, str(ROOT / "sdk" / "tools"))
    import dio_preflight

    info = dio_preflight.read_build_info(bench)
    return bool(info and info["instrumentation"])


class Progress:
    """progress.json: the phase and when it began (since, epoch seconds), the segment counts, the steps of the
    segments still waiting, and per started segment (windows) its key, step and the wall times it started and
    ended. Written only on a change."""

    def __init__(self, outdir, segments):
        self.path, self.state = outdir / "progress.json", {"phase": "load", "segments": segments, "done": 0,
                                                            "running": 0, "since": {"load": round(time.time(), 1)}}
        self.windows = {}

    def started(self, key, step):
        self.windows[key] = {"key": key, "step": step, "start": round(time.time(), 1), "end": None}

    def ended(self, key):
        self.windows[key]["end"] = round(time.time(), 1)

    def set(self, **change):
        if "phase" in change and change["phase"] != self.state["phase"]:
            change["since"] = {**self.state["since"], change["phase"]: round(time.time(), 1)}
        state = {**self.state, **change, "windows": list(self.windows.values())}
        if state == self.state and self.path.exists():
            return
        self.state = json.loads(json.dumps(state))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.path)


def gem5(cmd, log, nice=0):
    return subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT,
                            preexec_fn=(lambda: os.nice(nice)) if nice else None)


def load_checkpoint(a, runner, outdir, load_argv, key_parts):
    key = hashlib.sha256()
    with open(load_argv[0], "rb") as f:
        key.update(hashlib.file_digest(f, "sha256").digest())
    model = Path(load_argv[2])
    g = Path(a.gem5).stat()
    key.update(json.dumps([str(model), model.stat().st_size, g.st_size, g.st_mtime_ns, key_parts,
                           "fastforward:DIOLOVL1"]).encode())
    home = Path(a.cache) / key.hexdigest()[:20]
    if (home / "m5.cpt").is_file():
        return home, False
    work = outdir / "seg" / "load"
    shutil.rmtree(work, ignore_errors=True)
    # gem5 sets the process up (image, stack, auxv) and checkpoints it before its first instruction;
    # fastforward.py runs the model load from there to the bench's checkpoint.
    code = gem5([a.gem5, "-re", f"--outdir={work}", a.runner, *runner, "--checkpoint-dir", str(work / "start"),
                 "--checkpoint-raw", "--checkpoint-at-start", *load_argv], outdir / "seg" / "start.log").wait()
    if code == 0:
        code = gem5([sys.executable, str(Path(__file__).with_name("fastforward.py")), str(work / "start" / "cpt.0"),
                     "--exe", load_argv[0], "--config", str(work / "config.json"), "--out", str(work / "cpt"),
                     "--raw", "--full", "--first"], outdir / "seg" / "load.log").wait()
    if code != 0 or not (work / "cpt" / "cpt.0" / "m5.cpt").is_file():
        # Something the fast-forward does not emulate: load on gem5's atomic CPU.
        shutil.rmtree(work / "cpt", ignore_errors=True)
        code = gem5([a.gem5, "-re", f"--outdir={work}", a.runner, *runner, "--checkpoint-dir", str(work / "cpt"),
                     "--checkpoint-raw", "--exit-after-checkpoint", *load_argv], outdir / "seg" / "load-gem5.log").wait()
    if code != 0 or not (work / "cpt" / "cpt.0" / "m5.cpt").is_file():
        raise SystemExit(f"loading the model failed (exit {code}, see {work})")
    home.parent.mkdir(parents=True, exist_ok=True)
    tmp = home.with_name(home.name + f".{os.getpid()}")
    shutil.move(work / "cpt" / "cpt.0", tmp)
    shutil.copyfile(work / "config.json", tmp / "config.json")
    try:
        tmp.rename(home)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    return home, True


def gem5_config(a, runner, outdir, home, load_argv):
    """gem5's config.json of the system (fastforward.py reads the Gemmini parameters from it): kept
    with the load checkpoint, or written by a run that only builds the system."""
    if (home / "config.json").is_file():
        return home / "config.json"
    work = outdir / "seg" / "config"
    code = gem5([a.gem5, "-re", f"--outdir={work}", a.runner, *runner, "--validate-only", *load_argv],
                outdir / "seg" / "config.log").wait()
    if code != 0 or not (work / "config.json").is_file():
        raise SystemExit(f"gem5 could not describe the system (exit {code}, see {work})")
    return work / "config.json"


def run(a, runner, bench_argv):
    outdir = Path(a.outdir)
    (outdir / "seg").mkdir(parents=True, exist_ok=True)
    bench, model = bench_argv[0], option(bench_argv, "-m")
    run_args = without(bench_argv[1:], {"-m": 1, "--records": 1, "--checkpoints": 1, "--request": 1})
    records = option(bench_argv, "--records", str(outdir / "diollama_records.tsv"))
    steps = int(option(run_args, "-n", "16"))
    limit = default_jobs(model)
    jobs = min(max(1, a.jobs), limit) if a.jobs else limit
    dio = instrumented(bench)
    if a.sampling == "layer" and not dio:
        raise SystemExit("Layer sampling requires an SDK-instrumented bench.")
    if dio:
        # The runner's preflight refuses an instrumented bench without it, the load included.
        runner = [*without(runner, {"--instrumentation": 1}), "--instrumentation", "on"]
        starts, cuts, exits, checkpoints = dio_plan([], jobs, a.layers_per)
        seg_records = None
        request = [*run_args, *(["--records", records] if "--records" in bench_argv else [])]
    else:
        layers = gguf_layers(model)
        n_prompt = int(option(run_args, "--n-prompt", 0)) or max(1, len(option(run_args, "-p", "")) // 4)
        chosen = (fixed_starts(layers, steps, a.layers_per) if a.layers_per else
                  balanced_starts(layers, steps, n_prompt, jobs))
        starts, checkpoints = plan(layers, chosen)
        seg_records = outdir / "seg" / "rec.tsv"
        request = [*run_args, "--records", str(seg_records)]
        if checkpoints:
            request += ["--checkpoints", ",".join(map(str, checkpoints))]
    Path(REQUEST).write_bytes(b"".join(arg.encode() + b"\0" for arg in request))
    quiet = without(runner, TRACE_ARGS)
    if dio:
        # Activity recording does not affect the load checkpoint identity.
        quiet = without([arg for arg in quiet if not arg.startswith(("--dio-sample-ns=", "--dio-states="))],
                        {"--dio-sample-ns": 1, "--dio-states": 1})
        quiet += ["--dio-sample-ns", "0", "--dio-states", "off"]
    trace_name = option(runner, "--trace", "trace.json")
    load_argv = [bench, "-m", model, "--request", REQUEST]
    progress = Progress(outdir, len(starts))

    began = time.monotonic()
    home, made = load_checkpoint(a, quiet, outdir, load_argv, quiet)
    progress.set(phase="atomic", load_cached=not made, load_s=round(time.monotonic() - began))

    if a.sampling == "layer":
        from layer_run import sampled_run
        config = gem5_config(a, quiet, outdir, home, load_argv)
        code = sampled_run(a, runner, load_argv, home, config, jobs, progress, began)
        if code is not None:
            return code

    if dio and (jobs > 1 or a.layers_per):
        seg = outdir / "seg"
        def layout(path):
            rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            return rows if rows and rows[-1]["end"] is None else []
        rows = layout(seg / "layers/windows.jsonl")
        if not rows:
            scan = seg / "layout"
            scan.mkdir()
            config = gem5_config(a, quiet, outdir, home, load_argv)
            code = gem5([sys.executable, str(Path(__file__).with_name("layer_pass.py")), str(home), bench,
                         str(config), str(scan), "--layout-only"], seg / "layout.log").wait()
            if code not in (0, 4):
                raise SystemExit(f"layer discovery failed (see {seg / 'layout.log'})")
            # An unsupported layout has no safe cut: measure continuously.
            rows = layout(scan / "windows.jsonl") if code == 0 else []
        starts, cuts, exits, checkpoints = dio_plan(rows, jobs, a.layers_per)
        progress.set(segments=len(starts))
    ends = [*starts[1:], -1]

    def segment(k):
        restore = home if k == 0 else outdir / "seg" / "cpt" / f"cpt.{k - 1}"
        if dio:
            # The first segment switches at the ROI begin (workbegin), the last runs to the end.
            cut = [*(["--dio-switch-at", cuts[k]] if k else []),
                   *(["--dio-exit-at", exits[k]] if exits[k] is not None else [])]
        else:
            cut = ["--init-param", str(1 << 32 | (starts[k] + 1) << 16 | (ends[k] + 1))]
        work = outdir / "seg" / f"s{k}"
        # Below the checkpoint pass, which every later segment waits for: with all CPUs taken by
        # segments it otherwise got a fraction of one and released the last segments late.
        return gem5([a.gem5, "-re", f"--outdir={work}", a.runner, *runner, "--restore", str(restore),
                     *cut, *load_argv], outdir / "seg" / f"s{k}.log", nice=SEGMENT_NICE)

    def gem5_pass():
        return gem5([a.gem5, "-re", f"--outdir={outdir / 'seg' / 'ck'}", a.runner, *quiet, "--restore", str(home),
                     "--checkpoint-dir", str(outdir / "seg" / "cpt"), "--checkpoint-raw", *load_argv],
                    outdir / "seg" / "ck.log")

    atomic, fast = None, False
    if checkpoints:
        config = gem5_config(a, quiet, outdir, home, load_argv)
        atomic = gem5([sys.executable, str(Path(__file__).with_name("fastforward.py")), str(home), "--exe", bench,
                       "--config", str(config), "--out", str(outdir / "seg" / "cpt"), "--raw",
                       *(["--checkpoint-at", ",".join(checkpoints)] if dio else [])],
                      outdir / "seg" / "ck.log")
        fast = True
    ready, running, codes, atomic_code = 1, {}, {}, 0
    order = launch_order(starts, dio)
    # One streaming reducer overlaps gem5 without a pool of simultaneous trace readers.
    with ProcessPoolExecutor(max_workers=1) as reducer:
        pending = []
        while len(codes) < len(starts) or atomic is not None:
            if atomic is not None:
                said = outdir / "seg" / ("ck.log" if fast else "ck/simout.txt")
                ended = atomic.poll() is not None
                written = len(re.findall(r"^DIOLLAMA checkpoint \d+ (?:written in|@ tick) ",
                                         said.read_text(errors="replace"), re.MULTILINE)) if said.is_file() else 0
                ready = 1 + written
                if ended and fast and atomic.returncode != 0 and written == 0 and not dio:
                    # The fast-forward met something it does not emulate: take the checkpoints on gem5
                    # (at the bench's --checkpoints, which an instrumented run does not have).
                    shutil.copyfile(said, outdir / "seg" / "fastforward.log")
                    atomic, fast = gem5_pass(), False
                    progress.set(fastforward="failed, gem5 atomic pass instead")
                    continue
                if ended:
                    atomic_code = atomic.returncode
                    # Events after the end of the program (an early end of sequence) never come.
                    for k in range(ready, len(starts)):
                        codes.setdefault(k, None)
                    atomic = None
            for k, p in list(running.items()):
                if p.poll() is not None:
                    codes[k] = p.returncode
                    del running[k]
                    progress.ended(f"s{k}")
                    work = outdir / "seg" / f"s{k}"
                    if p.returncode == 0 and (work / trace_name).is_file():
                        future = reducer.submit(reduce_segment, work / trace_name, starts[k], ends[k], seg_records)
                        pending.append(future)
                    if k:
                        shutil.rmtree(outdir / "seg" / "cpt" / f"cpt.{k - 1}", ignore_errors=True)
            for k in order:
                if len(running) >= jobs:
                    break
                if k < ready and k not in running and k not in codes:
                    running[k] = segment(k)
                    progress.started(f"s{k}", starts[k] if dio else starts[k] // 256)
            waiting = [starts[k] if dio else starts[k] // 256 for k in range(len(starts)) if k not in running and k not in codes]
            progress.set(phase="segments", done=len(codes), running=len(running), ready=ready, jobs=jobs, waiting=waiting)
            if len(codes) < len(starts) or atomic is not None:
                time.sleep(1)
        for future in pending:
            future.result()
    failed = [c for c in (atomic_code, *codes.values()) if c not in (0, None)]
    progress.set(phase="merge")
    ran = [k for k in range(len(starts)) if codes.get(k) == 0]
    merge(outdir, ran, starts, ends, seg_records, None if dio else Path(records))
    # A failed segment's own exit line and stderr say why the run failed, not the last good segment's.
    broken = next((k for k in sorted(codes) if codes[k] not in (0, None)), None)
    for name in ("simout.txt", "simerr.txt") if broken is not None else ():
        if (outdir / "seg" / f"s{broken}" / name).is_file():
            shutil.copyfile(outdir / "seg" / f"s{broken}" / name, outdir / name)
    # What one run leaves stays; the segments' traces and checkpoints are merged or spent.
    shutil.rmtree(outdir / "seg" / "cpt", ignore_errors=True)
    shutil.rmtree(outdir / "seg" / "load", ignore_errors=True)
    if not failed:
        for spent in (outdir / "seg").glob(f"*/{npu_summary.FILENAME}"):
            spent.unlink()
    for spent in (outdir / "seg").glob("*/ftrace.*"):
        spent.unlink()
    progress.set(phase="done", wall_s=round(time.monotonic() - began))
    return failed[0] if failed else 0


def read_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        f = line.split("\t", 8)
        rows.append(f)
    return rows


def event_row(rows, event):
    step, layer = divmod(event, 256)
    for i, f in enumerate(rows):
        if f[0] == "N" and int(f[1]) == step and (m := LAYER.search(f[8])) and int(m.group(1)) == layer:
            return i
    return None


def stats_blocks(path):
    blocks, cur = [], None
    for line in Path(path).read_text().splitlines():
        if "Begin Simulation Statistics" in line:
            cur = {}
            blocks.append(cur)
        elif cur is not None and (parts := line.split()) and len(parts) >= 2 and not line.startswith("-"):
            try:
                cur[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return blocks


def stat(block, suffix):
    return next((v for k, v in block.items() if k == suffix or k.endswith("." + suffix)), 0.0)


def edges(work):
    """(a, b): the tick a segment switched to the timed CPU and the tick it exited, each None if not said."""
    said = (work / "simout.txt").read_text(errors="replace")
    switched = re.search(r"DIOLLAMA switched to \S+ @ tick (\d+)", said)
    exited = re.search(r"Exiting @ tick (\d+)", said)
    return int(switched.group(1)) if switched else None, int(exited.group(1)) if exited else None


def rank_energy(block):
    """{rank: pJ} of one stats block's DRAM ranks (empty when the block has no energy lines)."""
    energy = {}
    for key, value in block.items():
        if m := RANK_ENERGY.search(key):
            energy[int(m.group(1))] = energy.get(int(m.group(1)), 0.0) + value
    return energy


def dio_exit_tick(work):
    """The tick a shard exited at its --dio-exit-at marker, None when it ended otherwise."""
    said = work / "simout.txt"
    m = re.search(r"Exiting @ tick (\d+) because dio exit", said.read_text(errors="replace")) if said.is_file() else None
    return int(m.group(1)) if m else None


def counters_off(work: Path) -> bool:
    """Read the recorder's effective setting; old shards without it keep the default."""
    config = work / "config.ini"
    return config.is_file() and "record_counters=false" in config.read_text().splitlines()


def append_exit_closing(work):
    """Close a shard that ended at a dio_exit marker (docs/diollama-sdk.md section 5, close rows): the exit's
    final stats dump settles DRAM energy after the marker's snapshot, so a dio.counter.close_<kind> row (value =
    the marker's tick) and closing rows at that tick (the last detail flag, each rank's settled energy, floored)
    go into the shard's event file right after its rows up to that tick, after the runner's own close group (a full
    snapshot taken before the dump). Nothing when the shard did not end at a dio_exit, has counters off, has no
    DRAM energy in its final stats block, or already carries a settled group of that marker: a close row followed
    only by the detail flag and the rank energies (never decided by values, which may equal the snapshot's).
    Returns whether it wrote."""
    exit_at = dio_exit_tick(work)
    path = dio_events.event_path(work)
    if exit_at is None or not path.is_file() or not (work / "stats.txt").is_file() or counters_off(work):
        return False
    blocks = stats_blocks(work / "stats.txt")
    energy = rank_energy(blocks[-1]) if blocks else {}
    if not energy:
        return False
    rows = dio_events.parse(path)
    mark = next((r for r in reversed(rows) if r.hart == 0 and r.kind in ("step", "layer") and r.tick <= exit_at), None)
    if mark is None:
        return False
    close = f"{dio_events.CLOSE_PREFIX}{mark.kind}"
    settled = {f"dio.counter.dram_rank{r}_energy_pj": int(pj) for r, pj in sorted(energy.items())}
    indexed = dio_events.manifested(rows)
    if indexed and any(r.tick == mark.tick and r.scope == "exit/settle" for r in rows):
        return False  # Never re-declare an existing settlement, even if it is damaged.
    for i, r in enumerate(rows):
        if r.kind == "counter" and r.name == close and r.value == mark.tick:
            group = {g.name for g in itertools.takewhile(
                lambda g: g.kind == "counter" and g.name not in (close, *dio_events.GROUP_METADATA), rows[i + 1:])}
            if group - {dio_events.DETAILED} == settled.keys():
                return False
    flag = next((r for r in reversed(rows) if r.kind == "counter" and r.name == dio_events.DETAILED), None)
    hart = flag.hart if flag else 0
    closing = [dio_events.Row(mark.tick, hart, "counter", close, mark.tick, 0)]
    if flag:
        closing.append(flag._replace(tick=mark.tick))
    closing += [dio_events.Row(mark.tick, hart, "counter", name, pj, 0) for name, pj in settled.items()]
    if indexed:
        closing = dio_events.group_rows(closing, "exit/settle", "settle")
    at = next((i for i in range(len(rows) - 1, -1, -1) if rows[i].tick <= mark.tick), -1) + 1
    rows[at:at] = closing
    if path.suffix == ".gz":
        plain = path.with_suffix("")
        dio_events.write(plain, rows)
        path.write_bytes(gzip.compress(plain.read_bytes()))
        plain.unlink()
    else:
        dio_events.write(path, rows)
    return True


def _snapshot(rows, start):
    """(macs, dram pJ over ranks) of the counter rows right after rows[start], each None if not there."""
    macs, ranks = None, {}
    for r in rows[start + 1:]:
        if r.kind != "counter" or r.name in (dio_events.EPOCH, dio_events.EPOCH_CPU):
            break
        if r.name == COUNTER_MACS and macs is None:
            macs = r.value
        elif (m := COUNTER_RANK.fullmatch(r.name)) and int(m.group(1)) not in ranks:
            ranks[int(m.group(1))] = r.value
    return macs, sum(ranks.values()) if ranks else None


def shard_energy(work, shard, at, begin, end, first, last):
    """One seg-energy.tsv row: a shard's stats interval [begin, end] (in the merged run's ticks, or the shard's own),
    its kinds, and Gemmini MACs and DRAM energy over the blocks its timed CPU ran (finalTick > at). A shard opened
    by a handoff from an atomic CPU has the drain (its post-switch snapshot, counted from the reset) taken out;
    the first shard carries its RoiBegin snapshot as the baseline. A value its files do not hold is None."""
    blocks = [b for b in stats_blocks(work / "stats.txt") if stat(b, "finalTick") > at] \
        if (work / "stats.txt").is_file() else []
    counted = [b for b in blocks if any(k.endswith("gemmini.macs") for k in b)]
    macs = sum(stat(b, "gemmini.macs") for b in counted) if counted else None
    energies = [rank_energy(b) for b in blocks]
    dram = sum(sum(e.values()) for e in energies) if any(energies) else None
    path = dio_events.event_path(work)
    rows = dio_events.parse(path) if path.is_file() else []
    drain_macs = drain_dram = base_macs = base_dram = None
    if first:
        begin_at = next((i for i, r in enumerate(rows) if r.kind == "roi_begin"), None)
        if begin_at is not None:
            base_macs, base_dram = _snapshot(rows, begin_at)
    else:
        switch = next((i for i, r in enumerate(rows) if r.kind == "counter" and r.name == dio_events.EPOCH_CPU), None)
        flag = next((r for r in reversed(rows[:switch]) if r.kind == "counter" and r.name == dio_events.DETAILED),
                    None) if switch is not None else None
        if flag is not None and flag.value == 0:
            drain_macs, drain_dram = _snapshot(rows, switch)
            if macs is not None and drain_macs is not None:
                macs -= drain_macs
            if dram is not None and drain_dram is not None:
                dram -= drain_dram
    if not last:
        end_kind = "marker"
    else:
        roi_end = next((r.tick for r in reversed(rows) if r.kind == "roi_end"), None)
        settled = max((stat(b, "finalTick") for b in blocks), default=0)
        end_kind = "roi" if roi_end is not None and settled <= roi_end else "exit"
    return {"shard": shard, "begin_tick": int(begin), "end_tick": int(end), "begin_kind": "roi" if first else "cut",
            "end_kind": end_kind, "macs": macs, "dram_pj": dram, "drain_macs": drain_macs,
            "drain_dram_pj": drain_dram, "roi_baseline_macs": base_macs, "roi_baseline_dram_pj": base_dram}


def write_seg_energy(path, rows):
    def text(v):
        if v is None:
            return ""
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
    with open(path, "w") as out:
        out.write("\t".join(SEG_ENERGY_FIELDS) + "\n")
        out.writelines("\t".join(text(row[f]) for f in SEG_ENERGY_FIELDS) + "\n" for row in rows)


def launch_order(starts, dio=False):
    # The final shard runs through program exit; prefill shards cost roughly twice a decode shard.
    # Keep checkpoint order within each priority, and let the launcher skip not-ready shards.
    return sorted(range(len(starts)), key=lambda k: (k != len(starts) - 1,
                                                      starts[k] != starts[0] if dio else starts[k] >= 256))


def legacy_bounds(rows, start, end):
    lo = next(i for i, f in enumerate(rows) if f[0] == "S") if start < 0 else event_row(rows, start)
    if lo is None:
        raise SystemExit(f"no record of start event {start}")
    hi = event_row(rows, end) if end >= 0 else None
    return lo, len(rows) - 1 if hi is None else hi


def reduce_segment(path, start, end, seg_records):
    if seg_records is None:
        lo, hi = edges(path.parent)
    else:
        # Keep the legacy record clock: these are the same rows merge uses to stitch its stats.
        rows = read_rows(f"{seg_records}.seg{start}")
        a, b = legacy_bounds(rows, start, end)
        period = stat(stats_blocks(path.parent / "stats.txt")[0], "clk_domain.clock") or 1000.0
        lo, hi = int(rows[a][3]) * period, int(rows[b][3]) * period
    if lo is None or hi is None or hi < lo:
        raise SystemExit(f"{path.parent} did not say its switch and exit ticks")
    npu_summary.reduce_trace(path, (lo, hi))


def merge(outdir, ran, starts, ends, seg_records, records):
    """One run's files out of the segments' (see the module text). Without seg_records (an instrumented run)
    each segment's window is its switch to its exit tick and the steps are those of the merged events."""
    if not ran:
        return
    seg = outdir / "seg"
    last = ran[-1]
    period = stat(stats_blocks(seg / f"s{last}" / "stats.txt")[0], "clk_domain.clock") or 1000.0
    windows, marks = {}, {}
    if seg_records is None:
        at = None
        for k in ran:
            a, b = edges(seg / f"s{k}")
            if a is None or b is None or b < a:
                raise SystemExit(f"segment {k} did not say its switch and exit ticks")
            at = a if at is None else at
            windows[k] = (a, b, at - a)
            at += b - a
    else:
        rows = {k: read_rows(f"{seg_records}.seg{starts[k]}") for k in ran}
        base = rows[last]
        cycles: dict[int, int] = {}
        insts: dict[int, int] = {}
        for k in ran:
            r = rows[k]
            lo, hi = legacy_bounds(r, starts[k], ends[k])
            if lo not in cycles:
                cycles[lo], insts[lo] = int(r[lo][3]), int(r[lo][4])
            for i in range(lo + 1, hi + 1):
                cycles[i] = cycles[i - 1] + int(r[i][3]) - int(r[i - 1][3])
                insts[i] = insts[i - 1] + int(r[i][4]) - int(r[i - 1][4])
            windows[k] = (int(r[lo][3]) * period, int(r[hi][3]) * period, (cycles[lo] - int(r[lo][3])) * period)
        with open(records, "w") as out:
            for i, f in enumerate(base):
                if f[0] != "M" and i in cycles:
                    f = [*f[:3], str(cycles[i]), str(insts[i]), *f[5:]]
                out.write("\t".join(f) + "\n")
        for i, f in enumerate(base):
            if f[0] in "SE" and i in cycles:
                marks.setdefault(int(f[1]), {})[f[0]] = cycles[i]

    # Every expected shard: one without a summary (failed, never ran, or no trace) is a missing range in
    # merged time; a shard that never ran has no time of its own and sits at its seam.
    summaries, missing, cursor = [], [], (windows[ran[0]][0] + windows[ran[0]][2]) / 1e6
    for k in range(len(starts)):
        if k in windows:
            lo, hi, shift = windows[k]
            path = seg / f"s{k}" / npu_summary.FILENAME
            if path.is_file():
                summaries.append((path, shift))
            else:
                missing.append(((lo + shift) / 1e6, (hi + shift) / 1e6))
            cursor = (hi + shift) / 1e6
        else:
            missing.append((cursor, cursor))
    npu_summary.merge_summaries(outdir / npu_summary.FILENAME, summaries, missing=missing)

    name = next((n for n in ("ftrace.system.switch_cpus", "ftrace.system.switch_cpus0")
                 if (seg / f"s{last}" / n).is_file()), None)
    if name:
        line = re.compile(r"^(\d+): (.*)$")
        with open(outdir / name, "w") as out:
            for k in ran:
                lo, hi, shift = windows[k]
                path = seg / f"s{k}" / name
                if not path.is_file():
                    continue
                with open(path, errors="replace") as lines:
                    for text in lines:
                        if (m := line.match(text.rstrip("\n"))) and lo <= int(m.group(1)) <= hi:
                            out.write(f"\n{int(m.group(1)) + int(shift)}: {m.group(2)}")

    by_step, faults, shards, energy = {}, 0.0, [], []
    for k in ran:
        append_exit_closing(seg / f"s{k}")
        lo, hi, shift = windows[k]
        energy.append(shard_energy(seg / f"s{k}", k, lo, lo + shift, hi + shift, k == 0, k == len(starts) - 1))
        blocks = stats_blocks(seg / f"s{k}" / "stats.txt")
        faults += sum(stat(b, "gemmini.modelFaults") for b in blocks)
        a, b = edges(seg / f"s{k}")
        at = a or 0
        event_file = dio_events.event_path(seg / f"s{k}")
        if a is not None and b is not None and event_file.is_file():
            shards.append((event_file, at, b))
        step = starts[k] if seg_records is None else max(0, starts[k] // 256)
        # The blocks the timed CPU ran: the warm-up layer may close an earlier step's block first.
        for b in (b for b in blocks if stat(b, "finalTick") > at):
            by_step[step] = by_step.get(step, 0.0) + stat(b, "gemmini.commands")
            step += 1
    write_seg_energy(outdir / SEG_ENERGY, energy)
    if shards and len(shards) == len(ran):
        events = dio_events.merge(shards)
        if all(counters_off(path.parent) for path, _, _ in shards):
            # The shared profiler merger adds a seam epoch even to counter-free inputs.
            events = [row for row in events if row.kind != "counter"]
        dio_events.write(outdir / dio_events.EVENTS, events)
        if seg_records is None:
            # The steps' merged ticks in cycles, as the records give them (markers retire on clock edges).
            for w in dio_events.intervals(events)[1]:
                marks[w.step] = {"S": w.begin / period, "E": w.end / period}
    for name in ("load", "ck"):
        if (seg / name / "stats.txt").is_file():
            faults += sum(stat(b, "gemmini.modelFaults") for b in stats_blocks(seg / name / "stats.txt"))
    with open(outdir / "stats.txt", "w") as out:
        def block(values):
            out.write("\n---------- Begin Simulation Statistics ----------\n")
            out.writelines(f"{key} {value}\n" for key, value in values.items())
            out.write("---------- End Simulation Statistics   ----------\n")
        block({"simTicks": 0, "finalTick": 0, "simFreq": 1e12, "system.clk_domain.clock": period,
               "system.gemmini.modelFaults": faults})
        for step in sorted(marks):
            s, e = marks[step].get("S"), marks[step].get("E")
            if s is None or e is None:
                continue
            block({"simTicks": int((e - s) * period), "finalTick": int(e * period), "simFreq": 1e12,
                   "system.clk_domain.clock": period, "system.gemmini.commands": by_step.get(step, 0.0),
                   "system.gemmini.modelFaults": 0})
    for name in ("simout.txt", "simerr.txt", "config.ini", "config.json"):
        if (seg / f"s{last}" / name).is_file():
            shutil.copyfile(seg / f"s{last}" / name, outdir / name)


def main(argv):
    if "--" not in argv:
        raise SystemExit(__doc__)
    cut = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--gem5", required=True)
    p.add_argument("--runner", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--jobs", type=int, default=0)
    p.add_argument("--sampling", choices=("full", "layer"), default="full")
    p.add_argument("--layers-per", type=int, default=0,
                   help="cut every N prefill layers and at each decode step (default: equal-cost cuts, one per job)")
    a, runner = p.parse_known_args(argv[:cut])
    return run(a, runner, argv[cut + 1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
