"""Launch detailed layers while the single functional producer is still running."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from layer_merge import Unreconciled, measured_bounds, reconstruct
from layer_series import candidates, refine
from segments import (SEG_ENERGY, SEGMENT_NICE, append_exit_closing, edges, gem5, option, shard_energy, stat,
                      stats_blocks, write_seg_energy)
import npu_summary


def sampled_run(a, runner, argv, home, config, jobs, progress, began):
    out = Path(a.outdir)
    seg = out / "seg"
    snapshots = seg / "layers"
    snapshots.mkdir()
    rows, running, ticks, energy = [], {}, {}, {}
    trace = option(runner, "--trace", "trace.json")
    stream = snapshots / "windows.jsonl"
    stream.touch()
    producer = gem5([sys.executable, str(Path(__file__).with_name("layer_pass.py")),
                     str(home), argv[0], str(config), str(snapshots)], seg / "pass.log")

    def launch(w):
        key = w["key"]
        work = seg / key
        args = (["--dio-switch-at", w["cut"]] if w["cut"] is not None else [])
        if w["end"] is not None:
            args += ["--dio-exit-at", w["end"]]
        restore = snapshots / w["warm"] if w["warm"] is not None else home
        running[key] = w, gem5([a.gem5, "-re", f"--outdir={work}", a.runner, *runner,
                                 "--restore", str(restore), *args, *argv], seg / f"{key}.log", nice=SEGMENT_NICE)
        progress.started(key, w["step"])

    def dispatch(batch):
        for key, (w, job) in list(running.items()):
            if job.poll() is None:
                continue
            if job.returncode:
                raise RuntimeError(f"detailed window {key} failed; see {seg / key}")
            work = seg / key
            if any(stat(b, "gemmini.modelFaults") for b in stats_blocks(work / "stats.txt")):
                raise RuntimeError(f"detailed window {key}: Gemmini model fault")
            # Before anything slices the donor: its dio_exit closing rows belong to its event file.
            append_exit_closing(work)
            lo, hi = measured_bounds(work, w)
            ticks[key] = hi - lo
            switched, exited = edges(work)
            begin = lo if switched is None else switched
            energy[key] = shard_energy(work, key, begin, begin, hi if exited is None else exited,
                                       w["cut"] is None, w["end"] is None)
            if (work / trace).is_file():
                npu_summary.reduce_trace(work / trace, (lo, hi))
            if w["warm"] is not None:
                shutil.rmtree(snapshots / w["warm"])
            del running[key]
            progress.ended(key)
        for w in batch:
            if len(running) == jobs:
                break
            if w["key"] not in ticks and w["key"] not in running:
                launch(w)
        waiting = [w["step"] for w in batch if w["key"] not in ticks and w["key"] not in running]
        progress.set(phase="segments", segments=len(batch), done=len(ticks), running=len(running), waiting=waiting,
                     jobs=jobs)

    fallback = None
    try:
        with stream.open() as published:
            while True:
                ended = producer.poll() is not None
                pos = published.tell()
                while line := published.readline():
                    if not line.endswith("\n"):
                        published.seek(pos)
                        break
                    rows.append(json.loads(line))
                    pos = published.tell()
                # Only later, distinct signatures of the same layer could become a
                # series. All prefill and first representatives are immediately eligible.
                if rows:
                    seen, ready = set(), []
                    for w in rows:
                        if w["key"] != w["source"]:
                            continue
                        if w["step"] == rows[0]["step"] or w["layer"] not in seen or w["end"] is None:
                            ready.append(w)
                        if w["step"] != rows[0]["step"]:
                            seen.add(w["layer"])
                    dispatch(ready)
                # How far the layer pass has read the program; the window list is complete once it ends.
                progress.set(pass_step=rows[-1]["step"] if rows else None, pass_ended=ended)
                if ended:
                    if producer.returncode == 4:
                        raise Unreconciled((seg / "pass.log").read_text().splitlines()[-1])
                    if producer.returncode or not rows or rows[-1]["end"] is not None:
                        raise RuntimeError(f"incomplete layer pass; see {seg / 'pass.log'}")
                    break
                time.sleep(0.2)
        series = list(candidates(rows))
        members = {w["key"] for group in series for w in group}
        mandatory = {w["source"] for w in rows if w["key"] not in members}
        while True:
            required = set(mandatory)
            for group in series:
                refine(group, 0, len(group) - 1, ticks, required)
            if required <= ticks.keys() and not running:
                break
            dispatch([w for w in rows if w["key"] in required])
            time.sleep(0.2)
        progress.set(phase="merge")
        reconstruct(out, rows, ticks)
        # The donors' own stats intervals; diollama-intervals.tsv maps them to the reconstructed windows.
        write_seg_energy(out / SEG_ENERGY, [energy[w["key"]] for w in rows if w["key"] in energy])
    except Unreconciled as problem:
        fallback = str(problem)
    finally:
        for job in [producer, *(p for _, p in running.values())]:
            if job.poll() is None:
                job.terminate()
                try:
                    job.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    job.kill()
                    job.wait()
        for child in snapshots.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
    if fallback:
        # No projection survives an unreconciled cut: the caller measures every layer, in its own segments.
        progress.windows.clear()
        (out / "sampling-status.json").write_text(json.dumps({"mode": "layer", "fallback": fallback, "estimated": False}))
        return None
    progress.set(phase="done", segments=len(ticks), done=len(ticks), running=0, wall_s=round(time.monotonic() - began))
    return 0
