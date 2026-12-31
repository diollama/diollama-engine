"""The original INT8 SE acceptance set, not the timing/calibration ABI."""

import os
import re
from pathlib import Path

from . import launch, model_contract, rocket_gate as gate

# Reviewed canonical --caches build (sorted sha256sum entries, basename only).
ELFS = "5a1bc483ec46d3e47739e0bc56310c6fc2405b4349be1359c1f93136819fad66"
# Five generated conv sources embed __FILE__ in assertion messages. This
# string is part of the reviewed ELF bytes, not a directory to read or mount.
REVIEWED_PREFIX = ("/Users/zerogod/aisa-lab/DynDNN/SoCmulator/.omo/evidence/"
                   "rocket-cpu-calibration/retries/16/722f383f-7817-4509-8d56-bf61107e428c/"
                   "stock-diagnostic/elf")

NAMES = frozenset("""
aligned conv conv_dw conv_dw_perf conv_first_layer conv_perf conv_rect
conv_with_kernel_dilation conv_with_pool gemmini_counter global_average
matmul matmul_os matmul_ws matrix_add mvin_mvout mvin_mvout_acc
mvin_mvout_acc_full mvin_mvout_acc_full_stride mvin_mvout_acc_stride
mvin_mvout_acc_zero_stride mvin_mvout_block_stride mvin_mvout_stride
mvin_mvout_zeros mvin_scale padded raw_hazard resadd resadd_stride
rocc_backpressure template tiled_matmul_cpu tiled_matmul_option tiled_matmul_os
tiled_matmul_ws tiled_matmul_ws_20_768 tiled_matmul_ws_768 tiled_matmul_ws_8_768
tiled_matmul_ws_At tiled_matmul_ws_Bt tiled_matmul_ws_full_C tiled_matmul_ws_low_D
tiled_matmul_ws_perf transpose
""".split())


def verify(name: str, folder: Path, log: str) -> int:
    codes = re.findall(rf"(?m)^{re.escape(name)} exit=(\d+)\b", log)
    gate.require(codes == ["0"] and log.rstrip().endswith("PASSED 1/1"), f"stock runner: {name}")
    config = gate.decode((folder / "config.json").read_bytes())
    system = gate.obj(config["system"])
    cpu = gate.single_cpu(system)
    npu = gate.obj(system["gemmini"])
    gate.require(config["full_system"] is False and cpu["type"] == "BaseMinorCPU"
                 and gate.obj(cpu["dcache"])["mshrs"] == 8
                 and not cpu.get("executeRocketMemory") and gate.obj(system["clk_domain"])["clock"] == [1000]
                 and system["mem_ranges"] == ["0:2147483648"]
                 and all(gate.obj(system["iocache"])[k] == 50 for k in ("tag_latency", "data_latency", "response_latency"))
                 and npu["precision"] == "int8" and npu["dataflow"] == "both"
                 and gate.obj(npu["dma"])["peer"] == "system.iocache.cpu_side"
                 and not any(npu.get(k) for k in ("dma_read", "dma_put", "put_directory")), "stock configuration")
    stats = (folder / "stats.txt").read_text()
    faults = re.findall(r"(?m)^system\.gemmini\.modelFaults\s+(\S+)", stats)
    gate.require(faults and all(float(x) == 0 for x in faults), "stock model faults")
    if name == "rocc_backpressure":
        stalls = re.findall(r"(?m)^system\.gemmini\.stalls\s+(\d+)", stats)
        gate.require(stalls and int(stalls[-1]) > 0, "backpressure not exercised")
    final = (folder / "simout.txt").read_text().rstrip().splitlines()[-1].strip()
    match = re.fullmatch(r"Exiting @ tick ([1-9]\d*) because exiting with last active thread context \(code 0\)", final)
    if not match:
        raise ValueError(f"stock exit: {name}")
    launch.ticks(stats, match[1])
    return int(match[1])


def run(root: Path, dest: Path, fast: Path) -> Path:
    from . import run_cpu as q

    dest.mkdir(parents=True)
    tests = q.C.parent
    elf = dest / "elf"
    source = root / "inputs/tests"
    q.run_command([*q.container(root, dest, [source]), "make", "-C", str(tests),
                   f"GEMMINI_TESTS={source}", f"OUT={elf}",
                   f"CC=riscv64-linux-gnu-gcc -ffile-prefix-map={elf}={REVIEWED_PREFIX}",
                   "LOCAL_TESTS=rocc_backpressure"],
                  dest / "build.log")
    names = {p.name for p in elf.iterdir() if p.is_file() and os.access(p, os.X_OK)}
    gate.require(names == NAMES, f"stock 43+1 coverage: {sorted(names ^ NAMES)}")
    images = {name: q.digest(elf / name) for name in sorted(names)}
    gate.require(gate.digest("".join(f"{h}  {k}\n" for k, h in images.items()).encode()) == ELFS,
                 "stock ELF inventory")
    records: list[gate.Row] = []
    binary = q.digest(fast)
    judge = gate.Judge(root)
    commit = q.source_commit()
    content = model_contract.model_id(root, commit)
    gate.require(content == judge.obj("freeze.json")["model_content_id"], "stock frozen inputs")
    for name in sorted(names):
        gate.require(q.digest(fast) == binary, "stock binary changed")
        command = ["bash", str(tests / "run-gem5.sh"), str(fast), str(elf), str(dest), "--caches", "--", name]
        script = 'cd "$(mktemp -d)"; test -z "$(ls -A)"; "$@"; test ! -e diollama_records.tsv'
        log = dest / f"{name}.log"
        q.run_command([*q.container(root, dest, []), "bash", "-ec", script, "guest", *command], log, limit="1h")
        path = dest / name
        tick = verify(name, path, log.read_text())
        ref = str(path.relative_to(root))
        args = [str(fast), "-re", f"--outdir={path}", str(tests / "../../configs/soc" / q.CONFIG.name),
                "--caches", str(elf / name)]
        identity: gate.Row = dict(argv=args, fast_sha256=binary, P_sha256=q.digest(q.CONFIG), elf_sha256=images[name])
        _ = launch.verify(judge, ref, identity, judge.obj(ref + "/config.json"), stock=command)
        launch.command(judge, ref, args, q.load(log.with_suffix(".command.json")), log.read_text(), outer=command)
        records.append(dict(test=name, tick=tick, argv=command, elf_sha256=q.digest(elf / name),
                            files={k: q.digest(path / k) for k in ("config.json", "stats.txt", "simout.txt", "simerr.txt")},
                            runner=q.digest(log.with_suffix(".command.json"))))
    index = dest / "results.json"
    gate.require(commit == q.source_commit() and content == model_contract.model_id(root, commit)
                 and binary == q.digest(fast), "stock inputs changed")
    q.save(index, dict(commit=commit, model_content_id=content, fast_sha256=binary, P_sha256=q.digest(q.CONFIG),
                       image=q.IMAGE, passed=len(records), rows=records))
    return index
