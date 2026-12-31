"""Verify a launch from its role and independent inputs, not the run's claims."""

import re
import shlex
from datetime import datetime
from pathlib import Path

from . import model_contract as model
from . import rocket_gate as gate
from . import ws_stream

CONFIG = model.ROOT / "configs/soc/riscv_gemmini_se.py"
SNAP = "measure/candidate/dev/snapshot"
GUEST = 'cd "$(mktemp -d)"; test -z "$(ls -A)"; "$@"; test ! -e diollama_records.tsv'
REGION = ("--debug-flags=Exec,MMU", "--debug-file=execution.log")
OBSERVED = ("config.json", "runner.log", "runner.command.json", "stats.txt", "simout.txt", "simerr.txt")


def command(j: gate.Judge, path: str, args: list[str], runner: gate.Row, log: str,
            *, outer: list[str] | None = None) -> None:
    """The Docker wrapper, guest argv and gem5's own echo must all agree."""
    directory = Path(args[2].removeprefix("--outdir="))
    actual = gate.strings(runner["argv"])
    script = ("export TZ=UTC; " if any(a.startswith("--dump-config=revisit-") for a in args) else "") + GUEST
    mounts = [model.ROOT]
    if not outer:
        mounts += [Path(a) for a in (args[0], args[-1]) if not Path(a).is_relative_to(model.ROOT)]
    expected = [str(j.origin / "bin/docker"), "run", "--rm", "--name", actual[4]]
    for mount in dict.fromkeys(mounts):
        expected.extend(["-v", f"{mount}:{mount}:ro"])
    target = directory.parent if outer else directory
    expected.extend(["-v", f"{target}:{target}", "-w", str(target), model.IMAGE, "bash", "-ec",
                     script, "guest", *(outer or args)])
    gate.require(actual == expected and re.fullmatch("diollama-llama-cpu-[0-9]+", actual[4])
                 and gate.integer(runner["exit"]) == 0 and runner["log_sha256"] == gate.digest(log.encode()),
                 f"runner invocation {path}")
    prefix = j.read(path + "/simout.txt").partition("info: Standard input is not a terminal")[0]
    gate.require(re.findall(r"(?m)^command line: (.*)$", prefix) == [shlex.join(args)],
                 f"gem5 command line {path}")


def verify(j: gate.Judge, path: str, run: gate.Row, config: gate.Row, *,
           observer: str = "", stock: list[str] | None = None) -> list[str]:
    _, _, group, mode, name = path.split("/")
    first = mode == "dram-first-v1"
    if first:
        mode = "bm"
    htif = mode == "bm" and group != "structure"
    role = "rtl" if htif else "se" if mode == "plain" else mode
    ws = group == "ws"
    aligned = group.startswith("align-")
    ref = path + ("/" + observer if observer else "")
    directory = j.path(ref) if j.candidate_dir else j.origin / ref
    snapshot = j.path(SNAP) if j.candidate_dir else j.origin / SNAP
    binary = snapshot / ("gem5.opt" if observer else "gem5.fast")
    runtime = j.obj(SNAP + "/inputs.json")
    if not stock and not first:
        gate.require(runtime["gem5.opt"] == run["opt_sha256"], "observer binary digest")
    for source in ("rocket_htif.py", "gemmini_options.py", "rocket_bootrom.hex", CONFIG.name):
        gate.require(j.hash(CONFIG.with_name(source)) == runtime[source] == j.hash(snapshot / source),
                     f"runtime source {source}")
    if stock:
        binary = model.ROOT / "gem5/build/RISCV/gem5.fast"
    gate.require(binary.is_file() and not binary.is_symlink() and
                 j.hash(binary) == runtime[binary.name] and
                 (observer or runtime["gem5.fast"] == run["fast_sha256"]), "observer or fast binary")
    gate.require(j.hash(CONFIG) == runtime[CONFIG.name] == run["P_sha256"], "configuration source")
    args = gate.strings(run["argv"])
    if stock:
        elf = directory.parent / "elf" / name
        expected = [str(binary), "-re", f"--outdir={directory}",
                    str(model.ROOT / "workloads/gemmini-tests/../../configs/soc" / CONFIG.name), "--caches", str(elf)]
    else:
        if first:
            elf = directory.parent / "images/rtl" / name
        else:
            root, inventory = model.guest_inventory(j.origin)
            elf = root / role / name
            gate.require(inventory[f"{role}/{name}"] == run["elf_sha256"], "unapproved ELF")
        expected = [str(binary), "-re", f"--outdir={directory}"]
        if observer == "observer":
            expected += [*ws_stream.FLAGS, str(CONFIG), *ws_stream.TRACE]
        else:
            if observer:
                expected.extend(REGION)
            expected += [args[3], str(CONFIG)]
        expected += ["--cpu", "minor", "--num-cores", "1", "--caches", "--clock", "1GHz",
                     "--mem-size", "2GiB", "--iocache-latency", "1"]
        if mode != "plain":
            expected.append("--rocket")
        if mode == "bm":
            expected.append("--bare-metal")
        if ws:
            expected += ["--gemmini-dataflow", "ws"]
        if aligned:
            pc = align_pc(args)
            info = region_proof(j, name)
            base = gate.integer(info[role])
            gate.require(base <= pc < base + gate.integer(info["length"]), "alignment outside the ROI")
            expected += ["--rocket-align", *map(hex, (pc, base, gate.integer(info["length"])))]
        if htif:
            expected.append("--calibration-htif")
            if first:
                expected.append("--calibration-memory-trace")
            expected += ["--calibration-tsi", str(elf)]
        expected.append(str(elf))
    gate.require(args[-1] == str(elf) and not elf.is_symlink() and j.hash(elf) == run["elf_sha256"],
                 f"launch ELF {name}")
    if not observer:
        gate.require(args == expected, f"candidate launch {path}")
    else:
        gate.require(gate.strings(j.obj(ref + "/runner.command.json")["argv"])[-len(expected):] == expected,
                     "observer executable or argv")
    if not stock:
        command(j, ref, expected, j.obj(ref + "/runner.command.json"), j.read(ref + "/runner.log"))
    if not stock:
        # Both runs of a pair stop once, before their own first counter.
        seen = re.findall(r"(?m)^DIOLLAMA aligned at (\S+) with \d+ L2 fills @ tick [1-9]\d*$", j.read(ref + "/simerr.txt"))
        gate.require(seen == ([hex(align_pc(args))] if aligned else []), f"alignment {ref}")
    system = gate.obj(config["system"])
    cpu = gate.single_cpu(system)
    npu = gate.obj(system["gemmini"])
    gate.require(npu["dataflow"] == ("ws" if ws else "both") and npu["precision"] == "int8",
                 "effective dataflow")
    gate.require(config["full_system"] is (mode == "bm") and cpu["type"] == "BaseMinorCPU"
                 and cpu["executeRocketMemory"] is (mode != "plain" and stock is None)
                 and gate.obj(system["clk_domain"])["clock"] == [1000]
                 and system["mem_ranges"] == (["2147483648:4294967296"] if mode == "bm" else ["0:2147483648"])
                 and all(gate.obj(system["iocache"])[k] == (50 if stock else 1)
                         for k in ("tag_latency", "response_latency", "data_latency")), "effective CPU/mode")
    if mode == "bm":
        gate.require(gate.obj(system["workload"])["bootloader"] == str(elf), "BM ELF")
        if htif:
            _ = gate.loader_devices(config)
    else:
        process, = gate.array(cpu["workload"])
        gate.require(gate.obj(process)["cmd"] == [str(elf)] and
                     gate.obj(process)["executable"] in ("", str(elf)), "SE ELF")
    if mode != "plain" and not stock:
        gate.require(gate.obj(cpu["dcache"])["mshrs"] == 1, "Rocket D-cache MSHRs")
        l2 = gate.obj(system["l2cache"])
        gate.require(l2["boot_rom"] is htif and l2["tsi_image"] == (str(elf) if htif else "") and
                     l2["tohost"] == (0x80001000 if htif else 0), "loader configuration")
    return expected


def align_pc(args: list[str]) -> int:
    return int(args[args.index("--rocket-align") + 1], 16)


def region_proof(j: gate.Judge, name: str) -> gate.Row:
    root, _ = model.guest_inventory(j.origin)
    proof = root.parent / "task-6/elf-proof/regions.json"
    receipt = gate.decode((j.origin / "task-26-rocket-cpu-calibration.json").read_bytes())
    gate.require(j.hash(proof) == receipt["regions_sha256"], "region proof")
    return gate.obj(gate.decode(proof.read_bytes())[name])


def start(text: str) -> datetime:
    stamp, = re.findall(r"(?m)^gem5 started (.*)$", text.partition("command line:")[0])
    return datetime.strptime(stamp, "%b %d %Y %H:%M:%S")


def ticks(stats: str, tick: str) -> None:
    for key in ("simTicks", "finalTick"):
        gate.require(re.findall(rf"(?m)^{key}\s+(\S+)", stats) == [tick], "gem5 ticks")


def observed_files(kind: str, htif: bool) -> tuple[str, ...]:
    raw = ("execution.log",) if kind == "diagnostic" else ("cpu.gz", "commands-trace.json")
    return tuple(f"{kind}/{f}" for f in (*OBSERVED, *raw, *(gate.HTIF_OUTPUTS if htif else ())))


def observe(j: gate.Judge, path: str, kind: str) -> None:
    run = j.obj(path + "/run.json")
    htif = run["mode"] == "htif"
    for file in observed_files(kind, htif):
        key = f"{path}/{file}"
        j.inputs[key] = j.hash(j.path(key))
    ref = f"{path}/{kind}"
    config = j.obj(ref + "/config.json")
    _ = verify(j, path, run, config, observer=kind)
    plain = j.obj(path + "/config.json")
    for doc in (plain, config):
        system = gate.obj(doc["system"])
        if not doc["full_system"]:
            process, = gate.array(gate.single_cpu(system)["workload"])
            cwd = gate.string(gate.obj(process).pop("cwd"))
            gate.require(re.fullmatch(r"/tmp/tmp\.\w+", cwd), "observer cwd")
    if kind == "observer":
        gate.obj(gate.obj(plain["system"])["gemmini"]).update(trace_file="commands-trace.json",
                                                              trace_dma_requests=True)
    gate.require(gate.encode(plain) == gate.encode(config), "observer config")
    marker = "info: Standard input is not a terminal, disabling listeners.\n"
    actual = j.read(ref + "/simout.txt")
    gate.require(start(actual) >= start(j.read(path + "/simout.txt")), "stale observer start")
    gate.require(marker in actual and actual.partition(marker)[2] ==
                 j.read(path + "/simout.txt").partition(marker)[2], "WS observer output or tick")
    stats = j.read(ref + "/stats.txt")
    tick = actual.splitlines()[-1].split()[3]
    ticks(stats, tick)
    gate.require(re.findall(r"(?m)^system\.gemmini\.modelFaults\s+(\S+)", stats) == ["0"], "observer stats")
    if htif:
        for file in gate.HTIF_OUTPUTS:
            gate.require(j.read(ref + "/" + file) == j.read(path + "/" + file), "observer HTIF")
    if kind == "diagnostic":
        from .cpu import region_check
        info = region_proof(j, gate.string(run["id"]))
        role = "rtl" if htif else gate.string(run["mode"])
        region = region_check.runtime(j.path(ref + "/execution.log"), gate.integer(info[role]),
                                      gate.integer(info["length"]), "bm" if htif else role)
        gate.require(region == j.obj(path + "/regions.json"), "region observer evidence")
        if "--rocket-align" in gate.strings(run["argv"]):
            pc = region_check.traced_counter(j.path(ref + "/execution.log"), gate.integer(info[role]),
                                             gate.integer(info["length"]))
            gate.require(align_pc(gate.strings(run["argv"])) == pc, "alignment is not at the ROI counter")
