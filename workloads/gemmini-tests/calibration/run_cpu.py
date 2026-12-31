# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# ─── How to run ───
# source "$E/env.sh"; q build && q regions && q gem5 smoke int bm
"""Collect Rocket calibration evidence. All host paths survive Docker mounts."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "calibration"

from . import rocket_gate as gate
from . import rtl_batch
from .compare import parse_output
from .cpu import region_check as regions
from .model_contract import IMAGE, model_id, working_changes
from . import launch, ws_stream
from .rtl.launch import environment, pinned
from .rtl_batch import Batch, check_exit, digest, fingerprint, reusable, seal, unchanged
from .rtl_output import split_console

C = Path(__file__).resolve().parent
W = C.parents[2]
CONFIG = W / "configs/soc/riscv_gemmini_se.py"
LEGACY: set[str] = gate.GEM | gate.HELD
MODES = ("rtl", "bm", "se")
BASE_FAST = "32051213f9dfdeabdc00b95b4ba1ca13ee3378ce35957efb0675de8fe7af4ca9"
QEMU = "acc052455aac55e5096f5478578ca178aa5363268ea4584ed344ce376779e5b4"
UNICORN = "a0b99458a82e268aee258205a40590411c3a9f28e42abf2942ce4e87b7d9ac65"


class Options(argparse.Namespace):
    root: Path = Path()
    action: str = ""
    keys: Sequence[str] = ()
    out: Path | None = None
    source: Path | None = None
    control: str | None = None
    runtime: list[str] | None = None
    trace: bool = False
    rebuild: bool = False
    clock: str = "1GHz"
    workers: int = 12
    wall_seconds: int = 43200


def load(path: Path) -> gate.Row:
    return gate.decode(path.read_bytes())


def receipt(root: Path, task: int) -> gate.Row:
    node = load(root / f"nodes/{task}.json")
    path = root / f"task-{task}-rocket-cpu-calibration.json"
    gate.require(node["receipt"] == str(path) and node["status"] == "PASS" and
                 digest(path) == node["sha256"], f"unverified node {task}")
    return load(path)


def save(path: Path, value: object) -> None:
    gate.preserve(path, json.dumps(value, sort_keys=True, indent=2) + "\n")


def git(*args: str) -> str:
    # -C alone does not override GIT_DIR or the rest of a caller's Git context.
    return subprocess.check_output(["/usr/bin/git", "-C", str(W), *args], text=True, timeout=30,
                                   env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}).strip()


def source_commit() -> str:
    root, head = git("rev-parse", "--show-toplevel", "HEAD^{commit}").splitlines()
    gate.require(Path(root).resolve(strict=True) == Path(__file__).resolve().parents[3],
                 "wrong calibration checkout")
    return head


def interpreter() -> Path:
    # A framework's bin/python is a trampoline that execs Python.app.
    app = Path(sys.base_prefix) / "Resources/Python.app/Contents/MacOS/Python"
    return (app if sys.platform == "darwin" and app.is_file() else Path(sys.executable)).resolve(strict=True)


def execute(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
    """Receive RTL evidence on a private pipe, never through a mutable sidecar."""
    started = time.monotonic()
    # The shell entry point is a mode label only. Feed the exact verified
    # supervisor bytes to isolated Python, without a PATH-resolved intermediary.
    source = Path(argv[-4]).with_name("launch.py").read_bytes()
    gate.require(gate.digest(source) == argv[-5], "changed RTL launcher")
    env = environment()
    inherited: list[int] = []
    with Path(argv[0]).open("rb") as binary:
        before = os.fstat(binary.fileno())
        gate.require(hashlib.file_digest(binary, "sha256").hexdigest() == argv[-6], "changed RTL interpreter")
        executable = str(pinned(binary.fileno(), inherited))
        with subprocess.Popen(argv, executable=executable, pass_fds=inherited, env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as supervisor:
            try:
                stdout, stderr = supervisor.communicate(source, timeout=limit)
                status = supervisor.returncode
            except subprocess.TimeoutExpired:
                supervisor.terminate()
                try:
                    stdout, stderr = supervisor.communicate(timeout=40)
                except subprocess.TimeoutExpired:
                    supervisor.kill()
                    stdout, stderr = supervisor.communicate()
                status = 124
        unchanged({Path(argv[0]): before})
    metadata = {"argv": argv, "executable": executable, "env": env, "limit": "4h", "wall_seconds": limit,
                "exit": status, "elapsed": time.monotonic()-started, "log_sha256": gate.digest(stderr)}
    command = json.dumps(metadata, sort_keys=True, indent=2) + "\n"
    with log.open("xb") as stream:
        _ = stream.write(stderr)
    gate.preserve(log.with_suffix(".command.json"), command)
    gate.require(status == 0, f"exit {status}: {log}")
    live = {"runner.log": stderr, "runner.command.json": command.encode()}
    capture = gate.decode(stdout)
    for name in ("rtl.log", "rtl.log.stdout", "rtl.log.stderr", "rtl.log.cwd", "rtl.log.streams.json"):
        live[name] = bytes.fromhex(gate.string(capture[name]))
    return live


def run_command(argv: list[str], log: Path, *, limit: str = "3h") -> None:
    started = time.monotonic()
    with log.open("xb") as stream:
        result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT,
                                env=dict(os.environ, DOCKER_JOB_LIMIT=limit), check=False)
    save(log.with_suffix(".command.json"), {"argv": argv, "limit": limit, "exit": result.returncode,
         "elapsed": time.monotonic()-started, "log_sha256": digest(log)})
    gate.require(result.returncode == 0, f"exit {result.returncode}: {log}")


def container(root: Path, target: Path, mounts: list[Path]) -> list[str]:
    wrapper = gate.evidence_root(root) / "bin/docker"
    gate.require(wrapper.is_file() and os.environ.get("REAL_DOCKER"), "source env.sh first")
    cmd = [str(wrapper), "run", "--rm", "--name", f"diollama-llama-cpu-{os.getpid()}"]
    for path in dict.fromkeys([W, *mounts]):
        cmd.extend(["-v", f"{path}:{path}:ro"])
    return [*cmd, "-v", f"{target}:{target}", "-w", str(target), IMAGE]


def build(root: Path, out: Path, source: Path) -> None:
    retry = out.parent.parent == root / "retries/6" and re.fullmatch("[0-9a-f-]{36}", out.parent.name)
    gate.require(not out.exists() and (out.parent == root or retry) and out.name in ("elf", "elf-rebuild"),
                 "fresh ELF directory required")
    gate.require(source == root / ("inputs/tests" if out.name == "elf" else "rtl-rebuild/tests"),
                 "unlocked test source")
    qemu = root / "task-6/tools/usr/bin/qemu-riscv64-static"
    gate.require(digest(qemu) == QEMU, "QEMU identity")
    out.mkdir()
    regions.prepare(out)
    cmd = container(root, out, [source, qemu])
    make = [*cmd, "make", "-j8", "-f", str(C / "cpu/Makefile"), f"C={C}", f"W={W}",
            f"T={C.parent}", f"TESTSRC={source}"]
    run_command([*make, "verify", f"QEMU={qemu}"], out / "verify.log")
    regions.generate(out)
    run_command([*make, "images"], out / "images.log")
    for mode in MODES:
        run_command([*cmd, "make", "-j8", "-C", str(C.parent), "-f", "Makefile", "-f", str(C / "cpu/legacy.mk"),
                 f"GEMMINI_INCLUDE={C.parent / 'include'}", f"GEMMINI_TESTS={source}",
                 f"OUT={out / mode}", "PRECISION=int8", "DATAFLOW=both", "QUIET_TILED=1",
                 "TESTS=" + " ".join(sorted(LEGACY - {"calib_micro"})), "LOCAL_TESTS=calib_micro",
                 f"RTL={int(mode == 'rtl')}", f"BAREMETAL={int(mode == 'bm')}"], out / f"{mode}.log")
    names = LEGACY | {row["id"] for row in regions.rows(C / "cpu/probes.tsv") + regions.rows(out / "manifest.tsv")}
    files = {f"{mode}/{name}": digest(out / mode / name) for mode in MODES for name in sorted(names)}
    save(out / "inventory.json", {"image": IMAGE, "files": files, "legacy": sorted(LEGACY),
         "vectors": regions.verify_vectors(out), "helpers": digest(out / "helpers.o"), "probes": digest(out / "probes.o")})


def guest(path: Path, mode: str, status: int) -> bytes:
    gate.require(status == 0, f"runner exit {status}")
    lines = (path / "simout.txt").read_bytes().splitlines(keepends=True)
    cause = gate.exit_cause(mode)
    gate.require(lines and re.fullmatch(rf"Exiting @ tick [1-9]\d* because {cause} \(code 0\)\n",
                                      lines[-1].decode()) and sum(x.startswith(b"Exiting @") for x in lines) == 1,
                 f"guest exit {path}")
    stats = (path / "stats.txt").read_text()
    faults = re.findall(r"(?m)^\S*modelFaults\s+(\S+)", stats)
    gate.require(set(faults) == {"0"} and "End Simulation Statistics" in stats, "stats/modelFaults")
    config = gate.decode((path / "config.json").read_bytes())
    system = gate.obj(config["system"])
    core, = gate.array(system["cpu"])
    gate.require(gate.obj(core)["type"] in ("BaseMinorCPU", "MinorCPU")
                 and config["full_system"] == (mode in ("bm", "htif")), "wrong guest mode")
    start = lines.index(b"info: Standard input is not a terminal, disabling listeners.\n")
    console = b"".join(lines[start+1:-1])
    if mode == "htif":
        gate.require(console == (path / "guest.bin").read_bytes(), "HTIF console mismatch")
        gate.check_htif((path / "htif.tsv").read_text(), console, int(lines[-1].split()[3]))
    return console


def counters(text: str, name: str, expected: str, repeated: bool) -> dict[str, int]:
    lines = [s for s in text.splitlines() if s.startswith(("COUNTERS", "RAW", "CALIB", "CHECK"))]
    gate.require(len(lines) == (4 if repeated else 3) and lines[-1] == f"CHECK {name} {expected}",
                 f"CHECK {name}")
    data: dict[str, int] = {}
    for index, n in enumerate((64, 128) if repeated else (64,)):
        pattern = rf"RAW {name} {n} (\d+) (\d+) (\d+)" if repeated else rf"COUNTERS {name} (\d+) (\d+)"
        match = re.fullmatch(pattern, lines[index])
        if not match:
            raise ValueError(f"missing counters {name}")
        start, stop = int(match[1]), int(match[2])
        gate.require(stop > start and (not repeated or int(match[3]) == stop-start), "raw duration")
        if not index:
            data.update(counter_start=start, counter_stop=stop, cycles=stop-start)
        else:
            data["cycles"] = stop-start-data["cycles"]
        if repeated:
            data.update({f"counter_start_{n}": start, f"counter_stop_{n}": stop, f"cycles_{n}": stop-start})
    gate.require(data["cycles"] > 0 and lines[-2] == f"CALIB {name} {data['cycles']}", "CALIB delta")
    return data


def record(judge: gate.Judge, path: Path, shared: gate.Row, identity: gate.Row, *,
           live: dict[str, bytes] | None = None) -> None:
    def persist(target: Path, value: gate.Row) -> None:
        data = json.dumps(value, sort_keys=True, indent=2) + "\n"
        if live is not None:
            live[str(target.relative_to(path))] = data.encode()
        gate.preserve(target, data)

    name = path.name
    if shared["mode"] == "rtl":
        # Offline conversion can read a file. Only a live capture can be sealed.
        raw = live["rtl.log.stdout"] if live is not None else (path / "rtl.log.stdout").read_bytes()
        console, host = split_console(raw)
        if live is not None:
            live.update({"stdout.txt": console, "rtl.log.host": host})
        _ = (path / "stdout.txt").write_bytes(console)
        _ = (path / "rtl.log.host").write_bytes(host)
        shared.update(rtl_stdout_sha256=gate.digest(raw), rtl_host_sha256=gate.digest(host))
    else:
        console = (path / "stdout.txt").read_bytes()
    text = console.decode()
    ref = path.relative_to(judge.root)
    shared["manifest_sha256"] = judge.manifests.get(name, gate.GATES)
    measurements: list[gate.Row] = []
    if name in judge.manifests:
        spec = judge.probes.get(name) or judge.kernels[name]
        metric = spec.get("metric", "cycles")
        values = counters(text, name, gate.string(identity["output_sha256"]), metric == "repeated")
        measurements.append(dict(group=spec.get("group", "kernel"), split=spec.get("split", "dev"),
                                 metric=metric, ordinal=0, **values, **{k: identity[k] for k in gate.IDENTITY}))
    else:
        parsed = parse_output(text)
        keys = [(name, k, i) for k, seq in parsed.items() for i in range(len(seq))]
        gate.require(keys == [k for k in judge.gates if k[0] == name], f"legacy coverage {name}")
        for _, metric, ordinal in keys:
            fields = (*gate.IDENTITY, "counter_start", "counter_stop")
            gate.require(parsed[metric][ordinal] > 0, "legacy cycles")
            measurements.append(dict(group="gemmini", split="held" if name in gate.HELD else "dev",
                                     metric=metric, ordinal=ordinal, cycles=parsed[metric][ordinal],
                                     **dict.fromkeys(fields), null_reasons=dict.fromkeys(fields, "legacy delta")))
    refs: list[str] = []
    for row in measurements:
        parent = ref if len(measurements) == 1 else ref / "rows" / name / gate.string(row["metric"]) / str(row["ordinal"])
        refs.append(str(parent / "record.json"))
        row["null_reasons"] = gate.obj(shared.get("null_reasons", {})) | gate.obj(row.get("null_reasons", {}))
        persist(judge.root / refs[-1], shared | row | {"test": name, "run_ref": str(ref / "run.json")})
    persist(path / "run.json", shared | {"id": name, "functional": True, "rows": refs,
                                        "stdout_sha256": gate.digest(console)})


def fast_binary(root: Path, name: str) -> Path:
    local = W / "gem5/build/RISCV/gem5.fast"
    if name not in ("old", "smoke", "repeat") and local.is_file():
        return local
    initial = receipt(root, 1)
    gate.require(git("-C", "gem5", "rev-parse", "HEAD") == initial["gem5"]
                 and not git("-C", "gem5", "status", "--porcelain")
                 and not git("diff", gate.string(initial["head"]), "--", "simulator"),
                 "source changed: matching fast required")
    baseline = Path(gate.string(gate.obj(initial["paths"])["G"]))
    fast = baseline / "build/RISCV/gem5.fast"
    gate.require(digest(fast) == BASE_FAST, "stale baseline binary")
    return fast


def snapshot(folder: Path, fast: Path, config: Path, *, htif: bool = False, opt: Path | None = None) -> None:
    """Immutable replay inputs. Keep the config's local import alongside it."""
    folder.mkdir(parents=True)
    hashes: dict[str, str] = {}
    sources = [fast, config, config.with_name("gemmini_options.py")]
    if opt:
        sources.append(opt)
    if htif:
        sources.extend(config.with_name(name) for name in ("rocket_htif.py", "rocket_bootrom.hex"))
    for source in sources:
        target = folder / source.name
        hashes[source.name] = digest(source)
        _ = shutil.copy2(source, target)
        gate.require(digest(target) == hashes[source.name], "changed during snapshot")
    save(folder / "inputs.json", hashes)


def simulate(root: Path, path: Path, argv: list[str]) -> None:
    path.mkdir(parents=True)
    mounts = [Path(a) for a in (argv[0], argv[-1]) if not Path(a).is_relative_to(W)]
    if "--calibration-tsi" in argv:
        mounts.append(Path(argv[argv.index("--calibration-tsi") + 1]))
    config = next(Path(a) for a in argv if a.endswith(".py"))
    if not config.is_relative_to(W):
        mounts.append(config.parent)
    cmd = container(root, path, mounts)
    script = 'cd "$(mktemp -d)"; test -z "$(ls -A)"; "$@"; test ! -e diollama_records.tsv'
    if any(arg.startswith("--dump-config=revisit-") for arg in argv):
        script = "export TZ=UTC; " + script
    run_command([*cmd, "bash", "-ec", script, "guest", *argv], path / "runner.log", limit="4h")


def configs(root: Path, name: str, out: Path) -> Path:
    gate.require(name in ("old", "candidate", "smoke"), "config name")
    fast = fast_binary(root, name)
    elf = out / "se/add_dep"
    base = (out.parent if name == "smoke" else root) / "measure" / name / "configs"
    results: gate.Row = {}
    for case, model in (("direct", ["minor", "--rocket"]), ("switch", ["atomic", "--switch-to", "minor", "--rocket"]),
                        ("plain", ["minor"]), ("o3", ["o3"])):
        path = base / case
        argv = [str(fast), "-re", f"--outdir={path}", str(CONFIG), "--cpu", *model, "--num-cores", "1",
                "--caches", "--clock", "1GHz", "--mem-size", "2GiB", "--iocache-latency", "1",
                "--validate-only", str(elf)]
        simulate(root, path, argv)
        gate.require((path / "simout.txt").read_text().splitlines()[-1] == "DIOLLAMA_VALIDATE_OK", case)
        system = gate.obj(load(path / "config.json")["system"])
        core, = map(gate.obj, gate.array(system["switch_cpus" if case == "switch" else "cpu"]))
        gate.require(("O3" if case == "o3" else "Minor") in gate.string(core["type"]), f"wrong core: {case}")
        if "--rocket" in model:
            gate.require(core["executeIssueLimit"] == 1, "Rocket width")
        results[case] = {"argv": argv, "fast_sha256": digest(fast), "elf_sha256": digest(elf),
                         "config_sha256": digest(path / "config.json")}
    save(base / "index.json", results)
    return base / "index.json"


def selection(judge: gate.Judge, group: str, mode: str) -> set[str]:
    if group == "stock":
        from .stock import NAMES
        gate.require(mode == "se", "stock is SE only")
        return set(NAMES)
    if group == "structure":
        gate.require(mode == "bm", "structure requires original BM")
        return judge.dev
    groups: dict[str, set[str]] = {"all": LEGACY | set(judge.manifests), "probes": set(judge.probes),
              "dev": judge.dev, "control": judge.control, "train": judge.train,
              "gem-train": gate.GEM, "ws-control": gate.WS, "ws": gate.WS,
              "align-train": judge.train, "align-held": judge.held,
              "held": judge.held | (gate.HELD if mode == "bm" else set())}
    if group in groups:
        return groups[group]
    tests = {k for k, r in judge.probes.items() if r["group"] == group}
    gate.require(tests, "unknown group")
    return tests


def tsi_image(out: Path, inventory: gate.Row, test: str, mode: str, name: str) -> Path | None:
    """Only prospective Rocket BM builds replay the paired RTL ELF."""
    if mode != "bm" or not (name == "candidate" or
                            (name.startswith("step-") and name[5:].isdigit() and int(name[5:]) >= 10)):
        return None
    image = out / "rtl" / test
    gate.require(digest(image) == inventory[f"rtl/{test}"], "changed TSI ELF")
    return image


def stale_packet(root: Path) -> Path:
    """Replay an isolated capture with one stale target PC, not a bad launch."""
    source = root / "measure/step-15"
    replica = root / "task-15/controls/stale-packet/injected/measure/step-15"
    trace = Path("front/bm/jump/trace.jsonl")
    lines = (source / trace).read_text().splitlines(keepends=True)
    pcs = {gate.integer(gate.decode(line)["pc"]) for line in lines}
    for i, line in enumerate(lines[1:], 1):
        old, current = gate.decode(lines[i-1]), gate.decode(line)
        sequential = gate.integer(old["pc"]) + 4
        if (old["window"] == current["window"] and sequential not in pcs and
                current["pc_ordinal"] == 0 and int(gate.string(old["instruction"]), 16) & 127 == 111):
            current["pc"] = sequential
            lines[i] = gate.encode(current) + "\n"
            break
    else:
        raise ValueError("no adjacent packets")

    def exclude(folder: str, _: list[str]) -> set[str]:
        return {trace.name} if Path(folder) == (source / trace).parent else set()

    _ = shutil.copytree(source, replica, ignore=exclude)
    gate.preserve(replica / trace, "".join(lines))
    return replica / trace


def collect(root: Path, args: Options, out: Path, proof: Path) -> Path:
    deadline = time.monotonic() + args.wall_seconds
    replica = root
    config = CONFIG
    if args.control == "stale-packet":
        gate.require(args.action == "step" and args.keys == ["15", "front"], "control scope")
        return stale_packet(root)
    if args.control == "no-freeze":
        gate.require(args.action == "gem5" and args.keys == ["candidate", "held", "bm"], "control scope")
        replica = root / "task-19/controls/no-freeze/absent"
        replica.mkdir(parents=True)
        _ = shutil.copytree(root / "inputs", replica / "inputs")
        gate.require(not (replica / "freeze.json").exists(), "replica contains freeze")
    elif args.control:
        gate.require(args.action == "step" and args.control in gate.STEP_CONTROLS and
                     args.keys[0] == str(9 + gate.STEP_CONTROLS.index(args.control)), "control scope")
        replica = root / f"task-{args.keys[0]}/controls" / args.control / "configuration"
        config = replica / "configs/soc" / CONFIG.name
        gate.require(digest(config) != digest(CONFIG), "separate configuration required")
        if int(args.keys[0]) < 11:
            for item in ("inputs", "judged", "measure"):
                _ = shutil.copytree(root / item, replica / item)
        # Later controls replay earlier ledgers. Copy only referenced
        # evidence, never the retry tree (which can contain this replica).
        source = gate.Judge(root)
        for ledger in (root / "judged").glob("step-*/carry-forward.tsv") if int(args.keys[0]) < 11 else ():
            for entry in gate.table(ledger.read_text(), gate.CARRY):
                ref = entry["evidence"]
                if ref.startswith("retries/") and not (replica / ref).exists():
                    original = source.path(ref)
                    target = replica / original.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    _ = shutil.copy2(original, target)
    parent_root = root if args.control in gate.STEP_CONTROLS[2:] else None
    judge = gate.Judge(replica, control_parent=parent_root)
    judge.origin = gate.evidence_root(root)
    judge.manifests_cpu()
    identities = load(proof / "regions.json")
    if args.action == "rtl":
        group, = args.keys
        name, mode = ("rtl-rebuild" if args.rebuild else "rtl"), "rtl"
        gate.require(group in ("all", "probes"), "RTL group")
    elif args.action == "step":
        number, group = args.keys
        gate.require(number in map(str, gate.STEPS), "invalid step number")
        step = int(number) if args.control else gate.step_number(root, int(number))
        gate.require(gate.STEPS.get(step) == group, "step")
        name, mode = f"step-{step}", "bm"
    elif args.action == "version":
        name, _ = args.keys
        gate.require(name in gate.VERSIONS and not args.control, "unknown probe version")
        group, mode = "probes", "rtl"
    else:
        gate.require(args.action == "gem5", "unknown command")
        name, group, mode = args.keys
        gate.require(mode in ("bm", "se", "plain") and group != "all", "mode/group")
    gate.require(re.fullmatch(r"[a-zA-Z0-9_-]+", name), "collection name")
    tests = selection(judge, group, mode)
    gate.require(group != "structure" or name == "candidate", "structure is a candidate-only role")
    inventory = gate.obj(load(out / "inventory.json")["files"])
    if args.action == "step":
        # Detect losses outside the structure under repair, including train.
        tests = judge.dev
    frozen = None
    if mode != "rtl" and tests & (judge.held | gate.HELD):
        gate.require(name == "candidate" and mode != "plain", "held mode")
        frozen = judge.frozen()
        _ = judge.prior("parity-train")
        _ = judge.prior("gemmini")
    if name in ("smoke", "repeat") and out.parent != root:
        judge.root = out.parent
    folder = judge.root / "measure" / name / group / mode
    commit = source_commit()
    content = ""
    if name == "candidate":
        gate.require(not working_changes(commit), "uncommitted candidate model")
        content = model_id(root, commit)
        if group not in ("dev", "structure") and frozen is None:
            frozen = judge.frozen()
    if mode == "rtl":
        batch = Batch(folder, args.workers, deadline)
        rtl = gate.strings(gate.obj(receipt(root, 2)["clean-rtl"])["roots"])[int(args.rebuild)]
        script = C / "rtl" / ("trace.sh" if args.trace else "run.sh")
        metadata = [out / "inventory.json", proof / "regions.json", root / "nodes/2.json",
                    root / "task-2-rocket-cpu-calibration.json"]
        # The initializer changes I$ residency. Only the separate RTL proof
        # collection may use it, never a timing run or its paired TSI image.
        rtl_root = out / "rtl"
        checksums = inventory
        probes: dict[str, gate.Row] = {}
        if args.action == "version":
            from .cpu import predictor_version
            version = Path(args.keys[1]).resolve(strict=True)
            _ = predictor_version.publish(root, version)
            metadata.append(judge.path(f"measure/{name}/manifest.json"))
            probes = judge.version_manifest(name)
            tests = set(probes)
            rtl_root = version / "elf/rtl"
            checksums = {f"rtl/{t}": gate.obj(gate.obj(r["images"])["rtl"])["sha256"]
                         for t, r in probes.items()}

        python = interpreter()
        preflight = {p: p.lstat() for p in [python, *metadata, *(judge.path(ref) for ref in judge.inputs)]}
        preflight.update({rtl_root / t: (rtl_root / t).lstat() for t in tests})
        # Whole documents guard this collection, not reuse across collections.
        documents = {p: digest(p) for p in metadata}

        def inputs(*, initial: bool = False) -> dict[str, str]:
            hashes = fingerprint(script, Path(rtl), preflight if initial else {})
            hashes["python_sha256"] = digest(python)
            gate.require(all(digest(p) == sha for p, sha in documents.items()), "changed RTL metadata")
            gate.require(all(digest(judge.path(ref)) == sha for ref, sha in judge.inputs.items()),
                         "changed RTL manifest")
            unchanged(preflight)
            return hashes

        baseline = inputs(initial=True)
        observations: dict[str, dict[Path, os.stat_result]] = {name: {} for name in tests}
        gate.require(load(metadata[1]) == identities and load(metadata[0])["files"] == inventory,
                     "changed RTL metadata")

        def verify_collection() -> None:
            gate.require(inputs() == baseline and source_commit() == commit, "changed RTL build")
            for name in tests:
                elf, expected = rtl_root / name, checksums[f"rtl/{name}"]
                gate.require(digest(elf) == expected, f"changed RTL ELF {name}")
            # A mapped write can change bytes without changing inode or ctime
            # while another worker finishes. Recheck every seal under the lock.
            for name, stamps in observations.items():
                path = folder / name
                try:
                    unchanged(stamps)
                    marker = load(path / "complete.json")
                    _ = rtl_batch.verify_files(path, gate.obj(marker["inputs"]), gate.obj(marker["identity"]), marker, {})
                    unchanged(stamps)
                except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError) as exc:
                    rtl_batch.archive(path, folder.parent)
                    raise ValueError(f"RTL publication rejected {name}: {exc}") from exc

        def run(test: str) -> str:
            _ = batch.remaining()
            path = folder / test
            elf, expected = rtl_root / test, checksums[f"rtl/{test}"]
            checksum = digest(elf)
            gate.require(checksum == expected, "changed ELF")
            build_hashes = inputs()
            gate.require(build_hashes == baseline, "changed RTL build before job")
            argv = [str(python), "-I", "-S", "-", baseline["python_sha256"], baseline["launcher_sha256"], str(script), rtl,
                    str(elf), str(path / "rtl.log")]
            identity = gate.obj(identities.get(test, {}))
            if args.action == "version":
                identity = dict(identity, roi_sha256=probes[test]["roi_sha256"])
            job_metadata = {f"rtl/{test}": expected, "region": identity}
            shared: gate.Row = {"schema": 1, "mode": "rtl", "clock_hz": 10**9, "commit": commit, "argv": argv,
                                "fast_sha256": None, "config_sha256": None, "elf_sha256": checksum, "exit": 0,
                                "metadata_sha256": gate.digest(gate.encode(job_metadata).encode()),
                                **build_hashes, "manifest_sha256": judge.manifests.get(test, gate.GATES),
                                "null_reasons": {"config_sha256": "RTL", "fast_sha256": "RTL"}}
            stamps = observations[test]
            sealed = reusable(path, shared, identity, stamps)
            if sealed is None:
                path.mkdir()
                gate.require(inputs() == build_hashes and digest(elf) == checksum, "changed RTL inputs before launch")
                live = execute(argv, path / "runner.log", limit=batch.remaining())
                gate.require(live, "missing RTL supervisor capture")
                check_exit(live, shared)
                gate.require(inputs() == build_hashes and digest(elf) == checksum, "changed RTL inputs after launch")
                record(judge, path, shared.copy(), identity, live=live)
                sealed = seal(path, shared, identity, live, stamps)
            return sealed

        return batch.collect(tests, run, before_publish=verify_collection)
    gate.require(not folder.exists(), "collection already exists")
    base = str(folder.relative_to(judge.root))
    gate.require(name != "candidate" or base in gate.PARENTS, "unbound candidate collection")
    chain = None
    if base in gate.PARENTS:
        if replica != root and parent_root is None:
            # Preserve the original receipt paths in a configuration control.
            source = gate.Judge(root)
            _ = source.batch_parent(base)
            for ref in source.inputs:
                if not ref.startswith("@/") and not judge.path(ref).exists():
                    target = judge.path(ref)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    _ = shutil.copy2(source.path(ref), target)
        if args.action == "step":
            _ = judge.seal_chain(int(name.removeprefix("step-")))
        parent, completed = judge.batch_parent(base)
        gate.require(time.time_ns() > completed, "predecessor not complete")
        chain = gate.Revisit(parent, base)
    fast = fast_binary(root, name)
    binary = digest(fast)
    opt = W / "gem5/build/RISCV/gem5.opt"
    pins: gate.Row = {}
    if name == "candidate":
        snap = root / launch.SNAP
        if group == "dev":
            opt = W / "gem5/build/RISCV_OPT/gem5.opt"
            snapshot(snap, fast, config, htif=True, opt=opt)
        fast, opt = snap / "gem5.fast", snap / "gem5.opt"
        pins = load(snap / "inputs.json")
        for source in (fast, opt, config, config.with_name("rocket_htif.py"), config.with_name("gemmini_options.py")):
            gate.require(digest(source) == pins[source.name], "changed candidate runtime")
        gate.require(binary == pins["gem5.fast"], "candidate fast differs from snapshot")
    if args.action != "step" and tests & set(judge.kernels) and mode in ("bm", "se"):
        gate.require(opt.is_file(), "Exec/MMU diagnostic gem5.opt required")
    if frozen:
        if group in ("held", "align-held"):
            _ = receipt(root, 17)
            _ = receipt(root, 18)
        gate.require(binary == frozen["fast_sha256"] and content == frozen["model_content_id"]
                     and gate.obj(frozen["model"])["P_sha256"] == digest(CONFIG)
                     and git("-C", "gem5", "rev-parse", "HEAD") == gate.obj(frozen["model"])["gitlink"]
                     and args.clock == "1GHz", "freeze mismatch")
    htif = gate.uses_htif(name, mode, group)
    runtime = "htif" if htif else mode
    previous = None
    if mode == "bm" and (args.action == "step" or (name, group) == ("old", "dev")):
        if args.action == "step":
            prior = gate.predecessor(int(name.removeprefix("step-")))
            _ = judge.prior("baseline" if prior == 8 else f"step-{prior}")
            previous = judge.path("measure/" + ("old" if prior == 8 else f"step-{prior}") + "/snapshot")
            for file, expected in load(previous / "inputs.json").items():
                gate.require(digest(previous / file) == expected, f"stale snapshot: {file}")
        snapshot(folder.parents[1] / "snapshot", fast, config, htif=htif)
    for test in sorted(tests):
        path = folder / test
        image_mode = "rtl" if htif else "se" if mode == "plain" else mode
        elf, expected = out / image_mode / test, inventory[f"{image_mode}/{test}"]
        checksum = digest(elf)
        gate.require(checksum == expected, "changed ELF")
        shared: gate.Row = {"schema": 1, "mode": runtime, "clock_hz": 10**9 if args.clock == "1GHz" else 500000000,
                            "commit": commit, "fast_sha256": binary, "elf_sha256": checksum, "exit": 0}
        if content:
            shared["model_content_id"] = content
            shared["opt_sha256"] = pins["gem5.opt"]
        gate.require(digest(fast) == binary, "changed fast")
        argv = [str(fast), "-re", f"--outdir={path}", str(config), "--cpu", "minor",
                "--num-cores", "1", "--caches", "--clock", args.clock, "--mem-size", "2GiB",
                "--iocache-latency", "1"]
        if mode != "plain":
            argv.append("--rocket")
        if mode == "bm":
            argv.append("--bare-metal")
        if group == "ws":
            argv.extend(["--gemmini-dataflow", "ws"])
        if group.startswith("align-"):
            info = gate.obj(identities[test])
            start, length = gate.integer(info[image_mode]), gate.integer(info["length"])
            argv.extend(["--rocket-align", *map(hex, (regions.first_counter(elf, start, length), start, length))])
        image = None if base == gate.STRUCTURE else tsi_image(out, inventory, test, mode, name)
        tsi_args = ["--calibration-tsi", str(image)] if image else []
        if image:
            shared["tsi_sha256"] = inventory[f"rtl/{test}"]
        if previous:
            before = folder.parent / "before" / test
            # The step-9 snapshot predates the TSI loader.
            prior_tsi = [] if name == "step-10" else tsi_args
            prior_htif = gate.uses_htif(previous.parent.name, mode)
            prior_elf = elf if prior_htif else out / "bm" / test
            gate.require(digest(prior_elf) == inventory[f"{'rtl' if prior_htif else 'bm'}/{test}"],
                         "changed prior ELF")
            if prior_htif:
                prior_tsi = ["--calibration-htif", *prior_tsi]
            prior_argv = [str(previous / "gem5.fast"), "-re", f"--outdir={before}",
                          str(previous / CONFIG.name), *argv[4:], *prior_tsi, str(prior_elf)]
            simulate(root, before, prior_argv)
            prior_raw = guest(before, "htif" if prior_htif else mode, 0)
            if test in identities:
                _ = counters(prior_raw.decode(), test, gate.string(gate.obj(identities[test])["output_sha256"]),
                             test in judge.probes and judge.probes[test]["metric"] == "repeated")
            _ = (before / "stdout.txt").write_bytes(prior_raw)
        if htif:
            gate.require(elf == image and checksum == judge.obj(
                f"measure/rtl/all/rtl/{test}/run.json")["elf_sha256"], "wrong frozen RTL ELF")
            shared.update(rom_sha256=gate.digest(bytes.fromhex(config.with_name("rocket_bootrom.hex").read_text())),
                          htif_sha256=digest(config.with_name("rocket_htif.py")), poll_ticks=290000)
            argv.append("--calibration-htif")
        argv.extend([*tsi_args, str(elf)])
        if chain:
            start = time.time_ns()
            shared.update(started_ns=start, P_sha256=digest(config))
            shared[chain.field] = chain.parent
            dump = chain.dump(test, start, shared)
            # gem5 echoes this argument in simout before running the guest.
            argv.insert(3, f"--dump-config={dump}")
        simulate(root, path, argv)
        if image:
            gate.require(digest(image) == shared["tsi_sha256"], "changed TSI ELF during run")
        raw = guest(path, runtime, 0)
        if htif:
            shared.update(transcript_sha256=digest(path / "htif.tsv"), stats_sha256=digest(path / "stats.txt"))
        _ = (path / "stdout.txt").write_bytes(raw)
        shared.update(config_sha256=digest(path / "config.json"), P_sha256=digest(config))
        shared["argv"] = argv
        record(judge, path, shared, gate.obj(identities.get(test, {})))
        if test in gate.WS and ws_stream.collect_stream(base):
            observer = path / "observer"
            replay = [str(opt), "-re", f"--outdir={observer}", *ws_stream.FLAGS,
                      str(config), *ws_stream.TRACE, *argv[5:]]
            simulate(root, observer, replay)
            gate.require(guest(observer, runtime, 0) == raw and
                         (observer / "simout.txt").read_bytes().splitlines()[-1] ==
                         (path / "simout.txt").read_bytes().splitlines()[-1], "WS observer differs")
            if htif:
                gate.require(digest(observer / "htif.tsv") == shared["transcript_sha256"], "WS HTIF differs")
            save(path / "commands.json", ws_stream.reduce_stream(
                observer, raw.decode(), (observer / "stats.txt").read_text(), measured=(path / "stats.txt").read_text()))
        # Step train measurements are BM timing checks, not SE/BM parity.
        if args.action != "step" and test in judge.kernels and mode in ("bm", "se"):
            diag = path / "diagnostic"
            replay = [str(opt), "-re", f"--outdir={diag}", "--debug-flags=Exec,MMU",
                      "--debug-file=execution.log", *argv[3:]]
            simulate(root, diag, replay)
            gate.require(guest(diag, runtime, 0) == (path / "stdout.txt").read_bytes(), "diagnostic replay differs")
            info = gate.obj(identities[test])
            save(path / "regions.json", regions.runtime(diag / "execution.log", gate.integer(info[image_mode]),
                                                       gate.integer(info["length"]), mode))
        if chain:
            capture(chain, path)
    collect_first_touch(judge.root, base, tests, fast, config, chain, commit)
    if content:
        gate.require(digest(opt) == pins["gem5.opt"] and digest(fast) == binary, "changed runtime binary")
        gate.require(source_commit() == commit and not working_changes(commit) and model_id(root, commit) == content,
                     "model changed during collection")
    result = folder.parent / f"{mode}.json"
    if chain:
        save(result, chain.manifest())
    else:
        save(result, {t: digest(folder / t / "run.json") for t in sorted(tests)})
    return result


def collect_first_touch(root: Path, base: str, tests: set[str], fast: Path, config: Path,
                        chain: gate.Revisit | None, commit: str) -> None:
    """Extend only the two HTIF development batches, after the last original run."""
    if base not in (gate.REVISIT_BASE, gate.CANDIDATE):
        return
    from .cpu import dram_first
    gate.require(all(t in tests for t, _, _ in gate.COLD), "missing cold measurements")
    if chain is None or chain.base != base:
        raise ValueError("unbound first-touch batch")
    dram_first.collect(root, (root / base).parent / dram_first.VERSION, fast, config, chain, commit)


def capture(chain: gate.Revisit, path: Path) -> None:
    run = load(path / "run.json")
    start = gate.integer(run["started_ns"], 1)
    dump = chain.dump(path.name, start, run)
    files = [*gate.REVISIT_OUTPUTS, dump]
    if run["mode"] == "htif":
        files.extend(gate.HTIF_OUTPUTS)
    if chain.base.startswith("measure/candidate/") and (path / "regions.json").is_file():
        files.append("regions.json")
        files.extend(launch.observed_files("diagnostic", run["mode"] == "htif"))
    if path.name in gate.WS and ws_stream.collect_stream(chain.base):
        files.extend((*launch.observed_files("observer", run["mode"] == "htif"), "commands.json"))
    files.extend(str(p.relative_to(path)) for p in path.rglob("record.json"))
    chain.append(path.name, start, {file: digest(path / file) for file in files})


def replay(root: Path, out: Path, proof: Path) -> None:
    tools = proof.parent / "tools"
    uc = tools / "unicorn"
    if not uc.exists():
        run_command(["uv", "pip", "install", "--only-binary", ":all:", "--no-deps",
                 "--target", str(tools), "--python-platform", "aarch64-manylinux_2_28",
                 "unicorn==2.1.4"], proof / "tools.log")
    gate.require(digest(uc / "lib/libunicorn.so.2") == UNICORN, "Unicorn library identity")
    gate.preserve(proof / "legacy.cc", regions.LEGACY_RUNNER)
    for name in sorted(LEGACY):
        for mode in MODES:
            gate.preserve(proof / mode / f"{name}.layout", regions.layout(proof / mode / f"{name}.headers"))
    run_command([*container(root, proof, [out, uc]), "make", "-f", str(C / "cpu/Makefile"),
             f"W={W}", f"C={C}", f"UC={uc}", f"ELF={out}", "LEGACY=" + " ".join(sorted(LEGACY)),
             "replay"], proof / "replay.log")


def dispatch(root: Path, args: Options) -> Path:
    if args.action == "gem5" and "stock" in args.keys:
        from . import stock
        gate.require(args.keys == ["final", "stock", "se"] and not any(
            (args.source, args.out, args.control, args.runtime, args.trace, args.rebuild, os.environ.get("RCC_RETRY")))
            and args.clock == "1GHz", "final stock SE only")
        judge = gate.Judge(root)
        frozen = judge.frozen()
        binary = fast_binary(root, "final")
        gate.require(frozen["fast_sha256"] == digest(binary) and
                     gate.obj(frozen["model"])["P_sha256"] == digest(CONFIG), "stock freeze mismatch")
        return stock.run(root, root / "measure/final/stock/se", binary)
    inputs = gate.evidence_root(root)
    if inputs != root:
        gate.require(args.action == "step" and args.keys == ["11", "int"] and
                     (inputs / "nodes/10.json").is_file(), "invalid step retry")
    default = root / "elf"
    rebuild = root / "elf-rebuild"
    adopted = None
    if attempt := os.environ.get("RCC_RETRY"):
        gate.require(re.fullmatch("[0-9a-f-]{36}", attempt), "invalid retry")
        gate.require(args.action in ("build", "regions") or (args.action == "configs" and args.keys == ["smoke"]) or (
            args.action == "gem5" and args.keys in (["smoke", "int", "bm"], ["repeat", "int", "bm"])),
            "retry is restricted to build and smoke checks")
        default = root / "retries/6" / attempt / "elf"
        gate.require(args.out is None and not args.rebuild, "conflicting retry output")
    elif (inputs / "nodes/6.json").exists():
        adopted = receipt(inputs, 6)
        # A verified replacement pair supersedes both original build paths.
        # Never mix a fresh primary with the archived, path-dependent rebuild.
        if (inputs / "nodes/26.json").exists():
            pair = receipt(inputs, 26)
            gate.require(pair["previous_inventory_sha256"] == adopted["inventory_sha256"], "stale ELF parent")
            second = gate.obj(pair["rebuild"])
            gate.require(second["inventory_sha256"] == pair["inventory_sha256"], "independent ELF mismatch")
            rebuild = Path(gate.string(second["elf_root"]))
            adopted = second if args.rebuild else pair
        default = Path(gate.string(adopted["elf_root"]))
        gate.require(digest(default / "inventory.json") == adopted["inventory_sha256"], "stale inventory")
    selected = rebuild if args.rebuild else default
    out = args.out or selected
    gate.require(out.resolve() == out and out.is_relative_to(inputs), "outside evidence directory")
    gate.require(not args.control or args.action in ("step", "gem5"), "invalid control")
    gate.require(args.clock == "1GHz" or (args.action == "gem5" and args.keys == ["old", "gem-train", "bm"]),
                 "clock scope")
    gate.require(not args.rebuild or args.action == "rtl", "rebuild scope")
    gate.require(not args.trace or (args.action == "rtl" and args.keys == ["probes"]), "trace scope")
    if adopted and args.action != "build":
        gate.require(out == selected, "unadopted ELF")
    if args.action == "build":
        for task in (1, 3, 4):
            _ = receipt(root, task)
        build(root, out, args.source or root / "inputs/tests")
        if out.name != "elf-rebuild":
            return out / "inventory.json"
    index = load(out / "inventory.json")
    gate.require(index["image"] == IMAGE and index["probes"] == digest(out / "probes.o")
                 and index["helpers"] == digest(out / "helpers.o")
                 and index["vectors"] == regions.verify_vectors(out)
                 and digest(out / "manifest.tsv") == digest(C / "kernels/manifest.tsv"), "stale build")
    inventory = gate.obj(index["files"])
    names = {name.split("/")[1] for name in inventory}
    gate.require(names == LEGACY | {row["id"] for row in regions.rows(C / "cpu/probes.tsv")
                         + regions.rows(C / "kernels/manifest.tsv")}, "ELF coverage")
    for name in names:
        for mode in MODES:
            file = f"{mode}/{name}"
            gate.require(digest(out / file) == inventory[file], f"stale ELF {file}")
    proof = out.parent / "task-6" / (out.name + "-proof")
    if args.action == "configs":
        name, = args.keys
        return configs(root, name, out)
    if args.action in ("regions", "build"):
        if not proof.exists():
            proof.mkdir(parents=True)
            run_command([*container(root, proof, [out]), "bash", "-ec", regions.DUMP, "dump",
                     str(out), *sorted(names)], proof / "dump.log")
        report = regions.static(out, proof)
        save(proof / "regions.json", report)
        if not (proof / "replay.command.json").exists():
            replay(root, out, proof)
        gate.require(load(proof / "replay.command.json")["exit"] == 0, "incomplete replay")
        gate.require((proof / "legacy.cc").read_text() == regions.LEGACY_RUNNER, "stale replay adapter")
        directories = [(proof / "runs" / mode / t / "cwd").read_text().strip()
                       for t in sorted(LEGACY) for mode in MODES]
        gate.require(len(set(directories)) == len(directories) and all(Path(d).is_absolute() for d in directories),
                     "shared diagnostic cwd")
        comparisons = {t: regions.legacy(proof, t, out) for t in sorted(LEGACY)}
        save(proof / "legacy.json", comparisons)
        save(proof / "legacy-source.json", {
            "method": "RV64 main ABI replay; no gem5 or RTL timing. Unmodified ELF LOAD bytes at virtual addresses.",
            "services": "Output and mlockall outside timed windows only. rdcycle is a delimiter, not a measurement.",
            "instruction_stream": "little-endian uint32 PCs in runs/MODE/ID/pcs; stream = SHA256 of ordered zero-extended words; offsets zero-based",
            "commands": "[funct7, rs1, rs2], [-1, fence instruction, 0]. Raw values in stdout; addresses use ELF OBJECT + offset or entry SP delta.",
            "policy": "Compare every pair. Reject exact equivalence on any word or command difference; not a CPU closure gate.",
            "derived": "cpu_conv+pool is the sum of its two windows; ideal is not timed.",
            "adapter": digest(proof / "legacy.cc"), "binary": digest(proof / "legacy-runner"),
            "unicorn": UNICORN, "inventory": digest(out / "inventory.json"),
            "comparison": digest(proof / "legacy.json"),
        })
        if out.name == "elf-rebuild":
            canonical = default.parent / "task-6/elf-proof/regions.json"
            gate.require(digest(canonical) == digest(proof / "regions.json"), "independent ROI mismatch")
        if args.runtime:
            name, split = args.runtime
            gate.require(name == "candidate" and split in ("train", "held"), "runtime split")
            for spec in regions.rows(out / "manifest.tsv"):
                if spec["split"] != split:
                    continue
                bm = "dev" if split == "train" else split
                aligned = f"align-{split}"
                for sides in (((bm, "bm"), (split, "se")), ((aligned, "bm"), (aligned, "se"))):
                    regions.pair(*(load(root / "measure" / name / group / mode / spec["id"] /
                                         "regions.json") for group, mode in sides))
        return proof / "regions.json"
    if adopted and out == default:
        gate.require(digest(proof / "regions.json") == adopted["regions_sha256"], "stale region evidence")
        gate.require(digest(proof / "legacy.json") == adopted["legacy_sha256"], "stale replay evidence")
    return collect(root, args, out, proof)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--root", required=True, type=Path)
    _ = parser.add_argument("action")
    _ = parser.add_argument("keys", nargs="*")
    _ = parser.add_argument("--source", type=Path)
    _ = parser.add_argument("--out", type=Path)
    _ = parser.add_argument("--control")
    _ = parser.add_argument("--runtime", nargs=2)
    _ = parser.add_argument("--clock", choices=("1GHz", "500MHz"), default="1GHz")
    _ = parser.add_argument("--rebuild", action="store_true")
    _ = parser.add_argument("--trace", action="store_true")
    _ = parser.add_argument("--workers", type=int, default=12, help="RTL workers (capped at CPUs minus two)")
    _ = parser.add_argument("--wall-seconds", type=int, default=43200, help="RTL collection deadline in seconds")
    args = parser.parse_args(namespace=Options())
    root = args.root.resolve()
    code, reason, output = 2, "collection failed", None
    inputs = {"contract": digest(gate.evidence_root(root) / "inputs/contract-v1.json"), "collector": digest(Path(__file__)),
              "checks": digest(C / "cpu/region_check.py"), "head": source_commit()}
    try:
        gate.require(inputs["contract"] == gate.LOCK, "contract digest")
        artifact = dispatch(root, args)
        output = digest(artifact)
        code, reason = 0, "ok"
        print(artifact, output)
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        print(reason, file=sys.stderr)
    finally:
        reasons: dict[str, str] = {}
        entry: gate.Row = {"stage": args.action, "argv": sys.argv, "input_sha256": gate.digest(gate.encode(inputs).encode()),
                     "split": args.keys[-2] if len(args.keys) >= 2 else args.action,
                     "mode": args.keys[-1] if args.keys else args.action, "verdict": reason, "exit": code,
                     "output_sha256": output, "control": args.control, "null_reasons": reasons}
        if not output:
            reasons["output_sha256"] = reason
        if not args.control:
            reasons["control"] = "production"
        with (root / "access.jsonl").open("a") as stream:
            _ = stream.write(gate.encode(entry) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
