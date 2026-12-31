"""Bounded RTL collection. Only the coordinator publishes the sorted index."""

import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import override

from . import rocket_gate as gate
from .rtl.launch import build_paths, environment, simulator_args


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(script: Path, dest: Path, stamps: dict[Path, os.stat_result]) -> dict[str, str]:
    """Read each build input once per check, including overlapping lock and ini entries."""
    chip = dest / "chipyard"
    simulator, ini = build_paths(script, dest)
    if ini.exists():
        stamps[ini] = ini.stat()
    hashes: dict[Path, str] = {}

    def read(file: Path) -> bytes:
        with file.open("rb") as stream:
            stamps[file] = os.fstat(stream.fileno())
            data = stream.read()
        hashes[file] = gate.digest(data)
        return data

    lock = script.with_name("sources.lock")
    launcher = script.with_name("launch.py")
    locked: list[tuple[Path, str]] = []
    for line in read(lock).decode().splitlines():
        if line.startswith("input "):
            _, sha, name = line.split()
            locked.append((chip / name, sha))
    config = [lock, script.with_name("run.sh"), launcher, script, dest / "inputs.sha256", *(p for p, _ in locked)]
    settings = sorted(ini.glob("*.ini"))
    for path in [*config, *settings, simulator]:
        if path not in hashes:
            _ = read(path)
    for path, expected in locked:
        gate.require(hashes[path] == expected, f"changed RTL locked input: {path}")
    unchanged(stamps)
    files = {file.name: hashes[file] for file in settings}
    return {"simulator_sha256": hashes[simulator], "launcher_sha256": hashes[launcher],
            "ini_sha256": gate.digest(json.dumps(files, sort_keys=True).encode()),
            "rtl_config_sha256": gate.digest(gate.encode([hashes[file] for file in config]).encode())}


def archive(path: Path, parent: Path) -> None:
    rejected = Path(tempfile.mkdtemp(prefix="rtl-previous-", dir=parent))
    _ = path.rename(rejected / path.name)


def manifest(shared: gate.Row, identity: gate.Row, evidence: dict[str, bytes]) -> gate.Row:
    counters: gate.Row = {}
    for name, data in evidence.items():
        if Path(name).name == "record.json":
            counters[name] = {k: v for k, v in gate.decode(data).items() if k.startswith(("cycles", "counter_"))}
    return {"inputs": shared, "identity": identity, "counters": counters,
            "files": {name: gate.digest(data) for name, data in evidence.items()},
            "sizes": {name: len(data) for name, data in evidence.items()}}


def unchanged(stamps: dict[Path, os.stat_result]) -> None:
    for file, before in stamps.items():
        after = file.lstat()
        gate.require(os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns,
                     f"changed RTL artifact: {file}")


def verify_files(path: Path, shared: gate.Row, identity: gate.Row, expected: gate.Row,
                 stamps: dict[Path, os.stat_result]) -> dict[str, bytes]:
    """Disk is a comparison target, never the source of a new console seal."""
    files: dict[str, bytes] = {}
    channel = "vcd.zst" if "RCC_VCD_ZSTD" in environment() else "vcd"
    wave = path / f"rtl.log.{channel}"
    for file in path.rglob("*"):
        gate.require(not file.is_symlink(), "linked RTL artifact")
        if not file.is_dir() and file != path / "complete.json":
            gate.require(file.is_file(), "invalid RTL artifact")
            name = str(file.relative_to(path))
            stamps[file] = file.lstat()
            if file != wave:
                gate.require(name not in ("rtl.log.vcd", "rtl.log.vcd.zst"), "unexpected trace format")
                files[name] = file.read_bytes()
    required = {"run.json", "runner.command.json", "runner.log", "stdout.txt", "rtl.log",
                "rtl.log.stdout", "rtl.log.stderr", "rtl.log.host", "rtl.log.cwd", "rtl.log.streams.json"}
    gate.require(required <= files.keys(), "missing RTL artifact")
    check_exit(files, shared)
    actual = manifest(shared, identity, files)
    if Path(gate.strings(shared["argv"])[-4]).name == "trace.sh":
        gate.require(wave in stamps and stamps[wave].st_size > 0, "empty trace")
        # Keep multi-GB traces out of the in-memory console evidence.
        size, sha = stamps[wave].st_size, digest(wave)
        streams = gate.decode(files["rtl.log.streams.json"])
        gate.require(streams[channel] == [size, sha], "changed RTL waveform")
        if channel == "vcd.zst":
            from compression import zstd
            try:
                with zstd.open(wave, "rb") as raw:
                    original = hashlib.file_digest(raw, "sha256").hexdigest()
                    gate.require(raw.tell() > 0 and streams["vcd"] == [raw.tell(), original], "changed VCD bytes")
            except (EOFError, zstd.ZstdError) as exc:
                raise ValueError("invalid compressed VCD") from exc
        gate.obj(actual["files"])[wave.name] = sha
        gate.obj(actual["sizes"])[wave.name] = size
    else:
        gate.require(wave not in stamps, "unexpected trace")
    for channel in ("stdout", "stderr"):
        key = f"rtl.log.{channel}"
        gate.require(gate.obj(actual["files"])[key] == gate.obj(expected["files"])[key],
                     f"RTL log {channel} changed")
    gate.require(gate.encode(actual) == gate.encode(expected), "incomplete or stale RTL run")
    return files


def seal(path: Path, shared: gate.Row, identity: gate.Row, live: dict[str, bytes],
         stamps: dict[Path, os.stat_result]) -> str:
    """Publish the in-memory observations atomically after checking every persisted byte.

    The seal detects corruption and races, not a deliberate rewrite of the seal itself.
    """
    expected = manifest(shared, identity, live)
    if Path(gate.strings(shared["argv"])[-4]).name == "trace.sh":
        channel = "vcd.zst" if "RCC_VCD_ZSTD" in environment() else "vcd"
        size, sha = gate.array(gate.decode(live["rtl.log.streams.json"])[channel])
        gate.obj(expected["files"])[f"rtl.log.{channel}"] = sha
        gate.obj(expected["sizes"])[f"rtl.log.{channel}"] = size
    _ = verify_files(path, shared, identity, expected, stamps)
    with tempfile.NamedTemporaryFile(dir=path, delete=False) as pending:
        _ = pending.write((gate.encode(expected) + "\n").encode())
        pending.flush()
        os.fsync(pending.fileno())
    unchanged(stamps)
    marker = Path(pending.name).replace(path / "complete.json")
    stamps[marker] = marker.lstat()
    return gate.string(gate.obj(expected["files"])["run.json"])


def check_exit(files: dict[str, bytes], shared: gate.Row) -> None:
    streams = gate.decode(files["rtl.log.streams.json"])
    runner = gate.decode(files["runner.command.json"])
    gate.require(gate.integer(runner["exit"]) == 0 and runner["limit"] == "4h"
                 and runner["argv"] == shared["argv"] and runner["env"] == environment()
                 and runner["log_sha256"] == gate.digest(files["runner.log"]), "RTL runner status")
    script, dest, elf, log = map(Path, gate.strings(shared["argv"])[-4:])
    requested = simulator_args(script, dest, elf, log)
    actual = gate.strings(streams["exec_argv"])
    descriptor = r"(?:/\.vol/\d+/\d+|/proc/self/fd/\d+)"
    scratch = gate.string(gate.obj(streams["env"])["TMPDIR"])
    gate.require(re.fullmatch(descriptor, scratch) and streams["env"] == environment(Path(scratch)),
                 "changed RTL environment")
    # Only the snapshot paths and the waveform pipe differ from the logical command.
    gate.require(streams["argv"] == requested and len(actual) == len(requested), "changed RTL arguments")
    for index, (source, value) in enumerate(zip(requested, actual, strict=True)):
        if index in (0, len(requested) - 1):
            pattern = descriptor
        elif source.startswith("+dramsim_ini_dir="):
            pattern = r"\+dramsim_ini_dir=" + descriptor
        elif source.startswith("+vcdfile="):
            pattern = r"\+vcdfile=/dev/fd/\d+"
        else:
            pattern = re.escape(source)
        gate.require(re.fullmatch(pattern, value), "changed RTL exec arguments")
    gate.require(streams["inputs"] == {k: shared[k] for k in ("simulator_sha256", "elf_sha256", "ini_sha256")},
                 "changed RTL execution inputs")
    gate.require(elf.name == log.parent.name and streams["elf_feed"] == {
        "name": log.parent.name, "path": actual[-1], "sha256": shared["elf_sha256"],
    }, "wrong RTL program at ELF feed")
    # Some legacy guests identify the operation, not the test, and can
    # have identical metric keys. Check their literal banners separately.
    banners = [line for line in files["rtl.log.stdout"].splitlines() if line.startswith(b"Starting ")]
    if banners:
        image = elf.read_bytes()
        gate.require(gate.digest(image) == shared["elf_sha256"] and all(line in image for line in banners),
                     "RTL guest banner does not match ELF")
    body = bytearray()
    for channel in ("stdout", "stderr"):
        raw = files[f"rtl.log.{channel}"]
        gate.require(streams[channel] == [len(raw), gate.digest(raw)], f"RTL log {channel} changed")
        body.extend(raw)
        if raw and not raw.endswith(b"\n"):
            body.extend(b"\n")
    log = files["rtl.log"]
    gate.require(log.startswith(body) and re.fullmatch(rb"RTL_EXIT=0 wall=\d+s seed=1\n", log[len(body):])
                 and re.findall(rb"RTL_EXIT\s*=\s*(\S*)", log) == [b"0"], "incomplete RTL log or failed exit")


class CapturedJudge(gate.Judge):
    """Serve program evidence exclusively from the verified job buffers."""

    def __init__(self, path: Path, files: dict[str, bytes]) -> None:
        base = path.relative_to(path.parents[4])
        self.files: dict[str, bytes] = {str(base / name): data for name, data in files.items()}
        super().__init__(path.parents[4])

    @override
    def read(self, ref: str, expected: str | None = None) -> str:
        if not ref.startswith("measure/"):
            return super().read(ref, expected)
        data = self.files[ref]
        self.inputs[ref] = gate.digest(data)
        gate.require(expected is None or expected == self.inputs[ref], f"digest mismatch: {ref}")
        return data.decode()


def reusable(path: Path, shared: gate.Row, identity: gate.Row, stamps: dict[Path, os.stat_result]) -> str | None:
    if not path.exists() and not path.is_symlink():
        return None
    try:
        gate.require(path.is_dir() and not path.is_symlink(), "invalid RTL directory")
        marker = path / "complete.json"
        gate.require(marker.is_file() and not marker.is_symlink(), "missing RTL seal")
        stamps[marker] = marker.lstat()
        expected = gate.decode(marker.read_bytes())
        files = verify_files(path, shared, identity, expected, stamps)
        # Judge instances retain evidence and build state. Never share those writes between workers.
        judge = CapturedJudge(path, files)
        judge.manifests_cpu()
        base = str(path.parent.relative_to(judge.root))
        rows = judge.program(base, path.name)
        run = judge.runs[f"{base}/{path.name}"]
        gate.require(all(run[key] == value for key, value in shared.items()), "RTL run input")
        if identity:
            for row in rows.values():
                gate.require(all(row[key] == identity[key] for key in gate.IDENTITY), "RTL row input")
        unchanged(stamps)
        return gate.string(gate.obj(expected["files"])["run.json"])
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError) as exc:
        print(f"Rejecting {path}: {exc}", flush=True)
        archive(path, path.parent.parent)
        stamps.clear()
        return None


def capacity(requested: int) -> int:
    available = (os.cpu_count() or 0) - 2
    gate.require(available > 0 and requested > 0, "RTL needs positive workers and two spare cores")
    return min(requested, available)


@dataclass(frozen=True, slots=True)
class Batch:
    folder: Path
    workers: int
    deadline: float

    def remaining(self) -> float:
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("RTL collection deadline")
        return seconds

    def collect(self, tests: set[str], run: Callable[[str], str], *,
                before_publish: Callable[[], None] | None = None) -> Path:
        workers = capacity(self.workers)
        _ = self.remaining()
        self.folder.parent.mkdir(parents=True, exist_ok=True)
        index = self.folder.parent / "rtl.json"
        with index.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gate.require(not self.folder.is_symlink(), "linked RTL collection")
            self.folder.mkdir(exist_ok=True)
            gate.require(all(p.name in tests for p in self.folder.iterdir()), "unexpected RTL entries")
            if index.exists() or index.is_symlink():
                archive(index, self.folder.parent)
            ordered = sorted(tests)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                hashes = pool.map(run, ordered, timeout=self.remaining())
                try:
                    entries = dict(zip(ordered, hashes, strict=True))
                except TimeoutError as exc:
                    raise TimeoutError("RTL collection deadline") from exc
            if before_publish is not None:
                before_publish()
            _ = self.remaining()
            with tempfile.NamedTemporaryFile(dir=index.parent, delete=False) as pending:
                _ = pending.write((gate.encode(entries) + "\n").encode())
            _ = Path(pending.name).replace(index)
        return index
