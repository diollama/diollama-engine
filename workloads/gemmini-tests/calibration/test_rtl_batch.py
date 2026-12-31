"""Drive the collector and supervisor with a disposable simulator."""

import hashlib
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "calibration"

from . import run_cpu as cpu
from .rtl import launch
from .rtl_batch import Batch, capacity


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_transient_eperm_cannot_hide_a_live_process_group() -> None:
    killpg = os.killpg
    denied = False

    def transient(group: int, sig: int) -> None:
        nonlocal denied
        if sig == 0:
            if not denied:
                denied = True
                raise PermissionError("transient group lookup")
            # The group stays live until the supervisor checks again.
            killpg(group, signal.SIGKILL)
        killpg(group, sig)

    with subprocess.Popen(["bash", "-c", "trap '' TERM; echo ready; exec sleep 60"],
                          stdout=subprocess.PIPE, start_new_session=True) as child:
        try:
            assert child.stdout and child.stdout.readline() == b"ready\n"
            with patch.object(os, "killpg", transient):
                assert launch.terminate(child)
            assert denied and child.poll() == -signal.SIGKILL
            assert not launch.send(child.pid, 0)
        finally:
            child.kill()
            _ = child.wait(timeout=5)


def test_worker_limit_and_completion_order() -> None:
    with tempfile.TemporaryDirectory() as tmp, patch("os.cpu_count", return_value=4):
        second = Event()

        def finish(name: str) -> str:
            if name == "a":
                assert second.wait(timeout=5)
            else:
                second.set()
            return name.upper()

        assert capacity(99) == 2
        assert capacity(1) == 1
        index = Batch(Path(tmp) / "rtl", 99, time.monotonic() + 10).collect({"b", "a"}, finish)
        assert list(cpu.load(index).items()) == [("a", "A"), ("b", "B")]


class Collection(unittest.TestCase):
    def __init__(self, methodName: str = "runTest"):
        super().__init__(methodName)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root: Path = Path(tmp.name).resolve()
        self.folder: Path = self.root / "measure/rtl/all/rtl"
        self.sim: Path = self.root / "chipyard/sims/verilator/simulator-chipyard.harness-SocmGemminiCalib1GHzConfig"
        self.sim.parent.mkdir(parents=True)
        scripts = self.root / "rtl"
        scripts.mkdir()
        _ = shutil.copyfile(cpu.C / "rtl/run.sh", scripts / "run.sh")
        _ = shutil.copyfile(cpu.C / "rtl/launch.py", scripts / "launch.py")
        _ = (scripts / "sources.lock").write_text(f"input {cpu.gate.digest(b'')} input\n")
        _ = (self.root / "chipyard/input").write_bytes(b"")
        _ = (self.root / "inputs.sha256").write_text("build inputs\n")
        _ = shutil.copytree(cpu.C / "fixtures", self.root / "inputs")
        receipt = self.root / "task-2-rocket-cpu-calibration.json"
        cpu.save(receipt, {"clean-rtl": {"roots": [str(self.root)]}})
        cpu.save(self.root / "nodes/2.json", {"receipt": str(receipt), "status": "PASS", "sha256": digest(receipt)})
        self.args: cpu.Options = cpu.Options(action="rtl", keys=["all"], workers=1, wall_seconds=10)
        self.elf: Path = self.root / "elf/rtl/add_dep"
        self.elf.parent.mkdir(parents=True)
        _ = self.elf.write_bytes(b"ELF")
        cpu.save(self.root / "elf/inventory.json", {"files": {"rtl/add_dep": digest(self.elf)}})
        cpu.save(self.root / "regions.json", {"add_dep": dict.fromkeys(cpu.gate.IDENTITY, "a" * 64)})
        self.configure()
        _ = self.sim.write_text(f"#!/bin/bash\nsource {shlex.quote(str(self.root / 'control'))}\n" + """
set -eu
test -z "$(ls -A)"
if [[ -n ${HANG:-} ]]; then exec sleep 60; fi
echo '[UART] UART0 is here (stdin/stdout).'
echo 'RAW add_dep 64 10 75 65'
echo 'RAW add_dep 128 101 230 129'
echo 'CALIB add_dep 64'
printf 'CHECK add_dep %064d\\n' 0 | tr 0 a
echo '- /sim/TestDriver.v:158: Verilog $finish'
echo '- S i m u l a t i o n   R e p o r t: Verilator 5.046 2026-02-28'
echo '- Verilator: $finish at 11ms; walltime 1.0 s; speed 23 us/s'
echo '- Verilator: cpu 1.0 s on 1 threads; allocated 10 MB'
""")
        self.sim.chmod(0o755)

    def configure(self, **values: str) -> None:
        """Fixture controls belong to the simulator, not the launch environment."""
        _ = (self.root / "control").write_text("".join(f"{k}={shlex.quote(v)}\n" for k, v in values.items()))

    def collect(self) -> Path:
        with patch.object(cpu, "C", self.root), patch.object(cpu, "selection", return_value={"add_dep"}):
            return cpu.collect(self.root, self.args, self.root / "elf", self.root)

    def test_inherited_git_context_cannot_redirect_provenance(self) -> None:
        head = cpu.git("rev-parse", "HEAD")
        foreign = cpu.W / "llama.cpp"
        with patch.dict(os.environ, GIT_DIR=str(foreign / ".git"), GIT_WORK_TREE=str(foreign),
                        GIT_COMMON_DIR=str(foreign / ".git"), GIT_INDEX_FILE=str(self.root / "index")):
            index = self.collect()
            path = self.folder / "add_dep"
            for name in ("run.json", "record.json"):
                self.assertEqual(cpu.load(path / name)["commit"], head)
            self.assertEqual(cpu.gate.obj(cpu.load(path / "complete.json")["inputs"])["commit"], head)
            before = index.read_bytes()
        with patch.object(cpu, "execute", side_effect=AssertionError("unexpected rerun")):
            self.assertEqual(self.collect().read_bytes(), before)

    def test_source_checkout_mismatch_is_rejected(self) -> None:
        with (patch.object(cpu, "git", return_value=f"{self.root}\n{'b' * 40}"),
              self.assertRaisesRegex(ValueError, "wrong calibration checkout")):
            _ = self.collect()
        self.assertFalse((self.folder.parent / "rtl.json").exists())

    def test_source_commit_change_forces_recollection(self) -> None:
        with patch.object(cpu, "source_commit", return_value="b" * 40):
            _ = self.collect()
        path = self.folder / "add_dep"
        before = (path / "rtl.log.cwd").read_bytes()
        with patch.object(cpu, "execute", wraps=cpu.execute) as execute:
            _ = self.collect()
        execute.assert_called_once()
        self.assertNotEqual((path / "rtl.log.cwd").read_bytes(), before)
        self.assertEqual(cpu.load(path / "run.json")["commit"], cpu.git("rev-parse", "HEAD"))

    def test_partial_collection_reuses_only_verified_runs(self) -> None:
        path = self.folder / "add_dep"
        index = self.collect()
        before = index.read_bytes()
        cwd = path / "rtl.log.cwd"
        original = cwd.read_bytes()
        index.unlink()
        self.assertEqual(self.collect().read_bytes(), before)
        self.assertEqual(cwd.read_bytes(), original)

        for artifact in ("run.json", "record.json", "rtl.log", "rtl.log.stdout", "stdout.txt",
                         "rtl.log.host", "runner.command.json", "rtl.log.stderr", "complete.json"):
            with self.subTest(artifact=artifact):
                previous = cwd.read_bytes()
                if artifact in {"record.json", "rtl.log.stderr", "complete.json"}:
                    (path / artifact).unlink()
                else:
                    _ = (path / artifact).write_bytes(b"RTL_EXIT=1\n")
                _ = self.collect()
                self.assertNotEqual(cwd.read_bytes(), previous)
                self.assertEqual(cpu.load(path / "record.json")["cycles"], 64)

    def test_changed_inputs_force_fresh_execution(self) -> None:
        path = self.folder / "add_dep"
        _ = self.collect()
        for file in (self.sim, self.root / "inputs.sha256", self.elf, self.root / "regions.json"):
            with self.subTest(file=file):
                previous = (path / "rtl.log.cwd").read_bytes()
                if file.name == "regions.json":
                    cpu.gate.change(file, add_dep={**cpu.gate.obj(cpu.load(file)["add_dep"]), "input_sha256": "f"*64})
                else:
                    with file.open("ab") as stream:
                        _ = stream.write(b"\n")
                    if file == self.elf:
                        cpu.gate.change(self.root / "elf/inventory.json", files={"rtl/add_dep": digest(file)})
                _ = self.collect()
                self.assertNotEqual((path / "rtl.log.cwd").read_bytes(), previous)
        self.assertEqual(cpu.load(path / "record.json")["input_sha256"], "f"*64)

    def test_false_success_is_rejected_even_with_updated_file_hashes(self) -> None:
        path = self.folder / "add_dep"
        _ = self.collect()
        for artifact in ("rtl.log", "record.json", "run.json", "runner.command.json", "stdout.txt"):
            with self.subTest(artifact=artifact):
                cwd = (path / "rtl.log.cwd").read_bytes()
                file = path / artifact
                if artifact == "rtl.log":
                    _ = file.write_text("RTL_EXIT=1\n")
                elif artifact == "record.json":
                    cpu.gate.change(file, input_sha256="b" * 64)
                elif artifact == "run.json":
                    cpu.gate.change(file, simulator_sha256="c" * 64)
                elif artifact == "runner.command.json":
                    cpu.gate.change(file, exit=124)
                else:
                    _ = file.write_bytes(file.read_bytes() + b"x")
                marker = path / "complete.json"
                files = cpu.gate.obj(cpu.load(marker)["files"])
                files[artifact] = digest(file)
                _ = marker.write_text(cpu.gate.encode({**cpu.load(marker), "files": files}) + "\n")
                _ = self.collect()
                self.assertNotEqual((path / "rtl.log.cwd").read_bytes(), cwd)

    def test_individual_watchdog_reports_guest_timeout(self) -> None:
        supervisor = self.root / "rtl/launch.py"
        _ = supervisor.write_text(supervisor.read_text().replace("SIMULATOR_SECONDS = 4 * 3600",
                                                                "SIMULATOR_SECONDS = 0.2"))
        self.configure(HANG="1")
        with self.assertRaisesRegex(ValueError, "exit 124"):
            _ = self.collect()
        self.assertIn("RTL_EXIT=124", (self.folder / "add_dep/rtl.log").read_text())
        self.assertFalse((self.folder.parent / "rtl.json").exists())

    def test_collection_timeout_stops_active_simulation(self) -> None:
        self.args.wall_seconds = 1
        self.configure(HANG="1")
        with self.assertRaisesRegex((TimeoutError, ValueError), "RTL collection deadline|exit 124"):
            _ = self.collect()
        command = cpu.load(self.folder / "add_dep/runner.command.json")
        self.assertEqual(command["exit"], 124)
        self.assertFalse((self.folder.parent / "rtl.json").exists())
