"""Race and process-lifetime controls using real launchers, not synthetic exits."""

import fcntl
import mmap
import os
import shutil
import signal
import stat
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "calibration"

from . import rtl_batch
from . import run_cpu as cpu
from . import test_rtl_batch as fixtures
from .rtl import launch
from .rtl.launch import pinned


class Integrity(unittest.TestCase):
    def __init__(self, methodName: str = "runTest"):
        super().__init__(methodName)
        self.case: fixtures.Collection = fixtures.Collection()
        self.addCleanup(self.case.doCleanups)
        self.root: Path = self.case.root
        self.path: Path = self.case.folder / "add_dep"

    def programs(self, names: set[str], setup: str = "") -> None:
        case = self.case
        for name in names - {"add_dep"}:
            _ = shutil.copyfile(case.elf, case.elf.with_name(name))
        cpu.gate.change(self.root / "elf/inventory.json",
                        files={f"rtl/{n}": fixtures.digest(case.elf) for n in names})
        cpu.gate.change(self.root / "regions.json", **{n: dict.fromkeys(cpu.gate.IDENTITY, "a"*64) for n in names})
        script = case.sim.read_text().replace("add_dep", "$id").replace("'", '"').replace("$finish", "\\$finish")
        # The real ELF argument now identifies an inode and carries no basename.
        _ = case.sim.write_text(script.replace("set -eu", "set -eu\nid=$(basename ../elf_sha256/*)\n" + setup))

    def collect(self, names: set[str]) -> Path:
        with patch.object(cpu, "C", self.root), patch.object(cpu, "selection", return_value=names):
            return cpu.collect(self.root, self.case.args, self.root / "elf", self.root)

    def test_four_concurrent_scratch_namespaces(self) -> None:
        names = {"add_dep", "add_ind", "csr_add", "jalr_add"}
        for name in names - {"add_dep"}:
            os.mkfifo(self.root / name)
            os.mkfifo(self.root / f"{name}.release")
        self.programs(names, """
test -z "$(ls -A)"
echo "$id" > scratch.tmp
echo "$id" > "$TMPDIR/scratch.tmp"
echo "$TMPDIR" > "$SYNC/$id.tmp"
if [[ $id == add_dep ]]; then
    for n in add_ind csr_add jalr_add; do read -r ready < "$SYNC/$n"; done
    for n in add_ind csr_add jalr_add; do echo go > "$SYNC/$n.release"; done
else
    echo ready > "$SYNC/$id"
    read -r go < "$SYNC/$id.release"
fi
test "$(cat scratch.tmp)" = "$id"
rm scratch.tmp
test "$(cat "$TMPDIR/scratch.tmp")" = "$id"
""")
        self.case.args.workers = 4
        self.case.configure(SYNC=str(self.root))
        with patch("os.cpu_count", return_value=6):
            index = self.collect(names)
        self.assertEqual(list(cpu.load(index)), sorted(names))
        temps = {Path((self.root / f"{n}.tmp").read_text().strip()) for n in names}
        self.assertEqual(len(temps), 4)
        self.assertFalse(any(t.exists() for t in temps))

    def test_swapped_simulator_cannot_be_sealed_under_old_hash(self) -> None:
        names = {"add_dep", "add_ind"}
        self.programs(names)
        simulator = self.case.sim
        original = simulator.read_bytes()
        replacement = self.root / "replacement"
        _ = replacement.write_bytes(original.replace(b"10 75", b"20 85"))
        replacement.chmod(0o755)
        execute = cpu.execute

        def swap(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
            result = execute(argv, log, limit=limit)
            if log.parent.name == "add_dep":
                _ = replacement.replace(simulator)
            return result

        with patch.object(cpu, "execute", swap), self.assertRaisesRegex(ValueError, "changed RTL"):
            _ = self.collect(names)
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())
        _ = simulator.write_bytes(original)
        _ = self.collect(names)
        self.assertEqual(cpu.load(self.case.folder / "add_ind/record.json")["counter_start_64"], 10)

    def test_resume_keys_only_own_inventory_and_region(self) -> None:
        names = {"add_dep", "add_ind"}
        self.programs(names)
        self.case.args.workers = 2
        index = self.collect(names)
        other = self.case.folder / "add_ind"
        intact = (other / "complete.json").read_bytes()
        digest = cpu.load(index)["add_ind"]
        for change in ("elf", "region"):
            with self.subTest(change=change):
                if change == "elf":
                    _ = self.case.elf.write_bytes(b"ELF2")
                    inventory = self.root / "elf/inventory.json"
                    files = cpu.gate.obj(cpu.load(inventory)["files"])
                    files["rtl/add_dep"] = fixtures.digest(self.case.elf)
                    cpu.gate.change(inventory, files=files)
                else:
                    proof = self.root / "regions.json"
                    identity = cpu.gate.obj(cpu.load(proof)["add_dep"])
                    cpu.gate.change(proof, add_dep={**identity, "input_sha256": "b" * 64})
                previous = (self.path / "rtl.log.cwd").read_bytes()
                with patch.object(cpu, "execute", wraps=cpu.execute) as execute:
                    _ = self.collect(names)
                execute.assert_called_once()
                self.assertNotEqual((self.path / "rtl.log.cwd").read_bytes(), previous)
                self.assertEqual((other / "complete.json").read_bytes(), intact)
                self.assertEqual(cpu.load(index)["add_ind"], digest)
                feed = cpu.gate.obj(cpu.load(self.path / "rtl.log.streams.json")["elf_feed"])
                self.assertEqual(feed["sha256"], fixtures.digest(self.case.elf))

    def test_unrelated_inventory_change_during_collection_still_rejected(self) -> None:
        execute = cpu.execute

        def update(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
            live = execute(argv, log, limit=limit)
            inventory = self.root / "elf/inventory.json"
            files = cpu.gate.obj(cpu.load(inventory)["files"])
            cpu.gate.change(inventory, files={**files, "rtl/another": "b" * 64})
            return live

        with patch.object(cpu, "execute", update), self.assertRaisesRegex(ValueError, "changed RTL metadata"):
            _ = self.case.collect()
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())

    def replace_private_input(self, kind: str, force: bool) -> None:
        ini = self.root / "chipyard/generators/testchipip/src/main/resources/dramsim2_ini/system.ini"
        ini.parent.mkdir(parents=True)
        _ = ini.write_bytes(b"ELF")
        # Run at the verifier's barrier: launch has hashed the copy but the
        # simulated consumer has not opened it. Force bypasses the directory
        # mode to exercise independent post-execution validation as well.
        self.programs({"add_dep"}, """
target=../elf_sha256/$id
if [[ $KIND == ini ]]; then
    for arg; do case $arg in +dramsim_ini_dir=*) target=${arg#*=}/system.ini;; esac; done
fi
printf ALT > "$TMPDIR/new"
chmod 400 "$TMPDIR/new"
if [[ $FORCE == yes ]]; then
    chmod 700 "${target%/*}"
    if [[ $OSTYPE == darwin* ]]; then chflags nouchg "$target"; fi
fi
if mv -f "$TMPDIR/new" "$target" 2>/dev/null; then
    echo replaced > "$OBSERVED"
else
    echo protected > "$OBSERVED"
fi
if [[ $FORCE == yes ]]; then chmod 500 "${target%/*}"; fi
cat "$target" >> "$OBSERVED"
if [[ $(cat "$target") == ALT ]]; then
    start=20
else
    start=10
fi
""")
        sim = self.case.sim
        _ = sim.write_text(sim.read_text().replace("10 75", "$start $((start+65))"))
        observed = self.root / "consumed"
        self.case.configure(KIND=kind, FORCE="yes" if force else "no", OBSERVED=str(observed))
        if force:
            with self.assertRaisesRegex(ValueError, "exit"):
                _ = self.case.collect()
            self.assertEqual(observed.read_bytes(), b"replaced\nALT")
            self.assertIn("changed RTL snapshot", (self.path / "runner.log").read_text())
            self.assertFalse((self.path / "complete.json").exists())
            self.assertFalse((self.case.folder.parent / "rtl.json").exists())
        else:
            _ = self.case.collect()
            self.assertEqual(observed.read_bytes(), b"protected\nELF")
            self.assertEqual(cpu.load(self.path / "record.json")["counter_start_64"], 10)

    def test_private_elf_directory_blocks_replacement(self) -> None:
        self.replace_private_input("elf", False)

    def test_private_ini_directory_blocks_replacement(self) -> None:
        self.replace_private_input("ini", False)

    def test_replaced_private_elf_fails_postcheck(self) -> None:
        self.replace_private_input("elf", True)

    def test_replaced_private_ini_fails_postcheck(self) -> None:
        self.replace_private_input("ini", True)

    @unittest.skipUnless(sys.platform == "darwin", "APFS mapping isolation")
    def test_retained_staging_mapping_cannot_modify_execution_image(self) -> None:
        # Even give the concurrent writer permission to map the staging
        # inode. Normal creation no longer has a writable mode window.
        job = self.root / "job"
        job.mkdir()
        with ExitStack() as stack:
            root = launch.directory(stack, str(job))
            dirs: dict[str, int] = {}
            for name in ("simulator_sha256", "elf_sha256", "ini"):
                os.mkdir(name, dir_fd=root)
                dirs[name] = launch.directory(stack, name, root)
            original = os.open
            retained: list[int] = []

            def intercept(name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
                fd = original(name, flags, mode, dir_fd=dir_fd)
                if dir_fd == dirs["elf_sha256"] and flags & os.O_CREAT:
                    os.fchmod(fd, 0o600)
                    writer = original(name, os.O_RDWR, dir_fd=dir_fd)
                    _ = stack.callback(os.close, writer)
                    retained.append(writer)
                    os.fchmod(fd, mode)
                return fd

            args = [str(self.case.sim), str(self.case.elf)]
            with patch.object(os, "open", intercept):
                _, verify = launch.snapshot(args, stack, [], root, dirs)
            writer, = retained
            with mmap.mmap(writer, 0, access=mmap.ACCESS_WRITE) as mapping:
                before = verify()
                mapping[:] = b"ALT"
                try:
                    self.assertEqual(os.pread(writer, 3, 0), b"ALT")
                    image = Path(args[-1])
                    self.assertEqual(image.read_bytes(), b"ELF")
                    self.assertFalse(os.path.samestat(os.fstat(writer), image.stat()))
                    self.assertTrue(image.stat().st_flags & stat.UF_IMMUTABLE)
                    with self.assertRaises(PermissionError), image.open("r+b"):
                        self.fail("execution image is writable")
                finally:
                    mapping[:] = b"ELF"
                self.assertEqual(verify(), before)

    def test_supervisor_rejects_a_writable_alias(self) -> None:
        with self.case.elf.open("rb") as reader:
            self.assertEqual(fcntl.fcntl(reader.fileno(), fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)
            with self.case.elf.open("r+b"), self.assertRaisesRegex(OSError, "writable RTL"):
                launch.check_readers({"elf": reader})
            launch.check_readers({"elf": reader})

    def test_wrong_legacy_operation_banner_rejected(self) -> None:
        _ = self.case.elf.write_bytes(b"ELF\0Starting gemmini matmul\0")
        cpu.gate.change(self.root / "elf/inventory.json", files={"rtl/add_dep": fixtures.digest(self.case.elf)})
        sim = self.case.sim
        _ = sim.write_text(sim.read_text().replace("echo 'RAW add_dep 64",
                                                  "echo 'Starting gemmini resadd'\necho 'RAW add_dep 64"))
        with self.assertRaisesRegex(ValueError, "guest banner"):
            _ = self.case.collect()
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())

    def test_elf_directory_swap_during_staging(self) -> None:
        ini = self.root / "chipyard/generators/testchipip/src/main/resources/dramsim2_ini/system.ini"
        ini.parent.mkdir(parents=True)
        _ = ini.write_bytes(b"INI")
        self.programs({"add_dep"}, 'cat "${!#}" > "$OBSERVED"')
        observed = self.root / "consumed"
        self.case.configure(OBSERVED=str(observed))
        # Opening the first ini is a deterministic barrier after copying the
        # ELF, before the old launcher acquired its measurement handles.
        supervisor = self.root / "rtl/launch.py"
        hook = f"""
def swap(event, args):
    if event != "open" or args[0] != {str(ini)!r}:
        return
    job, = Path({str(self.path)!r}).glob("rtl-job-*")
    original = job / "elf_sha256"
    held = original.rename(Path({str(self.root)!r}) / "held")
    original.mkdir()
    (original / "add_dep").write_bytes(b"ELF")
    if sys.platform == "darwin":
        os.chflags(held / "add_dep", 0)
    (held / "add_dep").unlink()
    (held / "add_dep").write_bytes(b"ALT")
sys.addaudithook(swap)
"""
        main = 'if __name__ == "__main__":'
        _ = supervisor.write_text(supervisor.read_text().replace(main, hook + main))
        with self.assertRaisesRegex(ValueError, "exit"):
            _ = self.case.collect()
        self.assertEqual((self.root / "held/add_dep").read_bytes(), b"ALT")
        self.assertFalse(observed.exists())
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())

    def test_wrong_feed_rejected_despite_correct_source_hash(self) -> None:
        execute = cpu.execute

        def substitute(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
            live = execute(argv, log, limit=limit)
            streams = cpu.gate.decode(live["rtl.log.streams.json"])
            self.assertEqual(cpu.gate.obj(streams["inputs"])["elf_sha256"], fixtures.digest(self.case.elf))
            streams["elf_feed"] = {"name": "add_dep", "path": cpu.gate.strings(streams["exec_argv"])[-1],
                                   "sha256": cpu.gate.digest(b"ALT")}
            data = (cpu.gate.encode(streams) + "\n").encode()
            live["rtl.log.streams.json"] = data
            _ = (self.path / "rtl.log.streams.json").write_bytes(data)
            return live

        with patch.object(cpu, "execute", substitute), self.assertRaisesRegex(ValueError, "wrong RTL program"):
            _ = self.case.collect()
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())

    def test_renamed_job_cannot_redirect_inputs_even_if_restored(self) -> None:
        ini = self.root / "chipyard/generators/testchipip/src/main/resources/dramsim2_ini/system.ini"
        ini.parent.mkdir(parents=True)
        _ = ini.write_bytes(b"INI")
        self.programs({"add_dep"}, """
job=$(cd .. && pwd -P)
mv "$job" "$job.held"
mkdir -p "$job/elf_sha256" "$job/ini"
printf ALT > "$job/elf_sha256/add_dep"
printf ALT > "$job/ini/system.ini"
for arg; do case $arg in +dramsim_ini_dir=*) ini=${arg#*=}/system.ini;; esac; done
cat "${!#}" "$ini" > "$OBSERVED"
mv "$job" "$job.other"
mv "$job.held" "$job"
rm -r "$job.other"
""")
        observed = self.root / "consumed"
        self.case.configure(OBSERVED=str(observed))
        with self.assertRaisesRegex(ValueError, "exit"):
            _ = self.case.collect()
        self.assertEqual(observed.read_bytes(), b"ELFINI")
        self.assertIn("changed RTL snapshot", (self.path / "runner.log").read_text())
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())

    def test_launch_inventory_rejects_restore_or_output_substitution(self) -> None:
        scripts = self.root / "rtl"
        _ = shutil.copyfile(cpu.C / "rtl/trace.sh", scripts / "trace.sh")
        ini = self.root / "chipyard/generators/testchipip/src/main/resources/dramsim2_ini"
        ini.mkdir(parents=True)
        for name in ("device.ini", "system.ini"):
            _ = (ini / name).write_text(name)
        # Edit between the launcher's verified read and exec, as the old
        # outer timeout wrapper did. The simulator restores the script.
        def edit(fd: int, inherited: list[int]) -> Path:
            if action == "script":
                _ = shutil.copyfile(target, saved)
                with target.open("a") as stream:
                    _ = stream.write("\n# editor save\n")
            return pinned(fd, inherited)

        self.programs({"add_dep"}, """
for arg; do case $arg in +vcdfile=*) exec 9>"${arg#*=}"; echo '#0' >&9;; esac; done
case $ACTION in
    script) mv "$SAVED" "$TARGET";;
    input) cp -p "$TARGET" "$SAVED"; echo ALT >> "$TARGET"; mv "$SAVED" "$TARGET";;
    output) mv "$TARGET" "$SAVED"; echo '#20' > "$TARGET";;
esac
if [[ $TRACE == yes ]]; then echo '#10' >&9; fi
echo "$TARGET" > "$OBSERVED"
""")
        debug = self.case.sim.with_name(self.case.sim.name + "-debug")
        _ = shutil.copy2(self.case.sim, debug)
        saved, observed = self.root / "saved", self.root / "observed"
        cases = {
            "script": [scripts / name for name in ("run.sh", "trace.sh", "launch.py", "sources.lock")],
            "input": [self.case.sim, debug, self.case.elf, *sorted(ini.glob("*.ini")),
                      self.root / "inputs.sha256", self.root / "chipyard/input"],
            "output": [self.path / f"rtl.log{s}" for s in ("", ".stdout", ".stderr", ".cwd", ".streams.json", ".vcd")],
        }
        for action, paths in cases.items():
            for target in paths:
                with self.subTest(action=action, file=target.name):
                    # Each case must launch, even if a previous case incorrectly sealed.
                    if self.path.exists():
                        _ = self.path.rename(self.root / f"prior-{action}-{target.name}")
                    self.case.args.trace = target != self.case.sim
                    observed.unlink(missing_ok=True)
                    before = target.read_bytes() if action != "output" else None
                    self.case.configure(ACTION=action, TARGET=str(target), SAVED=str(saved), OBSERVED=str(observed),
                                        TRACE="yes" if self.case.args.trace else "no")
                    with patch.object(cpu, "pinned", edit), self.assertRaises(ValueError):
                        _ = self.case.collect()
                    self.assertEqual(observed.read_text().strip(), str(target))
                    if before is not None:
                        self.assertEqual(target.read_bytes(), before)
                    if target.name == "rtl.log.vcd":
                        self.assertEqual(saved.read_bytes(), b"#0\n#10\n")
                        self.assertEqual(target.read_bytes(), b"#20\n")
                    self.assertFalse((self.path / "complete.json").exists())
                    self.assertFalse((self.case.folder.parent / "rtl.json").exists())

        if self.path.exists():
            _ = self.path.rename(self.root / "prior-control")
        self.case.configure(ACTION="none", TARGET="clean", OBSERVED=str(observed), TRACE="yes")
        with self.subTest(action="clean trace"):
            index = self.case.collect()
            wave = self.path / "rtl.log.vcd"
            self.assertEqual(wave.read_bytes(), b"#0\n#10\n")
            seal = cpu.load(self.path / "complete.json")
            self.assertEqual(cpu.gate.obj(seal["files"])[wave.name], fixtures.digest(wave))
            original = index.read_bytes()
            with patch.object(cpu, "execute", side_effect=AssertionError("unexpected rerun")):
                self.assertEqual(self.case.collect().read_bytes(), original)

    def test_path_insertion_cannot_wrap_the_simulator(self) -> None:
        tools = self.root / "bin"
        tools.mkdir()
        observed = self.root / "executed"
        self.case.configure(OBSERVED=str(observed))
        self.programs({"add_dep"}, """
test -z "${UNRELATED+x}"
printf '%s\\n' "$0" "$@" > "$OBSERVED"
printf '%s\\n' "$PATH" "$LC_ALL" "$TMPDIR" "$TMP" "$TEMP" > "$OBSERVED.env"
""")
        execute = cpu.execute

        def insert(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
            for name in ("timeout", "python3", "python", "git"):
                shadow = tools / name
                _ = shadow.write_text(f'#!/bin/bash\necho {name} >> "{tools}/called"\nexit 91\n')
                shadow.chmod(0o755)
            return execute(argv, log, limit=limit)

        with (patch.dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}", UNRELATED="not a launch input"),
              patch.object(cpu, "execute", insert)):
            _ = self.case.collect()
        self.assertFalse((tools / "called").exists())
        command = cpu.load(self.path / "runner.command.json")
        self.assertEqual(command["env"], {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "RCC_CAPTURE": "1"})
        streams = cpu.load(self.path / "rtl.log.streams.json")
        self.assertEqual(streams["exec_argv"], observed.read_text().splitlines())
        env = cpu.gate.obj(streams["env"])
        self.assertEqual([env[key] for key in ("PATH", "LC_ALL", "TMPDIR", "TMP", "TEMP")],
                         (self.root / "executed.env").read_text().splitlines())
        self.assertEqual(env["PATH"], "/usr/bin:/bin")
        self.assertNotIn("UNRELATED", env)
        self.assertEqual(cpu.load(self.path / "record.json")["counter_start_64"], 10)

    @unittest.skipUnless(sys.version_info >= (3, 14), "compressed traces need Python 3.14")
    def test_compressed_trace_reuses_only_intact_waveforms(self) -> None:
        from compression import zstd
        _ = shutil.copyfile(cpu.C / "rtl/trace.sh", self.root / "rtl/trace.sh")
        self.programs({"add_dep"}, """
test -z "${RCC_VCD_ZSTD+x}"
for arg; do case $arg in +vcdfile=*) printf '#10\\n#30\\n' > "${arg#*=}";; esac; done
""")
        _ = shutil.copy2(self.case.sim, self.case.sim.with_name(self.case.sim.name + "-debug"))
        self.case.args.trace = True
        wave = self.path / "rtl.log.vcd.zst"
        with patch.dict(os.environ, RCC_VCD_ZSTD="1"):
            _ = self.case.collect()
            self.assertEqual(zstd.decompress(wave.read_bytes()), b"#10\n#30\n")
            self.assertEqual(cpu.load(self.path / "rtl.log.streams.json")["vcd"],
                             [8, cpu.gate.digest(b"#10\n#30\n")])
            with patch.object(cpu, "execute", side_effect=AssertionError("unexpected rerun")):
                _ = self.case.collect()
            _ = wave.write_bytes(zstd.compress(b"#10\n#31\n"))
            _ = self.case.collect()
            self.assertEqual(zstd.decompress(wave.read_bytes()), b"#10\n#30\n")
            self.assertEqual(len(list(self.path.parent.parent.glob("rtl-previous-*/add_dep"))), 1)

    def test_vcd_in_place_edit_does_not_change_producer_hash(self) -> None:
        _ = shutil.copyfile(cpu.C / "rtl/trace.sh", self.root / "rtl/trace.sh")
        wave = self.path / "rtl.log.vcd"
        self.case.configure(WAVE=str(wave))
        self.programs({"add_dep"}, """
for arg; do case $arg in +vcdfile=*) exec 9>"${arg#*=}";; esac; done
printf '#10\\n' >&9
while [[ ! -s $WAVE ]]; do :; done
printf '#20\\n' 1<> "$WAVE"
printf '#30\\n' >&9
""")
        _ = shutil.copy2(self.case.sim, self.case.sim.with_name(self.case.sim.name + "-debug"))
        self.case.args.trace = True
        with self.assertRaisesRegex(ValueError, "changed RTL waveform"):
            _ = self.case.collect()
        self.assertEqual(wave.read_bytes(), b"#20\n#30\n")
        streams = cpu.load(self.path / "rtl.log.streams.json")
        self.assertEqual(streams["vcd"], [8, cpu.gate.digest(b"#10\n#30\n")])
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())

    def test_combined_log_truncated_before_seal(self) -> None:
        execute = cpu.execute

        def truncate(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
            result = execute(argv, log, limit=limit)
            combined = log.parent / "rtl.log"
            _ = combined.write_bytes(combined.read_bytes().splitlines(keepends=True)[-1])
            return result

        with patch.object(cpu, "execute", truncate), self.assertRaisesRegex(ValueError, "RTL log"):
            _ = self.case.collect()
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())

    def test_restored_source_cannot_hide_different_executed_image(self) -> None:
        execute = cpu.execute
        simulator = self.case.sim
        original = simulator.read_bytes()

        def replace_during_launch(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
            _ = simulator.write_bytes(original.replace(b"10 75", b"20 85"))
            try:
                return execute(argv, log, limit=limit)
            finally:
                _ = simulator.write_bytes(original)

        with (patch.object(cpu, "execute", replace_during_launch),
              self.assertRaisesRegex(ValueError, "changed RTL execution inputs")):
            _ = self.case.collect()
        self.assertIn(b"20 85", (self.path / "rtl.log.stdout").read_bytes())
        self.assertFalse((self.path / "complete.json").exists())

    def test_matching_edits_to_raw_and_combined_logs_fail_live_hash(self) -> None:
        execute = cpu.execute

        def rewrite(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
            result = execute(argv, log, limit=limit)
            for name in ("rtl.log.stdout", "rtl.log"):
                file = log.parent / name
                _ = file.write_bytes(file.read_bytes().replace(b"10 75", b"20 85"))
            return result

        with patch.object(cpu, "execute", rewrite), self.assertRaisesRegex(ValueError, "RTL log stdout changed"):
            _ = self.case.collect()
        self.assertFalse((self.path / "complete.json").exists())

    def test_combined_log_truncated_with_refreshed_marker(self) -> None:
        _ = self.case.collect()
        log = self.path / "rtl.log"
        before = log.read_bytes()
        _ = log.write_bytes(before.splitlines(keepends=True)[-1])
        marker = self.path / "complete.json"
        content = cpu.load(marker)
        cpu.gate.obj(content["files"])["rtl.log"] = fixtures.digest(log)
        _ = marker.write_text(cpu.gate.encode(content) + "\n")
        _ = self.case.collect()
        self.assertTrue(log.read_bytes().startswith((self.path / "rtl.log.stdout").read_bytes()))

    def test_coordinated_stream_edits_cannot_change_sealed_counters(self) -> None:
        execute = cpu.execute

        def corrupt() -> None:
            for name in ("rtl.log.stdout", "rtl.log"):
                file = self.path / name
                _ = file.write_bytes(file.read_bytes().replace(b"10 75", b"20 85"))
            raw = (self.path / "rtl.log.stdout").read_bytes()
            self.assertIn(b"20 85", raw)
            cpu.gate.change(self.path / "rtl.log.streams.json", stdout=[len(raw), cpu.gate.digest(raw)])

        def rewrite(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
            result = execute(argv, log, limit=limit)
            corrupt()
            return result

        with patch.object(cpu, "execute", rewrite), self.assertRaisesRegex(ValueError, "RTL log stdout changed"):
            _ = self.case.collect()
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())
        _ = self.case.collect()
        previous = (self.path / "rtl.log.cwd").read_bytes()
        corrupt()
        _ = self.case.collect()
        self.assertNotEqual(previous, (self.path / "rtl.log.cwd").read_bytes())
        self.assertEqual(cpu.load(self.path / "record.json")["counter_start_64"], 10)

    def test_publication_rechecks_mapped_output_after_earlier_job(self) -> None:
        names = {"add_dep", "add_ind"}
        self.programs(names, "echo diagnostic >&2")
        self.case.args.workers = 1  # add_dep is sealed or reused before add_ind starts.
        second = self.case.folder / "add_ind"
        index = self.case.folder.parent / "rtl.json"
        execute = cpu.execute

        def dispatch(_root: Path, _args: cpu.Options) -> Path:
            return self.collect(names)

        started: list[str] = []
        for resume in (False, True):
            with self.subTest(resume=resume), ExitStack() as held:
                if resume:
                    _ = self.collect(names)
                    (second / "rtl.log.stderr").unlink()
                started.clear()

                def change(argv: list[str], log: Path, *, limit: float) -> dict[str, bytes]:
                    started.append(log.parent.name)
                    if log.parent == second:
                        self.assertTrue((self.path / "complete.json").is_file())
                        self.assertFalse(index.exists())
                        file = held.enter_context((self.path / "rtl.log.stderr").open("r+b"))
                        mapping = held.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_WRITE))
                        self.assertEqual(mapping[:1], b"d")
                        mapping[0] = ord("!")
                    return execute(argv, log, limit=limit)

                with (patch.object(sys, "argv", ["run_cpu.py", "--root", str(self.root), "rtl", "all"]),
                      patch.object(cpu, "dispatch", dispatch), patch.object(cpu, "execute", change)):
                    self.assertEqual(cpu.main(), 2)
                self.assertEqual(started, ["add_ind"] if resume else ["add_dep", "add_ind"])
                self.assertFalse(index.exists())
                self.assertFalse(self.path.exists())
                intact = (second / "complete.json").read_bytes()
                with patch.object(cpu, "execute", wraps=execute) as repair:
                    _ = self.collect(names)
                repair.assert_called_once()
                self.assertEqual((second / "complete.json").read_bytes(), intact)
                self.assertEqual((self.path / "rtl.log.stderr").read_bytes(), b"diagnostic\n")

    def test_changed_after_read_before_hash_cannot_be_sealed(self) -> None:
        read = Path.read_bytes
        raw = self.path / "rtl.log.stdout"

        def replace(file: Path) -> bytes:
            data = read(file)
            if file == raw:
                _ = file.write_bytes(data.replace(b"10 75", b"20 85"))
            return data

        with patch.object(Path, "read_bytes", replace), self.assertRaisesRegex(ValueError, "changed RTL artifact"):
            _ = self.case.collect()
        self.assertIn(b"20 85", raw.read_bytes())
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((self.case.folder.parent / "rtl.json").exists())

    def test_resume_rejects_earlier_outputs_during_verification(self) -> None:
        sim = self.case.sim
        _ = sim.write_text(sim.read_text().replace("echo 'RAW add_dep 64 10 75 65'",
                                                  'echo "RAW add_dep 64 ${PAIR:-10 75} 65"'))
        self.case.configure(PAIR="20 85")
        _ = self.case.collect()
        self.case.configure()
        earlier = self.root / "earlier"
        _ = self.path.rename(earlier)
        _ = self.case.collect()
        marker = self.path / "complete.json"
        before = marker.read_bytes()
        cwd = (self.path / "rtl.log.cwd").read_bytes()
        manifest = rtl_batch.manifest
        swapped = False

        def swap(shared: cpu.gate.Row, identity: cpu.gate.Row, files: dict[str, bytes]) -> cpu.gate.Row:
            nonlocal swapped
            if not swapped:
                swapped = True
                for name in ("rtl.log", "rtl.log.stdout", "rtl.log.streams.json", "stdout.txt",
                             "record.json", "run.json"):
                    _ = shutil.copyfile(earlier / name, self.path / name)
                self.assertEqual(marker.read_bytes(), before)
                self.assertEqual(cpu.load(self.path / "record.json")["counter_start_64"], 20)
            return manifest(shared, identity, files)

        with patch.object(rtl_batch, "manifest", swap):
            index = self.case.collect()
        self.assertTrue(swapped)
        self.assertNotEqual((self.path / "rtl.log.cwd").read_bytes(), cwd)
        seal = cpu.load(marker)
        counters = cpu.gate.obj(cpu.gate.obj(seal["counters"])["record.json"])
        self.assertEqual(counters["counter_start_64"], 10)
        self.assertEqual(cpu.load(self.path / "record.json")["counter_start_64"], 10)
        self.assertEqual(cpu.load(index)["add_dep"], cpu.gate.obj(seal["files"])["run.json"])
        self.assertEqual(cpu.load(index)["add_dep"], fixtures.digest(self.path / "run.json"))

    def check_tree(self, resistant: bool) -> None:
        case = self.case
        case.args.wall_seconds = 1 if resistant else 10
        pids = self.root / "pids"
        if not resistant:
            # Expire the actual watchdog only after both PIDs are visible.
            # The independent collection deadline bounds a missing signal.
            supervisor = self.root / "rtl/launch.py"
            hook = """
def ready(*_args):
    global SIMULATOR_SECONDS
    SIMULATOR_SECONDS = 0
signal.signal(signal.SIGUSR1, ready)
"""
            _ = supervisor.write_text(supervisor.read_text().replace('if __name__ == "__main__":',
                                                                      hook + '\nif __name__ == "__main__":'))
        _ = case.sim.write_text("#!/bin/bash\n" + ("trap '' TERM\n" if resistant else "") + f"""
sleep 90 &
echo "$$ $!" > "{pids}"
{"kill -USR1 $PPID" if not resistant else ""}
wait
""")
        with self.assertRaises((TimeoutError, ValueError)):
            _ = case.collect()
        alive: list[int] = []
        for pid in map(int, pids.read_text().split()):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            alive.append(pid)
            os.kill(pid, signal.SIGKILL)
        self.assertEqual(alive, [])
        command = cpu.load(self.path / "runner.command.json")
        self.assertEqual(command["exit"], 124)
        if not resistant:
            self.assertLess(float(str(command["elapsed"])), case.args.wall_seconds)
            self.assertIn("RTL_EXIT=124", (self.path / "rtl.log").read_text())
        self.assertFalse((self.path / "complete.json").exists())
        self.assertFalse((case.folder.parent / "rtl.json").exists())

    def test_collection_deadline_reaps_term_resistant_tree(self) -> None:
        self.check_tree(True)

    def test_simulator_deadline_reaps_forked_child(self) -> None:
        self.check_tree(False)
