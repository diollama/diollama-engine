"""Exercise collection failures without a simulator or a mutable reference."""

import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "calibration.cpu"

from .. import run_cpu
from . import predictor_version, region_check


class Regions(unittest.TestCase):
    def test_predictor_overlay_preserves_counters_and_reaches_sweep(self) -> None:
        start = bytes.fromhex("732700c0")
        stop = bytes.fromhex("f32700c0")
        prefix = bytes.fromhex("130e0000 0f00f00f 6f004007") + bytes(52)
        original = prefix + bytes.fromhex("13000000") * 15 + start + bytes.fromhex("13000000") + stop
        sweep = bytes.fromhex("6314000013000000") * 1024
        original_call = struct.pack("<I", 0x476f)  # jal a4, +16384
        entry = original_call + original[4:8] + bytes.fromhex("6f008003") + original[12:]
        code = entry.ljust(16384, b"\0") + sweep + bytes.fromhex("67000700")
        self.assertEqual(predictor_version.inspect_image(original, code)["openings"], [124])
        with self.assertRaisesRegex(ValueError, "counter line"):
            predictor_version.inspect_image(original, code[:8] + original[8:12] + code[12:])
        with self.assertRaisesRegex(ValueError, "missing call"):
            predictor_version.inspect_image(original, original + code[len(original):])
        with self.assertRaisesRegex(ValueError, "changed timed body"):
            predictor_version.inspect_image(original, code[:128] + b"\x93" + code[129:])
        with self.assertRaisesRegex(ValueError, "shifted opening"):
            predictor_version.inspect_image(original, bytes(64) + code)

    def test_rtl_simulators_observe_distinct_empty_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rtl = Path(__file__).resolve().parents[1] / "rtl"
            sim = root / "chipyard/sims/verilator/simulator-chipyard.harness-SocmGemminiCalib1GHzConfig"
            sim.parent.mkdir(parents=True)
            _ = (root / "chipyard/input").write_bytes(b"")
            _ = (root / "sources.lock").write_text(f"input {hashlib.sha256(b'').hexdigest()} input\n")
            for script in ("run.sh", "trace.sh", "launch.py"):
                _ = (root / script).write_bytes((rtl / script).read_bytes())
            observed = root / "observed"
            for script, suffix in (("run.sh", ""), ("trace.sh", "-debug")):
                exe = Path(str(sim) + suffix)
                _ = exe.write_text(
                    f'#!/bin/bash\nOBSERVED="{observed}"\n' + """
set -eu
test -z "$(ls -A)" || exit 42
pwd -P >> "$OBSERVED"
for arg; do case $arg in +vcdfile=/*) echo trace > "${arg#+vcdfile=}";; esac; done
echo guest
""")
                exe.chmod(0o755)
                log = root / (script + ".log")
                result = subprocess.run(["bash", script, ".", script, log.name], cwd=root, timeout=10,
                                        env=dict(os.environ, TMPDIR=tmp), check=False)
                self.assertEqual(result.returncode, 0, log.read_text())
                self.assertEqual(Path(str(log) + ".stdout").read_bytes(), b"guest\n")
            self.assertEqual(len(set(observed.read_text().splitlines())), 2)
            self.assertEqual((root / "trace.sh.log.vcd").read_bytes(), b"trace\n")

    def test_replay_compares_dynamic_order_dma_offsets_and_fences(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            name = "resadd"
            path = base / "runs/bm" / name
            path.mkdir(parents=True)
            elf = base / "bm" / name
            elf.parent.mkdir()
            load = (2 << 25) | 0x307b
            fence = 0x0ff0000f
            _ = elf.write_bytes(struct.pack("<6I", 0xc0002773, load, 0x13, 0x93, fence, 0xc00027f3))
            _ = elf.with_suffix(".headers").write_text(
                "LOAD 0 0x100 0x100 24 24 R E 0x1000\n1: 00000400 64 OBJECT LOCAL DEFAULT 1 data\n")
            _ = (path / "cwd").write_text("/tmp/guest\n")

            def replay(offset: int, order: tuple[int, ...], barrier: bool) -> region_check.Window:
                _ = (path / "pcs").write_bytes(struct.pack("<6I", 256, 260, *order, 272, 276))
                _ = (path / "stdout").write_text(
                    f"counter 1 256\nrocc 2 260 {load} {1024+offset} 9\n"
                    + (f"fence 5 272 {fence}\n" if barrier else "") + "counter 6 276\nexit 6 0\n")
                return region_check.trace_mode(base, name, elf)[1]["gemmini_cycles"]

            original = replay(8, (264, 268), True)
            self.assertEqual(original.commands, [(2, "data+8", 9), (-1, fence, 0)])
            self.assertEqual(region_check.command(load, 2056, 9, [(2048, 64, "data")]), original.commands[0])
            swapped = region_check.contrast(original, replay(8, (268, 264), True))
            self.assertFalse(swapped["instruction_words_in_order"])
            self.assertTrue(swapped["rocc_arguments"])
            moved = region_check.contrast(original, replace(original, commands=original.commands[::-1]))
            self.assertFalse(moved["command_order"])
            self.assertFalse(moved["fences"])
            self.assertTrue(moved["rocc_arguments"])
            self.assertFalse(region_check.contrast(original, replay(9, (264, 268), True))["rocc_arguments"])
            with self.assertRaisesRegex(ValueError, "incomplete command/fence"):
                _ = replay(8, (264, 268), False)
            with self.assertRaisesRegex(ValueError, "unresolved"):
                _ = replay(64, (264, 268), True)

    def test_nested_matmul_windows_and_cpu_order(self) -> None:
        marks = [10, 11, 19, 21, 30, 50]
        self.assertEqual(region_check.windows("tiled_matmul_ws", marks, 60), {
            "gemmini_cycles": (10, 20), "gemmini_cycles:inner": (11, 18), "cpu_cycles": (30, 49)})
        with self.assertRaisesRegex(ValueError, "incomplete counter"):
            _ = region_check.windows("tiled_matmul_ws", marks[:-1], 60)

    def test_vector_guests_observe_40_distinct_empty_directories(self) -> None:
        # Execute the actual recipe. The guest independently reports where it
        # ran, not where the launcher says it ran.
        with tempfile.TemporaryDirectory() as tmp:
            cpu = Path(__file__).resolve().parent
            build = Path(tmp) / "build"
            build.mkdir()
            _ = (build / "manifest.tsv").write_bytes((cpu.parent / "kernels/manifest.tsv").read_bytes())
            for exe in ["oracle", *(f"driver-{i}" for i in range(10))]:
                _ = (build / exe).write_text(
                    'test -z "$(ls -A)" || exit 42\npwd -P >> "$OBSERVED"\necho vector\n')
            log = build / "observed"
            _ = subprocess.run(["make", "-f", str(cpu / "Makefile"), "vectors", "QEMU=/bin/bash",
                                f"C={cpu.parent}"], cwd=build, timeout=30, check=True,
                               env=dict(os.environ, TMPDIR=tmp, OBSERVED=str(log)))
            actual = log.read_text().splitlines()
            self.assertEqual(len(actual), 40)
            self.assertEqual(len(set(actual)), 40)
            self.assertCountEqual(actual, [p.read_text().strip() for p in build.glob("qemu/*/*/cwd")])
            self.assertEqual([p.read_bytes() for p in build.glob("qemu/*/*/stdout")], [b"vector\n"] * 40)

    def test_callee_outside_counter_pair_and_branch_alignment(self) -> None:
        # rdcycle; jal; rdcycle; ret. Mutate only the callee after stop.
        code = bytes.fromhex("732700c0 ef008000 f32700c0 67800000")
        bare = (0x80400000, code)
        linux = (0x400000, code)
        self.assertEqual(region_check.same([bare, bare, linux]), hashlib.sha256(code).hexdigest())
        with self.assertRaisesRegex(ValueError, "closure bytes"):
            _ = region_check.same([bare, bare, (linux[0], code[:-1] + b"\x01")])
        with self.assertRaisesRegex(ValueError, "branch alignment"):
            _ = region_check.same([bare, bare, (linux[0] + 4, code)])

    def test_runner_success_cannot_hide_guest_failure_or_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            start = b"info: Standard input is not a terminal, disabling listeners.\nhello\n"
            finish = b"Exiting @ tick 1000 because semi:ADP_Stopped_ApplicationExit (code 0)\n"
            _ = (path / "stats.txt").write_text("system.gemmini.modelFaults 0\n--- End Simulation Statistics ---\n")
            _ = (path / "config.json").write_text('{"system":{"cpu":[{"type":"BaseMinorCPU"}]},"full_system":true}')
            log = path / "simout.txt"
            _ = log.write_bytes(start + finish)
            self.assertEqual(run_cpu.guest(path, "bm", 0), b"hello\n")
            with self.assertRaisesRegex(ValueError, "runner exit 124"):
                _ = run_cpu.guest(path, "bm", 124)
            for bad in (finish.replace(b"code 0", b"code 1"), finish[:-2], b"", finish + finish):
                with self.subTest(end=bad), self.assertRaisesRegex(ValueError, "guest exit"):
                    _ = log.write_bytes(start + bad)
                    _ = run_cpu.guest(path, "bm", 0)

    def test_check_and_both_observations_required(self) -> None:
        expected = "a" * 64
        raw = f"RAW x 64 2 72 70\nRAW x 128 250 385 135\nCALIB x 65\nCHECK x {expected}\n"
        self.assertEqual(run_cpu.counters(raw, "x", expected, True)["cycles"], 65)
        for bad, error in ((raw.replace(expected, "b"*64), "CHECK"), (raw[:-3], "CHECK"),
                           (raw.replace("385", "386"), "raw duration"), (raw.replace("65", "64"), "CALIB")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                _ = run_cpu.counters(bad, "x", expected, True)

    def test_runtime_needs_every_access_and_matching_colors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "execution.log"
            trace = ("system.cpu: 0x400000 : beq a1,a2\nsystem.cpu: 0x400004 : csrrs a4, cycle, zero\n"
                     "system.cpu: 0x400008 : ld a1, 0(a2) : A=0x401008\n"
                     "system.cpu: 0x40000c : csrrs a5, cycle, zero\n")
            _ = path.write_text(trace)
            bm = region_check.runtime(path, 0x400000, 8192, "bm")
            _ = path.write_text("Translating: 0x400000->0x10000\n" + trace)
            with self.assertRaises(KeyError):
                _ = region_check.runtime(path, 0x400000, 8192, "se")
            for pa in ("11008", "12008"):
                _ = path.write_text(f"Translating: 0x400000->0x10000\nTranslating: 0x401008->0x{pa}\n" + trace)
                se = region_check.runtime(path, 0x400000, 8192, "se")
                if pa == "11008":
                    region_check.pair(bm, se)
                else:
                    with self.assertRaisesRegex(ValueError, "page color"):
                        region_check.pair(bm, se)
