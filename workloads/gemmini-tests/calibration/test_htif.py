"""Negative witnesses for the step-15 execution contract."""
import sys
import tempfile
import unittest
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "calibration"

from . import rocket_gate as gate
from . import run_cpu
from .cpu import frontend_check
from .test_compare import fixture, collect, put, H


class HTIF(unittest.TestCase):
    def test_redirect_drain_and_accepted_stack(self):
        mem = "fetch1: Changing stream on branch: UnpredictedBranch target: 0x148 8205(stream)"
        halt = "execute: Branch data signalled: HaltFetch target: 0x144 8206(stream)"
        discard = "Discarding inst: 0/8204.27/162/955.940 pc: 0x144"
        self.assertEqual(frontend_check.check([mem, halt, discard, "Commit branch: sn:956,"]), 1)
        for events in ([mem, halt.replace("8206", "8205")],
                       [discard, "Commit branch: sn:955, PC:0x144"],
                       ["RAS::squash Incorrect push. Pop RAS[3]"]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                frontend_check.check(events)

    def test_step14_pass_cannot_be_carried_and_existing_misses_are_visible(self):
        old = ("cold_ld", "aggregate", 0)
        pending = [("branch_refill", "aggregate", 0), ("memcpy_896", "cycles", 0),
                   ("resadd", "gemmini_cycles", 0)]
        rows = [gate.ratio(k, 100, 80, True) for k in [old, *pending]]
        regressions, unresolved = gate.front_status(rows, {old}, {old})
        self.assertEqual(regressions, {old})
        self.assertEqual(unresolved, pending)

    def test_stale_target_changes_only_one_pc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "measure/step-15/front/bm/jump/trace.jsonl"
            rows = [dict(window=64, pc=pc, pc_ordinal=0, instruction=word)
                    for pc, word in [(320, "0080006f"), (328, "00138393")]]
            text = "".join(gate.encode(row) + "\n" for row in rows)
            put(path, text)
            replica = run_cpu.stale_packet(root)
            self.assertEqual(path.read_text(), text)
            self.assertEqual([gate.decode(line) for line in replica.read_text().splitlines()],
                             [rows[0], dict(rows[1], pc=324)])

    def test_strict_window_does_not_accept_an_extra_update(self):
        state = dict(pc=0x1000, ways=[[4*i, 4, 0, 0] for i in range(28)],
                     bht="0"*512, history=0, stack=[0]*6, bits=0)
        expected: gate.Row = dict(initial=state, pcs=[4096], responses=[], mutations=[], directions=[])
        observed: gate.Row = dict(expected, writes=[])
        gate.strict_window("probe", expected, observed)
        with self.assertRaises(ValueError):
            gate.strict_window("probe", expected, dict(observed, mutations=[["install", 4096, 0, 4, 1]]))
        with self.assertRaises(ValueError):
            gate.strict_window("probe", expected, dict(observed, writes=[[4096, 1, 1]]))

    def test_mode_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            judge = fixture(root)
            put(root / "measure/pred-init-v2/manifest.json", {"probes": {"front": {"images": {}}}})
            for step in range(9, 16):
                base = f"measure/step-{step}/{gate.STEPS[step]}/bm"
                if step >= 11:
                    put(root/f"nodes/{step-1}.json", {"completed_ns": step})
                collect(judge, base.removeprefix("measure/"), {"front"})
                path = root/base/"front"
                old = "bm" if step < 15 else "htif"
                new = "htif" if step < 15 else "bm"
                self.assertEqual(run_cpu.load(path/"run.json")["mode"], old)
                for name in ("record.json", "run.json"):
                    gate.change(path/name, mode=new)
                with self.assertRaisesRegex(ValueError, "run identity"):
                    judge.program(base, "front")

    def test_same_image_and_raw_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            judge = fixture(root)
            put(root/"nodes/14.json", {"completed_ns": 14})
            put(root/"nodes/13.json", {"completed_ns": 13})
            put(root / "measure/pred-init-v2/manifest.json", {"probes": {"front": {"images": {}}}})
            collect(judge, "step-14/pred/bm", {"front"})
            collect(judge, "rtl/all/rtl", {"front"})
            judge.rtl = judge.program("measure/rtl/all/rtl", "front")
            base = "measure/step-15/front/bm"
            collect(judge, base.removeprefix("measure/"), {"front"})
            path = root/base/"front"
            clean = run_cpu.load(path/"run.json")
            self.assertEqual(clean["mode"], "htif")
            self.assertTrue(judge.program(base, "front"))
            for field in ("elf_sha256", "tsi_sha256", "rom_sha256", "htif_sha256", "poll_ticks"):
                with self.subTest(field=field):
                    gate.change(path/"run.json", **{field: 1 if field == "poll_ticks" else "f"*64})
                    with self.assertRaises(ValueError):
                        judge.program(base, "front")
                    put(path/"run.json", clean)
            for name in ("htif.tsv", "guest.bin", "stats.txt"):
                original = (path/name).read_bytes()
                (path/name).write_bytes(original + b"extra\n")
                with self.assertRaises(ValueError, msg=name):
                    judge.program(base, "front")
                (path/name).write_bytes(original)

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/"snap"
            run_cpu.snapshot(target, Path(sys.executable), run_cpu.CONFIG, htif=True)
            inputs = run_cpu.load(target/"inputs.json")
            for name in ("rocket_htif.py", "rocket_bootrom.hex"):
                self.assertEqual(inputs[name], run_cpu.digest(target/name))
            self.assertEqual(gate.digest(bytes.fromhex((target/"rocket_bootrom.hex").read_text())),
                             gate.ROM_SHA256)

    def test_launch_binds_runtime(self):
        chain = gate.Revisit(H, "measure/step-15/front/bm")
        run: gate.Row = dict(mode="htif", commit="1"*40, fast_sha256=H, P_sha256=H, elf_sha256=H,
                   tsi_sha256=H, rom_sha256=H, htif_sha256=H, poll_ticks=290000)
        expected = chain.dump("front", 100, run)
        for key in ("mode", "rom_sha256", "htif_sha256", "tsi_sha256", "poll_ticks"):
            with self.subTest(key=key):
                self.assertNotEqual(expected, chain.dump("front", 100, run | {key: "changed"}))
