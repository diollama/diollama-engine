"""Exercise ordered first-touch validation independently of a simulator run."""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from calibration.cpu import dram_first as dram
else:
    from . import dram_first as dram


def varint(value: int) -> bytes:
    if value < 128:
        return bytes([value])
    return bytes([128 | value & 127]) + varint(value >> 7)


def packet(tick: int, cmd: int, addr: int) -> bytes:
    body = b"\x08" + varint(tick) + b"\x10" + varint(cmd) + b"\x18" + varint(addr) + b"\x20\x40"
    return varint(len(body)) + body


HEADER = b"gem5\x02\x10\x00"
STATS = """system.mem_ctrl.readBursts 128
system.mem_ctrl.servicedByWrQ 0
system.mem_ctrl.dram.readBursts 128
"""


class FirstTouch(unittest.TestCase):
    def test_write_queue_service_invalidates_even_balanced_counts(self) -> None:
        forwarded = STATS.replace("readBursts 128", "readBursts 130", 1).replace("WrQ 0", "WrQ 2")
        with self.assertRaisesRegex(ValueError, "accounting"):
            dram.validate("dram_first_ld", 1, 3, self.traces, forwarded)

    def test_candidate_dev_collects_both_after_the_original_chain(self) -> None:
        from calibration import run_cpu as q
        gate = dram.gate
        chain = gate.Revisit("a" * 64, gate.CANDIDATE)
        chain.append("cold_sd", 12, {"run.json": "b" * 64})
        root = Path("/evidence")
        tests = {"cold_ld", "cold_sd"}
        with patch.object(dram, "collect") as collect:
            q.collect_first_touch(root, gate.CANDIDATE, tests, q.CONFIG, q.CONFIG, chain, "commit")
            collect.assert_called_once_with(root, root / "measure/candidate/dev" / dram.VERSION,
                                            q.CONFIG, q.CONFIG, chain, "commit")
            with self.assertRaisesRegex(ValueError, "cold"):
                q.collect_first_touch(root, gate.CANDIDATE, {"cold_ld"}, q.CONFIG, q.CONFIG, chain, "commit")
            q.collect_first_touch(root, "measure/old/dev/bm", tests, q.CONFIG, q.CONFIG, None, "old")
            self.assertEqual(collect.call_count, 1)

    def test_probes_judges_the_new_pair_without_hiding_cold_errors(self) -> None:
        gate = dram.gate
        judge = object.__new__(gate.Judge)
        judge.probes = {t: {"gate": "1"} for t, _, _ in gate.COLD}
        judge.train = set()
        judge.directed = set()
        judge.dev = set(judge.probes)
        judge.rows = []
        samples = {k: {} for k in gate.COLD}
        cold = [gate.ratio(k, 100, 70, True) for k in gate.COLD]
        replacements = [gate.ratio((t, "aggregate", 0), 100, y, True)
                        for t, y in zip(dram.NAMES, (105, 106), strict=True)]
        with patch.object(judge, "load_rtl"), patch.object(judge, "collect", return_value=samples), \
                patch.object(judge, "compare", return_value=cold), \
                patch.object(dram, "compare", return_value=replacements) as compare:
            result = judge.development("probes")
        compare.assert_called_once_with(judge, gate.CANDIDATE, {}, "probes")
        self.assertEqual((result["count"], result["passed"], result["ok"]), (2, 1, False))
        self.assertTrue(all(not r["gate"] and r["error_pct"] == -30 for r in cold[:2]))

    def test_freeze_rejects_a_missing_first_touch_gate(self) -> None:
        gate = dram.gate
        judge = object.__new__(gate.Judge)
        judge.dev = {k[0] for k in gate.COLD}
        judge.probes = {t: {"gate": "1"} for t in judge.dev}
        rows = [gate.ratio(k, 100, 70, False) for k in gate.COLD]
        rows.append(gate.ratio((dram.NAMES[0], "aggregate", 0), 100, 100, True))
        with patch.object(judge, "collect", return_value={min(gate.COLD): {}}), \
                patch.object(judge, "prior", return_value={"rows": rows}), \
                self.assertRaisesRegex(ValueError, "first-touch"):
            judge.freeze()

    def test_replacement_keeps_failure_and_other_gates(self) -> None:
        ratio = dram.gate.ratio
        cold = [ratio((name, "aggregate", 0), 100, 78, True) for name in ("cold_ld", "cold_sd")]
        other = ratio(("elsewhere", "aggregate", 0), 100, 106, True)
        rows = [*cold, other]
        replacements = [ratio((name, "aggregate", 0), 100, cycles, True)
                        for name, cycles in zip(dram.NAMES, (95, 106), strict=True)]
        with self.assertRaises(ValueError):
            dram.substitute(rows, replacements[:1])
        self.assertTrue(all(r["gate"] for r in rows))
        dram.substitute(rows, replacements)
        self.assertTrue(all(not r["gate"] and not r["passed"] and r["error_pct"] == -22 for r in cold))
        self.assertTrue(other["gate"])
        self.assertEqual([r["passed"] for r in rows if r["gate"]], [False, True, False])

    def setUp(self) -> None:
        self.traces: dict[str, bytes] = {}
        self.addresses = [0x84410000 + (i // 16 << 17) + 64 * i for i in range(128)]
        for n, key in enumerate(("dc-Request", "l2-Request", "dram-Request",
                                 "dram-Response", "l2-Response", "dc-Response")):
            cmd = 29 if n < 3 else 2
            self.traces[key] = HEADER + b"".join(
                packet(1000 + 10 * i + n, cmd, addr) for i, addr in enumerate(self.addresses))

    def test_valid_load_and_store(self) -> None:
        dram.validate("dram_first_ld", 1, 3, self.traces, STATS)
        self.traces["dc-Request"] = HEADER + b"".join(
            packet(1000 + 10 * i, 26, addr) for i, addr in enumerate(self.addresses))
        dram.validate("dram_first_sd", 1, 3, self.traces, STATS)

    def test_reject_missing_or_stale_transactions(self) -> None:
        for key, data in self.traces.items():
            for bad in (data[:-1], HEADER, data + data[len(HEADER):],
                        HEADER + packet(999, 1, self.addresses[0]) + data[len(HEADER):]):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    dram.validate("dram_first_ld", 1, 3, self.traces | {key: bad}, STATS)

    def test_miss_requires_actual_ordered_reads(self) -> None:
        key = "dram-Request"
        for addresses in (self.addresses[:-1], self.addresses[::-1], [self.addresses[0]] * 128):
            data = HEADER + b"".join(packet(1002 + 10 * i, 1, addr) for i, addr in enumerate(addresses))
            with self.assertRaisesRegex(ValueError, "reordered"):
                dram.validate("dram_first_ld", 1, 3, self.traces | {key: data}, STATS)
        with self.assertRaisesRegex(ValueError, "accounting"):
            dram.validate("dram_first_ld", 1, 3, self.traces, STATS.replace("128", "127"))
