"""Minor packet, grant and CPU delivery are distinct observations."""

import unittest

if __package__:
    from .minor_signals import CPU_LABELS, check_instruction, completion, cpu_labels, observe, rtl_edges
else:
    from minor_signals import CPU_LABELS, check_instruction, completion, cpu_labels, observe, rtl_edges


class MemorySignals(unittest.TestCase):
    def test_fixed_stages_are_not_result_latencies(self) -> None:
        row = dict(issue=[1], memory_response=None, wb=[8])
        md = [[1, "issue", 1], [2, "request", 1], [4, "retire", 1], [8, "valid", 1], [8, "wb", 1]]
        fp = [md[0], md[2], md[4]]
        for events in (md, fp):
            check_instruction(row, events, refill_packets=False)
            for delta in (-1, 1):
                with self.subTest(events=events, delta=delta), self.assertRaisesRegex(ValueError, "retire"):
                    shifted = [[t + delta if kind == "retire" else t, kind, v] for t, kind, v in events]
                    check_instruction(row, shifted, refill_packets=False)
        with self.assertRaisesRegex(ValueError, "request"):
            check_instruction(row, [md[0], [3, "request", 1], *md[2:]], refill_packets=False)
        with self.assertRaisesRegex(ValueError, "retire"):
            check_instruction(dict(row, issue=[0]), [[0, "issue", 1], *md[1:]], refill_packets=False)

        # The input check leaves result latency and arbitration to comparison.
        check_instruction(row, [*md[:3], [7, "valid", 1], md[4]], refill_packets=False)
        check_instruction(dict(row, wb=[9]), [*md[:4], [9, "wb", 1]], refill_packets=False)

    def test_killed_id_and_delayed_fp_load_write(self) -> None:
        row = dict(instruction="0285b187", issue=[1, 6], memory_response=[9], wb=[9])
        events = [[1, "issue", 1], [6, "issue", 1], [7, "lsq", 1],
                  [9, "response", 1], [9, "wb", 1], [10, "load_wb", 1]]
        check_instruction(row, events, refill_packets=False)
        events[-1][0] = 9
        with self.assertRaisesRegex(ValueError, "FP load"):
            check_instruction(row, events, refill_packets=False)

    def test_late_write_cannot_precede_valid(self) -> None:
        row = dict(instruction="02629e33", window=64, issue=[1], memory_response=None, wb=[13])
        events = [[1, "issue", 1], [2, "request", 1], [4, "retire", 1], [11, "valid", 1], [13, "wb", 0]]
        check_instruction(row, events, refill_packets=False)
        events[-2:] = [[13, "wb", 0], [14, "valid", 1]]
        with self.assertRaisesRegex(ValueError, "MulDiv"):
            check_instruction(row, events, refill_packets=False)

    def test_disposal_is_not_retirement(self) -> None:
        attempt = [[2, "issue", 1], [5, "wb", 1]]
        self.assertEqual(completion(False, attempt), "wb")
        self.assertIsNone(completion(True, attempt))
        self.assertEqual(completion(True, [attempt[0], [3, "lsq", 1], attempt[1]]), "discard")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            completion(True, [*attempt, [5, "response", 1]])

    def test_simultaneous_signals_use_rtl_edge_order(self) -> None:
        edge = [[7, name, 1] for name in ("wb", "response", "grant", "nack", "lsq", "issue")]
        self.assertEqual(rtl_edges(edge), edge[::-1])
        self.assertEqual(rtl_edges([[3, "response", 1], [4, "issue", 1]]),
                         [[3, "response", 1], [4, "issue", 1]])
        with self.assertRaisesRegex(ValueError, "backwards"):
            rtl_edges([[5, "grant", 1], [4, "issue", 1]])

    def test_shift_missing_or_extra_is_not_a_tie(self) -> None:
        expected = [[9, "issue", 1], [9, "grant", 1], [10, "lsq", 1], [12, "response", 1]]
        self.assertEqual(rtl_edges([expected[1], expected[0], *expected[2:]]), expected)
        for damaged in ([[8, "grant", 1], expected[0], *expected[2:]],
                        [expected[0], [10, "grant", 1], *expected[2:]],
                        [expected[0], *expected[2:]], [*expected, expected[-1]]):
            with self.subTest(events=damaged):
                self.assertNotEqual(rtl_edges(damaged), expected)

    def test_refill_and_replay_at_one_pc(self) -> None:
        lines = [
            "66000: system.cpu.execute.lsq: Received response packet inst: 0/1.2/3/4.4 pc: 0x100 (ld)",
            "66000: system.cpu.execute.lsq: Rocket grant inst: 0/1.2/3/4.4 pc: 0x100 (ld)",
            "66000: system.cpu.execute: Issuing inst: 0/2.2/8/9.9 pc: 0x100 (ld)",
            "69000: system.cpu.execute.lsq: Received response packet inst: 0/2.2/8/9.9 pc: 0x100 (ld)",
            "69000: system.cpu.execute: Memory response inst: 0/2.2/8/9.9 pc: 0x100 (ld)",
        ]
        observed = list(observe(lines))
        self.assertEqual([s.kind for s in observed], ["packet", "grant", "issue", "packet", "response"])
        self.assertNotEqual(observed[1].identity, observed[-1].identity)
        self.assertEqual(observed[1].tick, observed[2].tick)
        expected = ["grant", "issue", "response"]
        for bad in (lines[:1] + [lines[2], lines[1]] + lines[3:],
                    lines[:1] + lines[2:], lines + lines[-1:]):
            with self.subTest(trace=bad):
                self.assertNotEqual([s.kind for s in observe(bad) if s.kind != "packet"], expected)

    def test_writeback_is_not_an_ack(self) -> None:
        release = "1000: system.cpu.execute.lsq: Rocket release inst: 0/1.2/3/4.4 pc: 0x100 (sd)"
        handoff = "3000: system.cpu.execute.lsq: Rocket release accepted"
        self.assertEqual([s.kind for s in observe([release, handoff])], ["release", "handoff"])
        with self.assertRaisesRegex(ValueError, "unpaired"):
            list(observe([handoff]))

    def test_reducer_uses_the_delivery_signal(self) -> None:
        raw = {"Received response packet": "response", "Rocket grant": "grant"}
        cpu = cpu_labels(raw)
        self.assertIn("Received response packet", raw)
        self.assertNotIn("Received response packet", cpu)
        self.assertEqual(cpu["Memory response"], "response")
        self.assertEqual(cpu["Rocket grant"], CPU_LABELS["Rocket grant"])
