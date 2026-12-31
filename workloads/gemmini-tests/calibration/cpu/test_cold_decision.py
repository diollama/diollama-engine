"""Exercise step() itself with one real replay and independent cache acceptance."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from calibration import rocket_gate as gate
    from calibration.cpu import dram_first
else:
    from .. import rocket_gate as gate
    from . import dram_first


class ColdDecision(unittest.TestCase):
    def judge(self, *, number: int = 28, pair: tuple[int, ...] = (95, 105),
              change: gate.Row | None = None, broken: bool = False,
              other: bool = False, refill: str = "", cycles: int = 100,
              rtl_change: gate.Row | None = None) -> gate.Row:
        judge = object.__new__(gate.Judge)
        names = {"cold_ld", "cold_sd"}
        if other:
            names.add("l2_hit")
        judge.probes = {t: {"group": "mem", "C-row": "C12", "N": "1", "metric": "aggregate"}
                        for t in names}
        if refill:
            names.add(refill)
            c_row = "C14" if (refill, "aggregate", 0) in gate.L2_REPORT else "C13"
            judge.probes[refill] = {"group": "cache", "C-row": c_row, "N": "1", "metric": "aggregate"}
        judge.dev = names
        judge.artifacts = {}
        judge.rows = []
        keys = [(t, "aggregate", 0) for t in sorted(names)]
        judge.rtl = {k: {"record_ref": f"rtl/{k[0]}/record.json"} for k in keys}
        measured = {k: {"record_ref": f"bm/{k[0]}/record.json"} for k in keys}
        ratios = [gate.ratio(k, 100, cycles if k[0] == refill else 100,
                             k in gate.COLD or (k[0] == refill and k not in gate.L2_REPORT))
                  for k in keys]
        replacements = [gate.ratio((t, "aggregate", 0), 100, v, True)
                        for t, v in zip(dram_first.NAMES, pair)]
        cpu = {"dcache": {"type": "RocketDCache", "mshrs": 1, "demand_mshr_reserve": 0,
                           "assoc": 4, "size": 16384, "tag_latency": 2, "data_latency": 2,
                           "replacement_policy": {"type": "RocketDCacheRP"}},
               "icache": {"mshrs": 1}, "executeMaxAccessesInMemory": 2, "executeRocketMemory": True}
        system = {"cpu": [cpu], "cache_line_size": 64,
                  "l2cache": {"mshrs": 10, "assoc": 8, "size": 524288}}
        row: gate.Row = dict(pc=100, pc_ordinal=0, branch_history=[], instruction="00063e03",
                             operand_ready=None, issue=[1, 9], wb=[12], memory_response=[12])
        first = [[1, "issue", 1], [2, "lsq", 1], [4, "nack", 1], [9, "issue", 1]]
        tail = [[9, "grant", 1], [10, "lsq", 1], [12, "response", 1], [12, "wb", 1]]
        rtl = dict(row, events=first + tail)
        minor = dict(row, events=first + tail[:1] + [[9, "response", 1]] + tail[1:],
                     memory_response=[9, 12], operand_ready=1)

        def read(ref: str) -> str:
            if refill and f"/{refill}/" in ref:
                delta = rtl_change if ref.startswith("rtl/") else change
                return gate.encode(rtl | (delta or {}))
            if ref.startswith("rtl/"):
                return gate.encode(rtl)
            if other and "/l2_hit/" in ref:
                return gate.encode(rtl | {"events": first + tail[1:], "operand_ready": 1})
            return gate.encode(minor | (change or {}) if not refill and "/cold_ld/" in ref else minor)

        def obj(ref: str) -> gate.Row:
            if ref.endswith("config.json"):
                return {"system": system}
            pc = (change or {}).get("pc", 100) if not refill and "/cold_ld/" in ref else 100
            return {"minor": [[pc, 1, 2, "miss", 8 if broken else 9], [pc, 9, 10, "hit", 12]],
                    "rtl": [[100, 1, 4, "miss", 9], [100, 9, 10, "hit", 12]]}

        judge.artifacts["carry-forward.tsv"] = gate.tsv([], gate.CARRY)
        with (patch.object(judge, "prior", return_value={"rows": [], "passes": []}),
              patch.object(judge, "load_rtl"), patch.object(judge, "collect", return_value=measured),
              patch.object(judge, "compare", return_value=ratios),
              patch.object(judge, "carry", return_value=set()), patch.object(judge, "predictor_proof"),
              patch.object(judge, "read", side_effect=read), patch.object(judge, "obj", side_effect=obj),
              patch.object(judge, "columns", return_value=list(rtl)),
              patch.object(dram_first, "compare", return_value=replacements)):
            return judge.step(number, gate.STEPS[number])

    def test_pair_excludes_only_the_two_cold_traces(self) -> None:
        result = self.judge()
        self.assertTrue(result["ok"])
        self.assertEqual((result["divergences"], result["fatal_divergences"]), (2, 0))
        self.assertEqual(self.judge(other=True)["fatal_divergences"], 1)
        self.assertEqual(self.judge(number=15)["fatal_divergences"], 2)

    def test_both_replacements_must_pass(self) -> None:
        for pair in ((), (95,)):
            with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, "coverage"):
                self.judge(pair=pair)
        for pair in ((94, 100), (100, 106)):
            with self.subTest(pair=pair):
                self.assertEqual(self.judge(pair=pair)["fatal_divergences"], 2)

    def test_identity_history_and_write_order_remain_binding(self) -> None:
        changes: list[gate.Row] = [{"pc": 104}, {"instruction": "00063e83"},
                                   {"branch_history": [[100, 104]]}, {"write_order": 1}]
        for change in changes:
            with self.subTest(change=change):
                self.assertEqual(self.judge(change=change)["fatal_divergences"], 1)
        with self.assertRaisesRegex(ValueError, "dynamic PC"):
            self.judge(change={"pc_ordinal": 1})

    def test_acceptance_remains_independent(self) -> None:
        with self.assertRaisesRegex(ValueError, "replay before Grant"):
            self.judge(broken=True)

    def test_refill_times_reported_only_for_two_keys_at_28(self) -> None:
        shifts: list[gate.Row] = [{"operand_ready": 1}, self.replay(10)]
        for name in ("ic32", "redirect_refill"):
            for shift in shifts:
                with self.subTest(name=name, shift=shift):
                    result = self.judge(refill=name, change=shift, cycles=105)
                    self.assertTrue(result["ok"])
                    self.assertEqual((result["divergences"], result["fatal_divergences"]), (3, 0))
                    self.assertEqual(self.judge(refill="ic16", change=shift)["fatal_divergences"], 1)
                    self.assertEqual(self.judge(number=15, refill=name, change=shift)["fatal_divergences"], 3)

    @staticmethod
    def replay(retry: int) -> gate.Row:
        return dict(issue=[1, retry], memory_response=[retry + 3], wb=[retry + 3],
                    events=[[1, "issue", 1], [2, "lsq", 1], [4, "nack", 1], [retry, "issue", 1],
                            [retry, "grant", 1], [retry + 1, "lsq", 1],
                            [retry + 3, "response", 1], [retry + 3, "wb", 1]])

    def test_c14_service_time_is_not_permission_to_issue_early(self) -> None:
        for name in ("l2_hit", "l2_miss"):
            with self.subTest(name=name):
                self.assertTrue(self.judge(refill=name, change=self.replay(10))["ok"])
                early = self.replay(10)
                early["issue"] = [1, 9]
                gate.array(early["events"])[3] = [9, "issue", 1]
                with self.assertRaisesRegex(ValueError, "before Grant"):
                    self.judge(refill=name, change=early)
                with self.assertRaisesRegex(ValueError, "before Grant"):
                    self.judge(refill=name, rtl_change=early)
                self.assertEqual(self.judge(number=15, refill=name, change=early)["fatal_divergences"], 2)
                # Even a locally consistent ID/EX pair cannot outrun its Grant.
                gate.array(early["events"])[4:6] = [[10, "lsq", 1], [10, "grant", 1]]
                with self.assertRaisesRegex(ValueError, "before Grant"):
                    self.judge(refill=name, change=early)

    def test_repeated_fields_are_not_independent_clocks(self) -> None:
        for change in (dict(issue=[1, 8]), dict(memory_response=[11]), dict(wb=[13])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "summary"):
                self.judge(refill="ic32", change=dict(change))

    def test_shift_at_judge_input(self) -> None:
        # Shift a single timestamp without re-sorting the submitted trace.
        for name in ("l2_miss", "l2_hit", "cold_ld", "ic16"):
            cold = name == "cold_ld"
            for index in (1, 2, 3, 4, -3, -2):
                for delta in (-1, 1):
                    with self.subTest(name=name, index=index, delta=delta):
                        events = [[1, "issue", 1], [2, "lsq", 1], [4, "nack", 1],
                                  [9, "issue", 1], [9, "grant", 1], [10, "lsq", 1],
                                  [12, "response", 1], [12, "wb", 1]]
                        if cold:
                            events.insert(5, [9, "response", 1])
                        event = events[index]
                        event[0] = int(event[0]) + delta
                        change: gate.Row = {"events": events}
                        refill = "" if cold else name
                        with self.assertRaisesRegex(ValueError, "event order|summary|LSQ|Grant|response|nack"):
                            self.judge(refill=refill, change=change)
                        if index in (3, -2):
                            change.update(issue=[e[0] for e in events if e[1] == "issue"],
                                          memory_response=[e[0] for e in events if e[1] == "response"])
                            with self.assertRaisesRegex(ValueError, "event order|LSQ|Grant|response|nack"):
                                self.judge(refill=refill, change=change)

    def test_rtl_tie_is_checked_only_at_revisit(self) -> None:
        change: gate.Row = {"events": [[1, "issue", 1], [2, "lsq", 1], [4, "nack", 1],
                             [9, "issue", 1], [10, "grant", 1], [10, "lsq", 1],
                             [12, "response", 1], [12, "wb", 1]]}
        with self.assertRaisesRegex(ValueError, "event order"):
            self.judge(refill="l2_miss", rtl_change=change)
        result = self.judge(number=15, refill="l2_miss", rtl_change=change)
        self.assertEqual(result["fatal_divergences"], 2)

    def test_refill_identity_protocol_and_total_stay_binding(self) -> None:
        events = [[1, "issue", 1], [2, "lsq", 1], [4, "nack", 1], [9, "issue", 1],
                  [9, "grant", 1], [10, "lsq", 1], [12, "response", 1], [12, "wb", 1]]
        changes: list[gate.Row] = [
            {"events": events[:4] + events[5:]},
            {"pc": 104}, {"instruction": "00063e83"},
            {"branch_history": [[100, 104]]}, {"write_order": 1}]
        for name in ("ic32", "redirect_refill"):
            with self.assertRaisesRegex(ValueError, "summary"):
                self.judge(refill=name, change={"events": events + [events[-1]]})
            with self.assertRaisesRegex(ValueError, "event order"):
                self.judge(refill=name, change={"events": events[:3] + events[3:5][::-1] + events[5:]})
            for change in changes:
                with self.subTest(name=name, change=change):
                    self.assertEqual(self.judge(refill=name, change=change)["fatal_divergences"], 1)
            with self.assertRaisesRegex(ValueError, "dynamic PC"):
                self.judge(refill=name, change={"pc_ordinal": 1})
            for total in (94, 106):
                with self.subTest(name=name, total=total):
                    self.assertFalse(self.judge(refill=name, cycles=total)["ok"])
