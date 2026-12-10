"""Fixtures cacti-{spad,acc}.txt are real CACTI 6.5 output of the default geometry,
captured from a scratch build of gem5/ext/mcpat/cacti (engine Dockerfile sed fixes
applied to a copy) run on sram_energy.make_cfg(65536, 16) and make_cfg(32768, 64):
    cacti -infile <cfg> > profiler/tests/fixtures/cacti-<spad|acc>.txt
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sram_energy  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
SPAD = (FIXTURES / "cacti-spad.txt").read_text()
ACC = (FIXTURES / "cacti-acc.txt").read_text()
GEOMETRY = {"dim": 16, "input_bits": 8, "accumulator_bits": 32, "spad_banks": 4,
            "spad_bank_rows": 4096, "acc_banks": 2, "acc_rows": 1024}


def done(text, code=0):
    return subprocess.CompletedProcess([], code, stdout=text, stderr="")


class FakeCacti:
    """Answers with the SPAD fixture for 65536-byte cfgs and ACC otherwise."""

    def __init__(self, spad=SPAD, acc=ACC, code=0):
        self.spad, self.acc, self.code, self.calls, self.cwds = spad, acc, code, [], []

    def __call__(self, argv, cwd):
        cfg = Path(argv[-1]).read_text()
        self.calls.append(cfg)
        self.cwds.append(Path(cwd))
        (Path(cwd) / "out.csv").write_text("cacti scratch row\n")
        return done(self.spad if "-size (bytes) 65536\n" in cfg else self.acc, self.code)


class SramEnergyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cacti = self.dir / "cacti"
        self.cacti.write_text("")
        self.addCleanup(self.tmp.cleanup)

    def test_parser_returns_fixture_numbers_exactly(self):
        spad = sram_energy.parse_output(SPAD)
        acc = sram_energy.parse_output(ACC)
        self.assertEqual(spad, {"read_pj": 0.0103343 * 1000, "write_pj": 0.0078434 * 1000,
                                "leak_mw_per_bank": 0.0181958})
        self.assertEqual(acc, {"read_pj": 0.0102977 * 1000, "write_pj": 0.0109009 * 1000,
                               "leak_mw_per_bank": 0.00705882})

    def test_default_geometry_cfgs(self):
        runner = FakeCacti()
        value, reason = sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, runner)
        self.assertIsNone(reason)
        assert value is not None
        spad_cfg, acc_cfg = runner.calls
        self.assertIn("-size (bytes) 65536\n", spad_cfg)
        self.assertIn("-block size (bytes) 16\n", spad_cfg)
        self.assertIn("-size (bytes) 32768\n", acc_cfg)
        self.assertIn("-block size (bytes) 64\n", acc_cfg)
        self.assertIn('"itrs-lstp"', spad_cfg)
        self.assertEqual(value["spad"]["banks"], 4)
        self.assertEqual(value["acc"]["banks"], 2)
        self.assertEqual(value["spad"]["read_pj"], 0.0103343 * 1000)
        self.assertEqual(value["acc"]["leak_mw_per_bank"], 0.00705882)
        self.assertEqual((value["source"], value["node_nm"], value["cell"]),
                         ("CACTI 6.5", 22, "itrs-lstp"))
        self.assertFalse(list(self.dir.glob("*.cfg")))

    def test_computation_leaves_only_the_cache_file(self):
        runner = FakeCacti()
        before = Path.cwd()
        sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, runner)
        self.assertEqual(Path.cwd(), before)
        self.assertFalse((before / "out.csv").exists())
        self.assertEqual({p.name for p in self.dir.iterdir()}, {"cacti", sram_energy.CACHE_NAME})
        self.assertEqual(len(runner.cwds), 2)
        for cwd in runner.cwds:
            self.assertNotIn(cwd, (self.dir, before))
            self.assertFalse(cwd.exists())

    def test_missing_binary(self):
        self.assertEqual(sram_energy.coefficients(GEOMETRY, Path("/nonexistent"), self.dir),
                         (None, "cacti-missing"))
        self.assertEqual(sram_energy.coefficients(GEOMETRY, None, self.dir),
                         (None, "cacti-missing"))

    def test_truncated_output(self):
        cut = SPAD[:SPAD.index("Total dynamic write energy")]
        self.assertEqual(sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, FakeCacti(spad=cut)),
                         (None, "cacti-output"))
        self.assertFalse((self.dir / sram_energy.CACHE_NAME).exists())

    def test_exit_zero_validation_message_without_energy_lines(self):
        msg = "Invalid cache configuration\n"
        self.assertEqual(sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, FakeCacti(spad=msg, acc=msg)),
                         (None, "cacti-output"))

    def test_non_numeric_energy_is_output_error(self):
        bad = SPAD.replace("per access (nJ): 0.0103343", "per access (nJ): nan?")
        self.assertEqual(sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, FakeCacti(spad=bad)),
                         (None, "cacti-output"))

    def test_cache_hit_skips_binary(self):
        first = FakeCacti()
        value, _ = sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, first)
        self.assertEqual(len(first.calls), 2)
        second = FakeCacti()
        self.assertEqual(sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, second), (value, None))
        self.assertEqual(second.calls, [])
        self.assertEqual(sram_energy.coefficients(GEOMETRY, Path("/nonexistent"), self.dir), (value, None))

    def test_bank_count_change_reuses_per_bank_coefficients_but_not_bank_count(self) -> None:
        original, _ = sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, FakeCacti())
        wider, reason = sram_energy.coefficients(dict(GEOMETRY, spad_banks=8), None, self.dir)
        self.assertIsNone(reason)
        self.assertEqual(wider, {**original, "spad": {**original["spad"], "banks": 8}})

    def test_geometry_change_invalidates_cache(self):
        first = FakeCacti()
        sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, first)
        wider = dict(GEOMETRY, dim=32)
        second = FakeCacti()
        value, reason = sram_energy.coefficients(wider, self.cacti, self.dir, second)
        self.assertIsNone(reason)
        self.assertEqual(len(second.calls), 2)
        self.assertIn("-size (bytes) 131072\n", second.calls[0])
        self.assertNotEqual(first.calls, second.calls)
        cached = json.loads((self.dir / sram_energy.CACHE_NAME).read_text())
        self.assertEqual(cached["value"], value)

    def test_corrupt_cache_is_ignored(self):
        (self.dir / sram_energy.CACHE_NAME).write_text("{not json")
        runner = FakeCacti()
        value, reason = sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, runner)
        self.assertIsNone(reason)
        self.assertEqual(len(runner.calls), 2)
        self.assertIsNotNone(value)

    def test_binary_failures(self):
        def timeout(argv, cwd):
            raise subprocess.TimeoutExpired(argv, 60)

        def oserror(argv, cwd):
            raise PermissionError(argv[0])

        self.assertEqual(sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, timeout),
                         (None, "cacti-timeout"))
        self.assertEqual(sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, oserror),
                         (None, "cacti-failed"))
        self.assertEqual(sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, lambda argv, cwd: done("boom", 2)),
                         (None, "cacti-failed"))
        no_org = "ERROR: no valid data array organizations found\n"
        self.assertEqual(sram_energy.coefficients(GEOMETRY, self.cacti, self.dir, lambda argv, cwd: done(no_org, 1)),
                         (None, "cacti-range"))

    def test_range_and_malformed_geometry(self):
        tiny = dict(GEOMETRY, dim=1, spad_bank_rows=8)
        self.assertEqual(sram_energy.coefficients(tiny, self.cacti, self.dir, FakeCacti()),
                         (None, "cacti-range"))
        missing = {k: v for k, v in GEOMETRY.items() if k != "acc_rows"}
        self.assertEqual(sram_energy.coefficients(missing, self.cacti, self.dir, FakeCacti()),
                         (None, "cacti-range"))
        self.assertEqual(sram_energy.coefficients(dict(GEOMETRY, spad_banks=0), self.cacti, self.dir, FakeCacti()),
                         (None, "cacti-range"))
        self.assertEqual(sram_energy.coefficients(dict(GEOMETRY, dim="x"), self.cacti, self.dir, FakeCacti()),
                         (None, "cacti-range"))


if __name__ == "__main__":
    unittest.main()
