import json
import tempfile
import unittest
from pathlib import Path

import llama_breakdown as lb

RECORDS = "\n".join([
    "M\t-1\t-1\t0\t0\t-\t-\t-\tn_prompt=5",
    "S\t0\t-1\t1000\t500\t-\t-\t-\t-",
    "N\t0\t0\t1100\t560\tRMS_NORM\tCPU\t288x5x1x1\tattn_norm-0",
    "N\t0\t1\t1400\t700\tMUL_MAT\tGEMMINI\t288x5x1x1\tQcur-0",
    "N\t0\t2\t1500\t760\tMUL_MAT\tCPU\t32x5x6x1\tnode_7",
    "N\t0\t3\t1510\t765\tCPY\tGEMMINI\t288x5x1x1\tcache_v_l2 (view) (copy of Vcur-2)",
    "N\t0\t4\t1900\t900\tMUL_MAT\tGEMMINI\t32000x1x1x1\tresult_output",
    "E\t0\t-1\t2000\t950\t-\t-\t-\t-",
    "T\t0\t29892\t2000\t950\t-\t-\t-\t,",
    "S\t1\t-1\t3000\t1000\t-\t-\t-\t-",
    "N\t1\t0\t3300\t1200\tMUL_MAT\tGEMMINI\t288x1x1x1\tQcur-0",
    "E\t1\t-1\t3500\t1300\t-\t-\t-\t-",
    "T\t1\t727\t3500\t1300\t-\t-\t-\t\\tthere",
]) + "\n"


def block(final_tick, cycles, commands):
    return ("---------- Begin Simulation Statistics ----------\n"
            f"simFreq 1000000000000\nfinalTick {final_tick}\nsimTicks {cycles * 1000}\n"
            f"system.clk_domain.clock 1000\nsystem.gemmini.commands {commands}\n"
            "system.gemmini.modelFaults 0\n")


STATS = block(4_000_000, 4000, 0) + block(5_000_000, 1000, 3) + block(5_500_000, 500, 1)

# Step 0 starts at tick 4e6 (4 us); node Qcur-0 covers cycles 1100..1400,
# i.e. 4.1..4.4 us. One EXECUTE command, one per-command DMA read span
# (4 requests, 256 B) and one fence wait fall inside it.
TRACE = [
    {"ph": "M", "name": "thread_name", "tid": 3, "args": {"name": "EXECUTE"}},
    {"ph": "X", "tid": 3, "name": "COMPUTE_PRELOADED", "ts": 4.2, "dur": 0.1, "args": {}},
    {"ph": "b", "tid": 5, "id": 1, "name": "DMA_READ", "ts": 4.12,
     "args": {"bytes": 256, "requests": 4, "mean_latency_us": 0.01}},
    {"ph": "e", "tid": 5, "id": 1, "name": "DMA_READ", "ts": 4.16},
    {"ph": "X", "tid": 16, "name": "FENCE_WAIT", "ts": 4.25, "dur": 0.05},
]


class LlamaBreakdownTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "r.tsv").write_text(RECORDS)
        (self.dir / "stats.txt").write_text(STATS)
        (self.dir / "trace.json").write_text(json.dumps(TRACE))

    def run_breakdown(self, trace=True):
        return lb.breakdown(self.dir / "r.tsv", self.dir / "stats.txt",
                            self.dir / "trace.json" if trace else None)

    def test_node_times_add_up_to_the_step(self):
        r = self.run_breakdown(trace=False)
        prefill = r["steps"][0]
        self.assertAlmostEqual(sum(n["us"] for n in prefill["nodes"]), prefill["us"])
        self.assertAlmostEqual(prefill["us"], 1.0)
        self.assertAlmostEqual(prefill["record_vs_block"], 0.0)
        self.assertEqual(sum(n["insts"] for n in prefill["nodes"]), 450)
        self.assertEqual(prefill["nodes"][-1]["op"], "SAMPLE")
        self.assertEqual(prefill["nodes"][-1]["cycles"], 100)

    def test_kinds_and_layers(self):
        nodes = self.run_breakdown(trace=False)["steps"][0]["nodes"]
        self.assertEqual([(n["kind"], n["layer"]) for n in nodes],
                         [("attn_norm", 0), ("Qcur", 0), ("MUL_MAT@CPU", 0), ("cache_v", 2),
                          ("result_output", None), ("SAMPLE", None)])

    def test_extra_stats_dump_is_skipped(self):
        # A SIGUSR1 dump between the pre-ROI block and step 0.
        (self.dir / "stats.txt").write_text(block(4_000_000, 4000, 0) + block(4_000_200, 200, 0)
                                             + block(5_000_000, 1000, 3) + block(5_500_000, 500, 1))
        steps = self.run_breakdown(trace=False)["steps"]
        self.assertEqual([s["gemmini_commands"] for s in steps], [3, 1])
        self.assertAlmostEqual(steps[0]["record_vs_block"], 0.0)

    def test_trace_split_inside_a_node(self):
        q = self.run_breakdown()["steps"][0]["nodes"][1]
        self.assertAlmostEqual(q["npu_busy_us"], 0.14)
        self.assertAlmostEqual(q["waits_us"]["FENCE_WAIT"], 0.05)
        self.assertEqual(q["gemmini_commands"], 1)
        self.assertEqual(q["EXECUTE"]["commands"], 1)
        self.assertAlmostEqual(q["EXECUTE"]["us"], 0.1)
        self.assertEqual(q["LOAD"]["commands"], 0)
        self.assertEqual((q["DMA_READ"]["bytes"], q["DMA_READ"]["requests"]), (256, 4))
        self.assertAlmostEqual(q["DMA_READ"]["us"], 0.04)
        self.assertEqual(q["dma_bytes"], 256)

    def test_tokens_and_report(self):
        r = self.run_breakdown()
        self.assertEqual([s["token"] for s in r["steps"]], [(29892, ","), (727, "\tthere")])
        self.assertEqual([s["phase"] for s in r["steps"]], ["prefill", "decode"])
        report = lb.markdown(r)
        self.assertIn("## Ops, decode (mean per token)", report)
        self.assertIn("| result_output |", report)
        self.assertIn("execute us (n)", report)

    def test_timeline(self):
        r = self.run_breakdown()
        r["records_path"] = str(self.dir / "r.tsv")
        t = lb.timeline(r, self.dir / "stats.txt", self.dir / "trace.json")
        # Step 0 starts at 4 us, step 1 at 5 us (its own stats block), in us from the ROI start.
        self.assertEqual(t["steps"], [[0.0, 1.0, "prefill 0"], [1.0, 1.5, "decode 1"]])
        self.assertEqual([l[2] for l in t["layers"]], ["L0", "L2", "LM head", "sample", "L0", "sample"])
        self.assertEqual(t["nodes"][1][:3], [0.1, 0.4, "Qcur"])
        self.assertEqual(t["lanes"]["EXECUTE"], [[0.2, 0.3]])
        self.assertEqual(t["lanes"]["waits"], [[0.25, 0.3]])
        self.assertEqual(t["lanes"]["npu"], [[0.12, 0.16], [0.2, 0.3]])
        self.assertNotIn([0.1, 0.4], t["lanes"]["cpu"])
        self.assertEqual(t["dma"], [[0, 256]])
        self.assertEqual(t["dma_write"], [])
        self.assertEqual(t["lane_commands"], {"LOAD": [], "EXECUTE": [1], "STORE": []})

    def test_function_stages(self):
        # A quantize_activation call from PreparationCache::prepare, through two callees, until
        # prepare runs again; ticks are ps, so 4120000 is 4.12 us (0.12 us after the ROI start).
        (self.dir / "ftrace").write_text("\n".join([
            " (0)", "4000000: main (110000)",
            "4110000: _ZN4ggml3npu6quants16PreparationCache7prepareE (10000)",
            "4120000: _ZN4ggml3npu6quants19quantize_activationEPK11ggml_tensor (10000)",
            "4130000: _ZN4ggml3npu6quants3act6tensor8quantizeE (20000)",
            "4150000: memset (10000)",
            "4160000: _ZN4ggml3npu6quants3act6tensor8quantizeE (10000)",
            "4170000: _ZN4ggml3npu6quants16PreparationCache7prepareE (30000)",
            "4200000: main",
        ]))
        r = self.run_breakdown()
        r["records_path"] = str(self.dir / "r.tsv")
        t = lb.timeline(r, self.dir / "stats.txt", self.dir / "trace.json", self.dir / "ftrace")
        [(start, end, top)] = t["stages"]["quantize"]
        self.assertEqual((start, end), (0.12, 0.17))
        self.assertEqual(top[0][0], "ggml::npu::quants::act::tensor::quantize")
        self.assertAlmostEqual(top[0][1], 0.03)
        self.assertEqual({name for name, _ in top[1:]}, {"ggml::npu::quants::quantize_activation", "memset"})

    def test_too_few_stats_blocks(self):
        (self.dir / "stats.txt").write_text(block(5_000_000, 1000, 3))
        with self.assertRaises(SystemExit):
            self.run_breakdown(trace=False)


if __name__ == "__main__":
    unittest.main()
