"""Exercise the CLI with contract-v1 replicas, never the live measurement tree."""

import gzip
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from datetime import UTC, datetime
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = Path(__file__).resolve().parent.name

from . import launch, model_contract
from . import rocket_gate as gate
from . import run_cpu
from . import ws_stream

H = gate.digest(b"synthetic")
V2 = gate.digest(b"pred-init-v2")
VERSION = "pred-init-v2"
PRED_CONV = "measure/step-14/pred/bm/conv_rect/rows/conv_rect/gemmini_conv/0/record.json"
FRONT_CONV = PRED_CONV.replace("step-14/pred", "step-15/front")
COMMIT = "1" * 40
FIXTURES = gate.C / "fixtures"
RV64 = {r["id"]: r["output_sha256"] for r in gate.table(
    (gate.C / "kernels/expected-rv64-v1.tsv").read_text(), ("id", "output_sha256"))}


class Contract(unittest.TestCase):
    def test_model_identity_content_boundary(self) -> None:
        files = {
            "gem5": H, "llama.cpp": H, "sdk": H, "simulator/bridge/gem5/rocc_frontend.cc": H,
            "simulator/npu/src/model.cc": H, "docker/build-gem5.sh": H, "docker/gem5-dev.Dockerfile": H,
            "configs/soc/riscv_gemmini_se.py": H, "configs/soc/gemmini_options.py": H,
            "workloads/gemmini-tests/Makefile": H, "workloads/gemmini-tests/calib_cpu.c": H,
            "workloads/gemmini-tests/calibration/cpu/probes.S": H,
            "workloads/gemmini-tests/calibration/kernels/manifest.tsv": H,
            "workloads/gemmini-tests/calibration/run_cpu.py": H,
            "workloads/gemmini-tests/calibration/rocket_gate.py": H,
            "workloads/gemmini-tests/calibration/compare.py": H,
        }
        inputs = {"image": H, "toolchain": H, "inventory": H, "contract": H, "inputs": H}
        baseline = model_contract.content_id(files, inputs)
        changed = gate.digest(b"synthetiC")
        for name in files:
            with self.subTest(name=name):
                self.assertNotEqual(baseline, model_contract.content_id(files | {name: changed}, inputs))
        for name in inputs:
            with self.subTest(name=name):
                self.assertNotEqual(baseline, model_contract.content_id(files, inputs | {name: changed}))
        for name in ("app/studio/ui/js/model.js", "docs/studio/index.md", "README.md",
                     "workloads/gemmini-tests/calibration/paper/render.py",
                     "workloads/gemmini-tests/calibration/README.md",
                     "workloads/gemmini-tests/calibration/rocket-v2.json"):
            with self.subTest(name=name):
                self.assertEqual(baseline, model_contract.content_id(files | {name: changed}, inputs))

    def test_fma_format_requires_unique_route_and_correct_dependency(self) -> None:
        classes = {"opClasses": []}
        single = dict(opClasses=classes, mask=3 << 25, match=0, suppress=False,
                      extraCommitLat=0, extraAssumedLat=1)
        double = dict(single, match=1 << 25, extraAssumedLat=3)
        reject = dict(single, mask=0, suppress=True)
        pipe = dict(opClasses=classes, issueLat=1, opLat=3)
        s = dict(pipe, timings=[single, reject])
        d = dict(pipe, timings=[double, reject])
        core: gate.Row = {"executeFuncUnits": {"funcUnits": [s, d]}}
        gate.check_fp_formats(core)
        for collision in ([dict(single, mask=0), reject], [reject, single], [single]):
            s["timings"] = collision
            with self.assertRaisesRegex(ValueError, "S/D format"):
                gate.check_fp_formats(core)
        s["timings"] = [single, reject]
        double["extraAssumedLat"] = 1
        with self.assertRaisesRegex(ValueError, "fmt=1"):
            gate.check_fp_formats(core)

    def test_predictor_requires_packet_history_and_rocket_capacities(self) -> None:
        gate.check_predictor({"branchPred": PREDICTOR})
        local = {"type": "LocalBP", "localPredictorSize": 512, "localCtrBits": 1}
        changes: list[tuple[gate.Row, str]] = [
            (dict(conditionalBranchPred=local), "no packet history: LocalBP"),
            (dict(conditionalBranchPred=None), "no packet history: none"),
            (dict(rocketPackets=False), "no packet history"),
            (dict(conditionalBranchPred=dict(gate.obj(PREDICTOR["conditionalBranchPred"]), historyBits=0)),
             "BHT geometry"),
            (dict(btb={"type": "SimpleBTB", "numEntries": 28, "associativity": 28}), "BTB capacity"),
            (dict(btb={"type": "RocketBTB", "numEntries": 32, "associativity": 32}), "BTB capacity"),
            (dict(ras={"numEntries": 16, "rocketStack": True}), "RAS capacity"),
            (dict(ras={"numEntries": 6, "rocketStack": False}), "RAS capacity"),
            (dict(indirectBranchPred={"type": "SimpleIndirectPredictor"}), "separate indirect"),
        ]
        for change, reason in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                gate.check_predictor({"branchPred": PREDICTOR | change})

    def test_equal_history_does_not_hide_squashed_target_installation(self) -> None:
        miss = [0x80400168, 0, None, None]
        install = ["install", 0x80400160, 0, 0x80400168]
        rtl: gate.Row = dict(responses=[miss], mutations=[install])
        gate.btb_order(rtl, dict(responses=[miss], mutations=[install]), "history_alias")
        for bad in (dict(responses=[[0x80400168, 1, 25, 0x80400170]]),
                    dict(mutations=[["install", 0x80400168, 25, 0x80400170], install]),
                    dict(mutations=[["install", 0x80400160, 1, 0x80400168]]),
                    dict(mutations=[["install", 0x80400160, 0, 0x80400170]]),
                    dict(mutations=[["invalidate", 0x80400160, 0, None]])):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "BTB"):
                gate.btb_order(rtl, rtl | bad, "history_alias")

    def test_indirect_exception_requires_each_physical_victim(self) -> None:
        state = dict(pc=0x1000, history=0, bht="0"*512, stack=[0]*6,
                     bits=94483951, ways=[[i*4, 0, 1, 1] for i in range(28)])
        for size in (64, 128):
            pcs = [0x1004 + 16*i + j for i in range(size) for j in (0, 4, 12)]
            misses = [[pc, 0, None, None, 10*i] for i, pc in enumerate(pcs[1::3])]
            rtl: gate.Row = dict(initial=state, pcs=pcs, responses=misses, mutations=[])
            writes: list[list[object]] = []
            bits = 94483951
            for i, pc in enumerate(pcs[1::3]):
                victim = gate.plru(bits)
                writes.append(["install", pc, victim, pc+8, 10*i+6, i])
                bits = gate.plru(bits, victim)
            self.assertEqual(writes[0][2], 20)
            def check(events: list[list[object]]) -> None:
                gate.checked_btb_window(f"indirect/{size}", rtl, dict(rtl, mutations=events), True)

            check(writes)
            for index, bad in enumerate(("invalidate", 0, 21, 0)):
                changed = writes[0].copy()
                changed[index] = bad
                with self.subTest(size=size, field=index), self.assertRaises(ValueError):
                    check([changed, *writes[1:]])
            for events in (writes[1:], [writes[0], *writes], [writes[1], writes[0], *writes[2:]]):
                with self.subTest(size=size, length=len(events)), self.assertRaises(ValueError):
                    check(events)

    def test_history_free_index_is_rejected_from_observed_alias(self) -> None:
        def event(i: int, h: int, index: int) -> gate.Row:
            return dict(pc=0x80400168, pc_ordinal=i, window=64, branch_history=[h, index, i, 0])

        rtl = [event(0, 128, 346), event(1, 0, 90)]
        gate.check_alias(rtl, [event(0, 128, 346), event(1, 0, 90)], True)
        for folded in (True, False):
            with self.subTest(folded=folded), self.assertRaisesRegex(ValueError, "observed 90/90"):
                gate.check_alias(rtl, [event(0, 128, 90), event(1, 0, 90)], folded)

    def test_diagnostic_version_is_sealed_at_predictor_step(self) -> None:
        self.assertEqual(gate.OWNED[14], ("measure/step-14", f"measure/{VERSION}"))
        self.assertEqual(gate.STAGES[f"version-{VERSION}"], 14)
        self.assertEqual(gate.PRODUCED[14], (f"@/reference-{VERSION}.json", f"@/rtl-reference-{VERSION}.tsv"))

    def test_late_muldiv_write_follows_independent_alu_writes(self) -> None:
        def write(tick: int) -> gate.Row:
            return dict(window=64, wb=[tick], events=[[tick, "wb", 0xffffffffffffffff]])

        self.assertEqual(gate.completion_order([write(12), write(10), write(11)]), [1, 2, 0])
        with self.assertRaisesRegex(ValueError, "simultaneous integer WB"):
            gate.completion_order([write(10), write(10)])

    def test_divider_cannot_issue_on_an_independent_port(self) -> None:
        def unit(*ops: str) -> gate.Row:
            return {"opClasses": {"opClasses": [{"opClass": op} for op in ops]}}

        shared = unit("IntMult", "IntDiv")
        divider = unit("IntDiv")
        gate.check_muldiv({"executeFuncUnits": {"funcUnits": [unit("IntAlu"), shared]}})
        for units in ([unit("IntMult"), divider], [shared, divider], [shared, shared]):
            with self.subTest(units=units), self.assertRaisesRegex(ValueError, "share one"):
                gate.check_muldiv({"executeFuncUnits": {"funcUnits": units}})

    def test_retry_keeps_predecessor_and_current_outputs_separate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _ = fixture(root)
            run = root / "retries/11/212cada9-0bfd-4bd6-9503-659fc1f75290/run"
            run.mkdir(parents=True)
            judge = gate.Judge(run, root / "calibration")
            for ref in ("nodes/10.json", "judged/step-10/result.json"):
                self.assertEqual(judge.path(ref), root / ref)
            for ref in ("measure/step-11", "judged/step-11/result.json", "task-11"):
                self.assertEqual(judge.path(ref), run / ref)
            with self.assertRaisesRegex(ValueError, "seal: missing nodes/10.json"):
                judge.verify_seals(11)
            result = run / "judged/step-11/result.json"
            put(root / "task-11-rocket-cpu-calibration.json",
                dict(next_allowed=True, step=dict(path=str(result))))
            adopted = gate.Judge(root, root / "calibration")
            self.assertEqual(adopted.path("judged/step-11/result.json"), result)
            self.assertEqual(adopted.path("measure/step-11/snapshot"), run / "measure/step-11/snapshot")
            self.assertEqual(adopted.path("measure/step-12"), root / "measure/step-12")

    def test_subword_rule_must_precede_general_load(self) -> None:
        classes = {"opClasses": [{"opClass": "MemRead"}]}
        general = dict(mask=0, match=0, extraCommitLat=0, extraAssumedLat=1,
                       suppress=False, opClasses=classes)
        narrow = dict(general, mask=0x207f, match=3, extraAssumedLat=2)
        timings = [narrow, general]
        unit = dict(opClasses=classes, opLat=1, timings=timings)
        core: gate.Row = {"executeFuncUnits": {"funcUnits": [unit]}}
        gate.check_load_bypass(core)
        timings.reverse()
        with self.assertRaisesRegex(ValueError, "LB/LH bypass"):
            gate.check_load_bypass(core)
        timings.reverse()
        narrow["extraAssumedLat"] = 1
        with self.assertRaisesRegex(ValueError, "LB/LH bypass"):
            gate.check_load_bypass(core)

    def test_tsi_uses_verified_rtl_pair_only_for_candidate_bm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "rtl" / "probe"
            image.parent.mkdir()
            _ = image.write_bytes(b"RTL runtime")
            inventory: gate.Row = {"rtl/probe": gate.digest(b"RTL runtime")}
            for name in ("step-10", "step-11", "step-14", "step-15", "step-28", "candidate"):
                self.assertEqual(run_cpu.tsi_image(root, inventory, "probe", "bm", name), image)
            _ = image.write_bytes(b"wrong runtime")
            with self.assertRaisesRegex(ValueError, "changed TSI ELF"):
                run_cpu.tsi_image(root, inventory, "probe", "bm", "step-10")
            for mode, name in (("bm", "old"), ("bm", "step-9"), ("se", "candidate"),
                               ("plain", "candidate"), ("bm", "smoke")):
                self.assertIsNone(run_cpu.tsi_image(root, inventory, "probe", mode, name))

    def test_frozen_contract(self) -> None:
        tracked = gate.digest((FIXTURES / "contract-v1.json").read_bytes())
        self.assertEqual(tracked, gate.LOCK)
        # An evidence tree is optional and never supplies the test inputs.
        if evidence := os.environ.get("E"):
            original = Path(evidence) / "inputs/contract-v1.json"
            if original.is_file():
                self.assertEqual(tracked, gate.digest(original.read_bytes()))


def put(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(value if isinstance(value, str) else gate.encode(value) + "\n")


def fixture(root: Path) -> gate.Judge:
    source = root / "calibration"
    source.mkdir()
    # Use the actual checkout for the independent baseline-to-HEAD Git diff.
    (source / "model_contract.py").symlink_to(gate.C / "model_contract.py")
    for file in ("ws_stream.py", "launch.py", "cpu/region_check.py", "cpu/test_probes.py",
                 "kernels/extract.py", "kernels/test_kernels.py"):
        (source / file).parent.mkdir(exist_ok=True)
        _ = shutil.copyfile(gate.C / file, source / file)
    put(source / "carry-forward.tsv", gate.tsv([], gate.CARRY))
    for file in ("compare.py", "rocket_gate.py", "rtl_output.py", "gemmini-gates.tsv", *gate.HISTORY):
        _ = shutil.copyfile(gate.C / file, source / file)
    (root / "inputs").mkdir()
    for file in ("contract-v1.json", "frozen.sha256"):
        _ = shutil.copyfile(FIXTURES / file, root / "inputs" / file)
    inventory = root / "elf/inventory.json"
    put(root / "inputs/tests/bareMetalC/mvin_mvout.c", "#define N 8")
    put(inventory, {"image": model_contract.IMAGE, "files": {}})
    receipt = root / "task-26-rocket-cpu-calibration.json"
    put(receipt, {"elf_root": str(inventory.parent), "inventory_sha256": model_contract.sha(inventory)})
    put(root / "nodes/26.json", {"sha256": model_contract.sha(receipt)})
    j = gate.Judge(root, source)
    probes = [dict(id=g, group=g, **{"C-row": "C14" if g == "cache" else "C2"},
                   operands="x", N=64, metric="repeated", gate=int(g != "cache"), rtl_locator="a:1")
              for g in (*gate.GROUPS, "mixed")]
    put(source / "cpu/probes.tsv", gate.tsv(probes, gate.strings(j.contract["probes"])))
    _ = shutil.copyfile(gate.C / "cpu/minor_signals.py", source / "cpu/minor_signals.py")
    (source / "kernels").mkdir(exist_ok=True)
    for file in ("manifest.tsv", "expected-rv64-v1.tsv"):
        _ = shutil.copyfile(gate.C / "kernels" / file, source / "kernels" / file)
    j.manifests_cpu()
    images = {f"{mode}/{t}": H for mode in ("bm", "rtl", "se")
              for t in j.dev | j.held | gate.HELD | j.control | gate.GEM}
    put(inventory, {"image": model_contract.IMAGE, "files": images})
    proof = root / "task-6/elf-proof/regions.json"
    put(proof, {k: dict(rtl=4096, bm=4096, se=4096, length=128, roi_sha256=H,
                        input_sha256=j.kernels[k]["inputs_sha256"] if k in j.kernels else H,
                        output_sha256=RV64.get(k, H)) for k in j.manifests})
    put(root / "task-6-rocket-cpu-calibration.json", dict(elf_root=str(root / "original")))
    gate.change(receipt, inventory_sha256=model_contract.sha(inventory), regions_sha256=model_contract.sha(proof))
    gate.change(root / "nodes/26.json", sha256=model_contract.sha(receipt))
    return j


def runner(root: Path, dest: Path, argv: list[str]) -> None:
    script = ("export TZ=UTC; " if any(a.startswith("--dump-config=") for a in argv) else "") + launch.GUEST
    args = [str(root / "bin/docker"), "run", "--rm", "--name", "diollama-llama-cpu-123"]
    for item in (str(model_contract.ROOT), argv[0], argv[-1]):
        args.extend(["-v", f"{item}:{item}:ro"])
    args.extend(["-v", f"{dest}:{dest}", "-w", str(dest), model_contract.IMAGE, "bash", "-ec", script, "guest"])
    put(dest / "runner.log", "")
    put(dest / "runner.command.json", dict(argv=args + argv, exit=0, log_sha256=gate.digest(b"")))


def console(folder: Path, guest: bytes, build: str) -> None:
    wall = 20 if build == "rtl" else 19
    header = b"[UART] UART0 is here (stdin/stdout).\n"
    footer = (f"- /{build}/TestDriver.v:158: Verilog $finish\n"
              "- S i m u l a t i o n   R e p o r t: Verilator 5.046 2026-02-28\n"
              f"- Verilator: $finish at 430us; walltime {wall}.244 s; speed 21.341 us/s\n"
              f"- Verilator: cpu {wall}.135 s on 1 threads; allocated 10 MB\n").encode()
    _ = (folder / "rtl.log.stdout").write_bytes(header + guest + footer)
    _ = (folder / "rtl.log.host").write_bytes(header + footer)
    gate.change(folder / "run.json", rtl_stdout_sha256=gate.digest(header + guest + footer),
                rtl_host_sha256=gate.digest(header + footer))


PREDICTOR: gate.Row = {
    "rocketPackets": True, "indirectBranchPred": None,
    "btb": {"type": "RocketBTB", "numEntries": 28, "associativity": 28},
    "ras": {"numEntries": 6, "rocketStack": True},
    "conditionalBranchPred": {"type": "RocketBHT", "numEntries": 512, "counterBits": 1,
                              "historyBits": 8, "hashHistory": True}}


def collect(j: gate.Judge, base: str, names: set[str], miss: str = "resadd", *,
            revisit: gate.Revisit | None = None, times: dict[str, int] | None = None) -> None:
    mode = base.split("/")[-1]
    scope = f"measure/{base}"
    build = base.split("/")[0]
    htif = gate.uses_htif(build, mode, base.split("/")[1])
    snapshot = j.root / "measure" / ("candidate/dev" if build == "candidate" else build) / "snapshot"
    if (htif or build == "candidate") and not snapshot.exists():
        rom = run_cpu.CONFIG.with_name("rocket_bootrom.hex").read_text()
        put(snapshot / "rocket_bootrom.hex", rom)
        put(snapshot / "rocket_htif.py", "synthetic")
        for executable in ("gem5.fast", "gem5.opt"):
            put(snapshot / executable, "synthetic")
        if build == "candidate":
            for file in ("rocket_htif.py", "gemmini_options.py", run_cpu.CONFIG.name):
                _ = shutil.copyfile(run_cpu.CONFIG.with_name(file), snapshot / file)
        put(snapshot / "inputs.json", {"riscv_gemmini_se.py": H,
            **{p.name: run_cpu.digest(p) for p in snapshot.iterdir()}})
    start = 101
    if scope in gate.PARENTS:
        node = j.root / f"nodes/{gate.PARENTS[scope]}.json"
        start = gate.integer(run_cpu.load(node)["completed_ns"]) + 1
        if revisit is None:
            revisit = gate.Revisit(gate.digest(node.read_bytes()), scope)
    origin = model_contract.git("rev-parse", "HEAD") if build == "candidate" else COMMIT
    content = model_contract.model_id(j.origin, origin) if build == "candidate" else ""
    for t in sorted(names):
        path = f"measure/{base}/{t}"
        folder = j.root / path
        cpu = t in j.manifests
        probe = t in j.probes
        keys: list[gate.Key] = [(t, j.probes[t]["metric"] if probe else "cycles", 0)] if cpu else [k for k in j.gates if k[0] == t]
        args = ["sim", "--cpu", "minor", "--num-cores", "1", "--clock", "1GHz"]
        if mode in ("bm", "se"):
            args.append("--rocket")
        if mode == "bm":
            args.append("--bare-metal")
        if "/ws/" in base:
            args.extend(["--gemmini-dataflow", "ws"])
        if "/align-" in base:
            args.extend(["--rocket-align", "0x1000", "0x1000", "0x80"])
        config: gate.Row = {"system": {"clk_domain": {"clock": [1000]},
                             "cpu": [{"type": "BaseMinorCPU", "dcache": {"mshrs": 1, "demand_mshr_reserve": 0},
                                      "icache": {"mshrs": 1}, "executeMaxAccessesInMemory": 2,
                                      "branchPred": PREDICTOR}],
                             "l2cache": {"assoc": 8, "size": 524288, "mshrs": 32 if base.startswith("old/dev") else 10}}}
        if build == "candidate" and mode == "bm":
            config["full_system"] = True
            system = gate.obj(config["system"])
            system["workload"] = dict(auto_reset_vect=True, reset_vect=0, bootloader=t)
            gate.obj(system["l2cache"]).update(tsi_image="", boot_rom=False, tohost=0)
            gate.obj(gate.single_cpu(system)["icache"])["replacement_policy"] = dict(
                type="RocketTsiRP", instruction=True, initial_state=1)
        if htif:
            args.extend(["--calibration-htif", "--calibration-tsi", t])
            config["full_system"] = True
            system = gate.obj(config["system"])
            system["workload"] = dict(auto_reset_vect=False, reset_vect=0x10040, bootloader=t)
            gate.obj(system["l2cache"]).update(tsi_image=t, boot_rom=True)
            if build != "candidate":
                gate.obj(gate.single_cpu(system)["icache"])["replacement_policy"] = dict(boot_rom=True)
        elf = j.root / "elf" / ("rtl" if htif else "se" if mode == "plain" else mode) / t
        if build == "old" and mode == "bm":
            original = (j.root / ("original" if cpu else "elf")) / "bm" / t
            put(original, "synthetic")
            args.append(str(original))
            gate.obj(config["system"])["workload"] = dict(bootloader=str(original))
        if build == "candidate" or (build == "old" and mode == "plain"):
            put(elf, "synthetic")
            args[0] = str(snapshot / "gem5.fast")
            args.insert(5, "--caches")
            args[8:8] = ["--mem-size", "2GiB", "--iocache-latency", "1"]
            system = gate.obj(config["system"])
            config["full_system"] = mode == "bm"
            system.update(gemmini=dict(dataflow="ws" if "/ws/" in base else "both", precision="int8",
                                       trace_file="", trace_dma_requests=False),
                          mem_ranges=["2147483648:4294967296" if mode == "bm" else "0:2147483648"],
                          iocache=dict(tag_latency=1, data_latency=1, response_latency=1))
            core = gate.single_cpu(system)
            core["executeRocketMemory"] = mode != "plain"
            if mode == "bm":
                gate.obj(system["workload"])["bootloader"] = str(elf)
                if htif:
                    system.update(run_cpu.load(FIXTURES / "htif-devices.json"))
                    args[-1] = str(elf)
                    gate.obj(system["l2cache"]).update(tsi_image=str(elf), tohost=0x80001000)
            else:
                if build == "old":
                    args.append(str(elf))
                core["workload"] = [dict(cmd=[str(elf)], executable="", cwd="/tmp/tmp.1234")]
                gate.obj(system["l2cache"]).update(tsi_image="", boot_rom=False, tohost=0)
        put(folder / "config.json", config)
        image = V2 if base == f"{VERSION}/probes/rtl" else H
        common: gate.Row = {"schema": 1, "mode": mode, "clock_hz": 10**9, "argv": args, "exit": 0, "commit": COMMIT,
                  "fast_sha256": H, "config_sha256": gate.digest((folder / "config.json").read_bytes()),
                  "elf_sha256": image, "manifest_sha256": j.manifests.get(t, gate.GATES)}
        if revisit:
            common.update(started_ns=start, P_sha256=run_cpu.digest(run_cpu.CONFIG) if content else H)
            if build == "candidate":
                common.update(commit=origin, model_content_id=content, opt_sha256=H)
            if htif:
                common.update(mode="htif", rom_sha256=gate.ROM_SHA256,
                              htif_sha256=run_cpu.digest(snapshot / "rocket_htif.py"), poll_ticks=290000)
            common[revisit.field] = revisit.parent
            if mode == "bm" and scope != gate.STRUCTURE:
                common["tsi_sha256"] = image
            dump = revisit.dump(t, start, common)
            args[1:1] = ["-re", f"--outdir={folder}", f"--dump-config={dump}", "config.py"]
            args.append(str(elf) if content else t)
            put(folder / dump, "[root]\nfull_system=true\n")
            put(folder / "runner.log", "")
            put(folder / "runner.command.json", dict(argv=["guest", *args], exit=0, log_sha256=gate.digest(b"")))
            if content:
                args[4] = str(run_cpu.CONFIG)
                runner(j.root, folder, args)
            put(folder / "simerr.txt", ("MSIP posted at 1024000\n" if htif else "") +
                ("DIOLLAMA aligned at 0x1000 with 0 L2 fills @ tick 1000\n" if "/align-" in base else ""))
        out: list[str] = []
        files: list[str] = []
        identity: gate.Row = {}
        for _, m, i in keys:
            value = 80 if mode == "bm" and t == miss and (probe or j.gates.get((t, m, i))) else 100
            if times and t in times:
                value = times[t]
            row: gate.Row = dict(common, test=t, metric=m, ordinal=i, cycles=value, run_ref=path + "/run.json",
                       group=j.probes[t]["group"] if probe else "kernel" if cpu else "gemmini",
                       split=j.kernels[t]["split"] if t in j.kernels else "held" if t in gate.HELD else "dev",
                       input_sha256=j.kernels[t]["inputs_sha256"] if t in j.kernels else H,
                       output_sha256=RV64.get(t, H), roi_sha256=image, counter_start=0, counter_stop=value)
            if probe and m == "repeated":
                row.update(counter_start_64=0, counter_stop_64=100, cycles_64=100,
                           counter_start_128=0, counter_stop_128=200, cycles_128=200)
                out.extend([f"RAW {t} 64 0 100 100", f"RAW {t} 128 0 200 200"])
                put(folder / "trace.jsonl", {"pc": 123, "pc_ordinal": 0, "instruction": "006383b3", "operand_ready": 1,
                    "issue": [1], "memory_response": None, "wb": [4], "branch_history": [0],
                    "events": [[1, "issue", 1], [4, "wb", 1]]})
                if build in ("step-15", "step-28") and j.probes[t]["group"] in ("pred", "front"):
                    if build == "step-15":
                        put(j.root / f"task-15/rtl/{t}/trace.jsonl", run_cpu.load(folder / "trace.jsonl"))
                    old = j.root / gate.ORDER_PROOF / t
                    order = folder.parents[1] / "order" / t
                    proof = run_cpu.load(old / "proof.json")
                    events = run_cpu.load(old / "btb.json")
                    put(order / "proof.json", dict(proof, executed=V2, tsi=V2))
                    put(order / "btb.json", dict(events, bm=[dict(gate.obj(w), writes=[])
                        for w in gate.array(events["bm"])]))
                if base == "step-14/pred/bm" and j.probes[t]["group"] in ("pred", "front"):
                    order = j.root / gate.ORDER_PROOF / t
                    manifest = j.root / f"measure/{VERSION}/manifest.json"
                    spec = gate.obj(gate.obj(run_cpu.load(manifest)["probes"])[t])
                    states = [dict(pc=0x80400000 + pc, bht="0"*512, history=0, stack=list(range(6)),
                                   bits=0, ways=[[i*4, 128, 1, 0] for i in range(28)])
                              for pc in (316, 508) for _ in range(3)]
                    put(order / "proof.json", dict(manifest=gate.digest(manifest.read_bytes()), fast=H,
                        config=H, images=spec["images"], rtl=states, bm=states))
                    windows = [dict(pcs=[123], initial=state, responses=[[123, 0, None, None, 2]],
                                    directions=[], mutations=[["install", 123, 2, 456, 3]]) for state in states[2::3]]
                    put(order / "btb.json", dict(rtl=windows, bm=windows))
                    if j.probes[t]["group"] == "pred":
                        for side in ("bm", "rtl"):
                            event = run_cpu.load(folder / "trace.jsonl")
                            put(order / f"{side}.jsonl", "".join(gate.encode(dict(event, pc_ordinal=i,
                                window=k, instruction="0000006f", branch_history=[])) + "\n"
                                for i, k in enumerate((64, 128))))
            if cpu:
                if revisit and not probe:
                    out.append(f"COUNTERS {t} 0 {value}")
                out.extend([f"CALIB {t} {value}", f"CHECK {t} {row['output_sha256']}"])
                if not revisit or (t in j.kernels and mode != "plain"):
                    put(folder / "regions.json", {"pages": [[4096, 8192]], "branch_indices": [1],
                                                  "instruction_count": 16, "seed": 1, "warmup": 1})
            elif m in ("gemmini_cycles", "cpu_cycles"):
                out.extend(["Starting " + m.split("_")[0], f"Cycles taken: {value}"])
            else:
                out.append(f"CALIB {m} {value}")
            ref = path + ("" if len(keys) == 1 else f"/rows/{t}/{m}/{i}") + "/record.json"
            files.append(ref)
            if not cpu:
                row.update(dict.fromkeys(gate.IDENTITY))
                row["null_reasons"] = dict.fromkeys(gate.IDENTITY, "legacy delta")
            if revisit and cpu:
                identity = {k: row[k] for k in gate.IDENTITY}
            else:
                if revisit:
                    row.update(counter_start=None, counter_stop=None,
                               null_reasons=dict.fromkeys((*gate.IDENTITY, "counter_start", "counter_stop"), "legacy delta"))
                put(j.root / ref, row)
        text = "\n".join(out) + "\n"
        put(folder / "stdout.txt", text)
        cause = "semi:ADP_Stopped_ApplicationExit" if mode == "bm" else "exiting with last active thread context"
        if revisit:
            stamp = datetime.fromtimestamp(start // 10**9, UTC).strftime("%b %e %Y %H:%M:%S")
            tick = 3000000 if htif else 300000
            if htif:
                cause = "HTIF"
                put(folder / "guest.bin", text)
                put(folder / "htif.tsv", "tick\toperation\tvalue\n0\ttohost\t0x80001000\n"
                    "0\tfromhost\t0x80001040\n290000\trequest\t0x80002000\n910000\twrite\t1\n"
                    f"1200000\trequest\t0x80002000\n1820000\twrite\t{len(text)-1}\n"
                    "2690000\trequest\t0x1\n3000000\texit\t0\n")
            put(folder / "simout.txt", f"gem5 started {stamp}\n"
                f"command line: {shlex.join(args)}\n\n"
                "info: Standard input is not a terminal, disabling listeners.\n" + text +
                f"Exiting @ tick {tick} because {cause} (code 0)\n")
            put(folder / "stats.txt", f"simTicks {tick}\nfinalTick {tick}\nsimFreq 1000000000000\n"
                "system.clk_domain.clock 1000\nsystem.cpu.numCycles 300\nsystem.gemmini.modelFaults 0\n"
                "---------- End Simulation Statistics   ----------\n")
            if content and ((t in j.kernels and mode != "plain") or (t in gate.WS and ws_stream.collect_stream(scope))):
                kind = "diagnostic" if cpu else "observer"
                observer = folder / kind
                replay = [str(snapshot / "gem5.opt"), "-re", args[2] + "/" + kind]
                observed = run_cpu.load(folder / "config.json")
                if cpu:
                    replay.extend([*launch.REGION, *args[3:]])
                    tracefile = observer / "execution.log"
                    put(tracefile, "Translating: 0x1000->0x1000\ncpu 0x1000 : rdcycle\n"
                                   "cpu 0x1004 : beq\ncpu 0x1008 : rdcycle\n")
                    put(folder / "regions.json", run_cpu.regions.runtime(tracefile, 4096, 128, mode))
                else:
                    replay.extend([*ws_stream.FLAGS, args[4], *ws_stream.TRACE, *args[5:]])
                    gate.obj(gate.obj(observed["system"])["gemmini"]).update(
                        trace_file="commands-trace.json", trace_dma_requests=True)
                runner(j.root, observer, replay)
                put(observer / "config.json", observed)
                put(observer / "simout.txt", (folder / "simout.txt").read_text().replace(
                    shlex.join(args), shlex.join(replay)))
                for file in ("simerr.txt", "stats.txt", *(gate.HTIF_OUTPUTS if htif else ())):
                    _ = shutil.copyfile(folder / file, observer / file)
            if t in gate.WS and ws_stream.collect_stream(scope):
                observer = folder / "observer"
                stats = ((folder / "stats.txt").read_text() + "system.gemmini.commands 1\n"
                         "system.cpu.commitStats0.committedInstType::No_OpClass 1\n"
                         "system.gemmini.dmaReadBytes 16\nsystem.gemmini.dmaWriteBytes 0\n")
                put(folder / "stats.txt", stats)
                put(observer / "stats.txt", stats)
                with gzip.open(observer / "cpu.gz", "wt") as trace:
                    _ = trace.write("1000: system.gemmini: cmd 1 funct 0 rs1 4 rs2 0\n"
                                    "1000: system.cpu: T0 : 0xc : rocc_post : IntAlu :\n"
                                    "4000: system.cpu: T0 : 0x10 : fence iorw, iorw : No_OpClass :\n")
                put(observer / "commands-trace.json", [dict(ph="X", name="CONFIG", args=dict(command_id=1))] + [
                    dict(ph=ph, cat="dma", id=1, name="DMA_READ", ts=ts,
                         args=dict(command_id=1, bytes=16, address=123)) for ph, ts in (("b", .002), ("e", .003))])
                put(folder / "commands.json", ws_stream.reduce_stream(observer, text, stats))
            if htif:
                common.update(transcript_sha256=run_cpu.digest(folder / "htif.tsv"),
                              stats_sha256=run_cpu.digest(folder / "stats.txt"))
                if not cpu:
                    for file in files:
                        gate.change(j.root / file, **common)
            if cpu:
                run_cpu.record(j, folder, common, identity)
            else:
                # Retain the synthetic identities required by the matching RTL fixture.
                put(folder / "run.json", dict(common, id=t, rows=files, functional=True,
                                             stdout_sha256=gate.digest(text.encode())))
            run_cpu.capture(revisit, folder)
            continue
        put(folder / "run.json", dict(common, id=t, rows=files, functional=True,
                                     stdout_sha256=gate.digest(text.encode())))
        if mode == "rtl":
            put(folder / "rtl.log", "RTL_EXIT=0\n")
            console(folder, text.encode(), base.split("/")[0])
        else:
            put(folder / "simout.txt", text + f"Exiting @ tick 42 because {cause} (code 0)\n")
            put(folder / "stats.txt", "system.gemmini.modelFaults 0\n")
    if revisit:
        put(j.root / f"{scope}.json", revisit.manifest())


class Comparison(unittest.TestCase):
    def __init__(self, methodName: str = "runTest"):
        super().__init__(methodName)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root: Path = Path(tmp.name)
        self.j: gate.Judge = fixture(self.root)

    def cli(self, command: str, code: int = 0) -> gate.Row:
        proc = subprocess.run([sys.executable, "-I", str(self.j.source / "compare.py"), "--rocket",
                               str(self.root), *command.split()], check=False, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, code, (command, proc.stdout, proc.stderr))
        obj = gate.decode(proc.stdout)
        self.assertEqual(obj["exit"], code)
        print(command, proc.stdout.strip(), flush=True)
        return obj

    def control(self, cmd: str, status: int, reason: str | None = None) -> dict[str, gate.Row]:
        result = self.cli(cmd, status)
        self.assertIn("cases", result)
        cases = {name: gate.obj(case) for name, case in gate.obj(result["cases"]).items()}
        for case in cases.values():
            self.assertEqual(case["exit"], status)
            if reason:
                self.assertIn(reason, gate.string(case["error"]))
        return cases

    def test_structure_has_its_own_abi_and_never_supplies_timings(self) -> None:
        j = self.j
        self.assertEqual(run_cpu.selection(j, "structure", "bm"), j.dev)
        self.assertNotIn("structure", gate.CANDIDATE)
        self.assertFalse(gate.uses_htif("candidate", "bm", "structure"))
        self.assertTrue(gate.uses_htif("candidate", "bm", "dev"))
        for group, bad in (("dev", "bm"), ("structure", "htif")):
            base = f"measure/candidate/{group}/bm"
            self.assertEqual(gate.PARENTS[base], 28)
            path = self.root / base / "int/run.json"
            put(path, {**dict.fromkeys(j.columns("program_run", "fields"), H), "schema": 1,
                       "id": "int", "mode": bad, "clock_hz": 10**9, "exit": 0, "functional": True,
                       "commit": COMMIT, "argv": ["sim"]})
            with self.assertRaisesRegex(ValueError, "run identity"):
                _ = j.program(base, "int")

    def test_stock_exact_43_plus_one_only(self) -> None:
        names = run_cpu.selection(self.j, "stock", "se")
        self.assertEqual(len(names), 44)
        self.assertIn("rocc_backpressure", names)
        self.assertEqual(gate.digest(("\n".join(sorted(names)) + "\n").encode()),
                         "09394d3357ebfa937c4f7a09c9fa4d313d96bbfda8cbd50b1f3926daf732bca0")
        with self.assertRaisesRegex(ValueError, "stock is SE only"):
            _ = run_cpu.selection(self.j, "stock", "bm")

    def test_stock_rejects_masked_failure(self) -> None:
        from . import stock
        with self.assertRaisesRegex(ValueError, "stock runner"):
            _ = stock.verify("aligned", self.root, "aligned exit=1\nPASSED 1/1\n")
        with self.assertRaisesRegex(ValueError, "stock runner"):
            _ = stock.verify("aligned", self.root, "aligned exit=0\naligned exit=0\nPASSED 1/1\n")

    def test_structure_environment_is_not_a_cache_or_cpu_exception(self) -> None:
        for path in ("/system/cpu/0/icache/replacement_policy/type", "/system/l2cache/type",
                     "/system/mem_ctrl/dram/tCK", "/system/cpu/0/branchPred/type",
                     "/system/cpu/0/mmu/pma_checker/uncacheable/0"):
            with self.subTest(path=path):
                self.assertFalse(gate.loader_difference(path, "1", "2"))

    def test_legacy_and_determinism(self):
        result = self.cli("legacy")
        self.assertEqual(result["old"], "27/31")
        self.assertEqual(result["documented"], "26/28")
        self.assertEqual(result["misses"], ["resadd", "tiled_matmul_ws_At"])
        self.assertEqual(result, self.cli("legacy"))

    def test_unrounded_edges(self):
        for tol in (5, 10):
            for sign in (-1, 1):
                for extra in (0, 1):
                    value = 10000 + sign * (tol * 100 + extra)
                    r = gate.ratio(("x", "cycles", 0), 10000, value, True, tol)
                    self.assertEqual(r["passed"], extra == 0)
        for value, ok in ((94, False), (95, True), (105, True), (106, False)):
            self.assertEqual(gate.stats([gate.ratio(("x", "cycles", 0), 100, value, True, 10)] * 8)
                             ["geomean_pass"], ok)
        mean = gate.stats([gate.ratio(("x", "cycles", 0), 100, n, True) for n in (80, 125)])["geomean_pct"]
        if not isinstance(mean, float):
            self.fail("geomean must be a number")
        self.assertAlmostEqual(mean, 0)

    def test_malformed_evidence(self):
        j = self.j
        collect(j, "rtl/all/rtl", {"mem", "mvin_mvout"})
        path = self.root / "measure/rtl/all/rtl/mem"
        record = path / "record.json"
        row = gate.decode(record.read_text())
        for k, v in (("cycles", 0), ("cycles", 1.5), ("cycles", True), ("cycles", "NaN"),
                     ("counter_stop_128", 201), ("ordinal", 1), ("run_ref", "wrong")):
            put(record, {**row, k: v})
            with self.assertRaises(ValueError):
                _ = j.program("measure/rtl/all/rtl", "mem")
        put(record, row)
        run = gate.decode((path / "run.json").read_text())
        for files in ([], gate.strings(run["rows"]) * 2):
            put(path / "run.json", dict(run, rows=files))
            with self.assertRaisesRegex(ValueError, "rows"):
                _ = j.program("measure/rtl/all/rtl", "mem")
        put(path / "run.json", run)
        put(path / "rtl.log", "SUCCESS\nRTL_EXIT=1\n")
        with self.assertRaisesRegex(ValueError, "RTL_EXIT"):
            _ = j.program("measure/rtl/all/rtl", "mem")
        put(path.parent / "mvin_mvout/record.json", row)
        with self.assertRaisesRegex(ValueError, "rows"):
            _ = j.program("measure/rtl/all/rtl", "mvin_mvout")
        put(j.source / "cpu/probes.tsv", "bad\theader\n")
        self.assertIn("header", gate.string(self.cli("reference", 2)["error"]))

    def test_aggregate_64_is_not_a_repeated_probe(self):
        self.j.probes["int"]["metric"] = "aggregate"
        row = {"test": "int", "group": "int", "cycles": 13, "counter_start": 5,
               "counter_stop": 18, "output_sha256": H}
        text = f"CALIB int 13\nCHECK int {H}\n"
        self.j.counters(row, text)
        with self.assertRaisesRegex(ValueError, "CALIB"):
            self.j.counters(row, text + "CALIB int 13\n")

    def test_cpu_count_must_be_one(self) -> None:
        self.baseline()
        self.steps()
        path = self.root / "measure/candidate/dev/bm/int"
        config = gate.decode((path / "config.json").read_bytes())
        system = gate.obj(config["system"])
        cores = gate.array(system["cpu"])
        for count in (0, 2):
            with self.subTest(count=count):
                system["cpu"] = cores * count
                put(path / "config.json", config)
                for file in ("run.json", "record.json"):
                    gate.change(path / file, config_sha256=gate.digest((path / "config.json").read_bytes()))
                self.assertIn("system.cpu", gate.string(self.cli("probes", 2)["error"]))

    def test_rv64_libm_rejects_host_checksums(self) -> None:
        for op in ("ggml_vec_soft_max_f32", "ggml_compute_forward_rope_flt", "ggml_vec_silu_f32"):
            for length in (896, 2048):
                name = f"{op}_{length}"
                spec = self.j.kernels[name]
                for host, output in ((True, spec["expected_sha256"]), (False, RV64[name])):
                    with self.subTest(kernel=name, output=output):
                        row: gate.Row = {
                            "test": name, "split": spec["split"], "input_sha256": spec["inputs_sha256"],
                            "output_sha256": output, "cycles": 10, "counter_start": 0, "counter_stop": 10,
                            "mode": "rtl",
                        }
                        text = f"CALIB {name} 10\nCHECK {name} {output}\n"
                        if host:
                            with self.assertRaisesRegex(ValueError, "kernel checksum"):
                                self.j.counters(row, text)
                        else:
                            self.j.counters(row, text)

    def test_single_failure_hidden_by_average(self):
        j = self.j
        self.baseline()
        self.steps(times={min(j.train): 111})
        result = self.cli("train", 1)
        self.assertEqual(result["passed"], 7)
        self.assertTrue(result["geomean_pass"])

    def test_full_chain(self):
        j = self.j
        for name in ("rtl", "rtl-rebuild"):
            collect(j, f"{name}/all/rtl", gate.GEM | gate.HELD | set(j.manifests))
        self.assertEqual(self.cli("reference")["historical_rows"], 60)
        bad = self.control("reference --control bad-reference", 2)
        for case, reason in (("clock", "clock"), ("silent", "functional exit"),
                             ("zero", "invalid integer"), ("overwrite", "refusing overwrite")):
            self.assertIn(reason, gate.string(bad[case]["error"]))
        collect(j, "old/dev/bm", j.dev)
        collect(j, "old/train/se", j.train)
        collect(j, "old/control/plain", j.control)
        self.assertEqual(self.cli("baseline")["B0"], 27)
        wrong = self.control("baseline --control wrong-model", 2)
        for case, reason in (("clock", "clock"), ("fast", "mixed builds"), ("plain", "wrong model")):
            self.assertEqual(wrong[case]["error"], reason)
        self.steps(controls=True)
        _ = self.cli("probes")
        self.assertEqual(self.cli("train")["geomean_pct"], 0)
        cancelled = self.control("train --control cancelled-errors", 1)["pair"]
        self.assertEqual(cancelled["passed"], 6)
        self.assertTrue(cancelled["geomean_pass"])
        self.check_sealed_access("probes", "gemmini --stage dev", "gemmini-dev")
        self.assertEqual(self.cli("gemmini --stage dev")["passed"], 27)
        self.assertEqual(self.control("gemmini --stage dev --control lost-pass", 1)["lost"]["passed"], 26)
        self.model()
        _ = self.control("freeze --control unmapped", 2, "unmapped")
        self.assertFalse((self.root / "freeze.json").exists())
        self.assertFalse((self.root / "judged/freeze").exists())
        self.assertFalse(any((self.root / "task-16/controls").rglob("freeze.json")))
        _ = self.cli("freeze")
        self.training()
        self.assertEqual(self.cli("parity train")["passed"], 8)
        self.assertEqual(self.control("parity train --control one-cycle", 1)["delta"]["passed"], 7)
        wrong = self.control("parity train --control wrong-image", 2)
        for case, reason in (("byte", "pair identity"), ("fast", "mixed builds"), ("page", "page color")):
            self.assertIn(reason, gate.string(wrong[case]["error"]))
        self.ws("resadd")
        _ = self.control("gemmini --control ws-os", 2, "OS mixing")
        self.assertIn("coverage", self.missing_held())
        self.holdout()
        self.assertEqual(self.cli("parity held")["passed"], 12)
        self.assertEqual(self.cli("held")["historical"], 60)
        _ = self.control("held --control no-parity", 2, "parity-held")
        self.assertEqual(self.control("held --control large-error", 0)["large"]["max_abs_pct"], 900)
        _ = self.cli("seal")
        _ = self.control("seal --control changed-split", 2, "split")
        _ = (self.root / "fast").write_bytes(b"synthetic")
        command = f"qualify --binary {self.root}/fast --measure {self.root}/measure/candidate"
        summary = self.root / "sealed/summary.json"
        original = summary.read_bytes()
        changed = gate.decode(original)
        held = gate.obj(gate.obj(changed["judgments"])["held"])
        held["passed"] = gate.integer(held["passed"]) + 1
        put(summary, changed)
        self.assertEqual(self.cli(command, 2)["error"], "seal: changed sealed/summary.json")
        self.assertFalse((self.root / "judged/qualify").exists())
        _ = summary.write_bytes(original)
        self.check_sealed_access("held", command, "qualify")
        rebuild = self.cli(command)
        self.assertTrue(rebuild["qualified"])
        self.assertEqual(rebuild["added"], 0)
        _ = self.control("qualify --control stale-build", 2, "stale build")
        self.assertEqual(gate.digest((self.root / "inputs/contract-v1.json").read_bytes()), gate.LOCK)

    def check_sealed_access(self, stage: str, command: str, target: str) -> None:
        log = self.root / "access.jsonl"
        original = log.read_bytes()
        row, = (r for r in map(gate.decode, original.splitlines())
                if r["stage"] == stage and r["exit"] == 0 and not r["control"] and r["mode"] == "judge")
        actual = gate.string(row["output_sha256"]).encode()
        self.assertEqual(original.count(actual), 1)
        _ = log.write_bytes(original.replace(actual, gate.digest(b"unrelated output").encode()))
        self.assertEqual(self.cli(command, 2)["error"], "seal: changed access.jsonl")
        self.assertFalse((self.root / "judged" / target).exists())
        _ = log.write_bytes(original)

    def model(self) -> None:
        j = self.j
        collect(j, "candidate/structure/bm", j.dev)
        put(self.root / "rtl/chipyard/Test.scala", "class Test")
        entry = dict.fromkeys(j.columns("structure"), "evidence")
        entry.update(config_path="", diff_hunk="", rtl_path_line="rtl/chipyard/Test.scala:1")
        changes: dict[tuple[str, str, str], str] = {}
        for t in sorted(j.dev):
            configs = [gate.leaves(j.obj(f"{base}/{t}/config.json"))
                       for base in ("measure/old/dev/bm", gate.STRUCTURE, gate.CANDIDATE)]
            for i, label in enumerate(("C14", "nonstructural")):
                left, right = configs[i:i+2]
                for pointer in sorted(left.keys() | right.keys()):
                    a, b = left.get(pointer, ""), right.get(pointer, "")
                    if a != b:
                        if i or pointer == "/system/workload/bootloader":
                            label_for_path = "nonstructural"
                        elif pointer.startswith("/system/cpu/0/icache/"):
                            label_for_path = "C13"
                        elif pointer.startswith("/system/l2cache/"):
                            label_for_path = label
                        elif pointer.startswith("/system/iocache/"):
                            label_for_path = "C15"
                        elif pointer.startswith("/system/gemmini/"):
                            label_for_path = "C17"
                        elif pointer.endswith("/executeRocketMemory"):
                            label_for_path = "C12"
                        else:
                            label_for_path = "C18"
                        changes[pointer, a, b] = label_for_path
        mapping = [dict(entry, config_path=k, before=a, after=b, **{"C-row": label})
                   for (k, a, b), label in changes.items()]
        hunks = model_contract.source_hunks()
        self.assertTrue(hunks)
        mapping.extend(dict(entry, diff_hunk=hunk, **{"C-row": f"C{i % 18 + 1}"})
                       for i, hunk in enumerate(hunks))
        put(self.root / "task-16/structure.tsv", gate.tsv(mapping, j.columns("structure")))
        put(self.root / "task-16/model.json", {"hunks": hunks, "gitlink": model_contract.git("rev-parse", "HEAD:gem5"),
                                              "P_sha256": run_cpu.digest(run_cpu.CONFIG), "upstream": "RTL",
                                              "hardware": {"cores": 1}, "limitations": ["synthetic"]})

    def training(self) -> None:
        self.step_node(16, 104)
        collect(self.j, "candidate/train/se", self.j.train)
        collect(self.j, "candidate/control/plain", self.j.control)
        for mode in ("bm", "se"):
            collect(self.j, f"candidate/align-train/{mode}", self.j.train, miss="")

    def holdout(self, times: dict[str, int] | None = None) -> None:
        self.step_node(18, 108)
        collect(self.j, "candidate/held/bm", self.j.held | gate.HELD)
        collect(self.j, "candidate/held/se", self.j.held)
        for mode in ("bm", "se"):
            collect(self.j, f"candidate/align-held/{mode}", self.j.held, times=times if mode == "se" else None)

    def ws(self, miss: str) -> None:
        self.step_node(17, 106)
        collect(self.j, "candidate/gem-train/bm", gate.GEM, miss)
        for group in ("ws/bm", "ws/se", "ws-control/se"):
            collect(self.j, "candidate/" + group, gate.WS, miss)
        self.assertEqual(len(gate.array(self.cli("gemmini")["ws_delta_cycles"])), 21)
        cases = self.control("gemmini --control swapped-pass", 1)
        self.assertEqual([cases[n]["passed"] for n in ("swap", "drop")], [27, 26])
        self.assertEqual(len(gate.array(cases["swap"]["lost"])), 1)

    def baseline(self, miss: str = "resadd") -> None:
        for build in ("rtl", "rtl-rebuild"):
            collect(self.j, build + "/all/rtl", gate.GEM | gate.HELD | set(self.j.manifests))
        _ = self.cli("reference")
        collect(self.j, "old/dev/bm", self.j.dev, miss)
        collect(self.j, "old/train/se", self.j.train)
        collect(self.j, "old/control/plain", self.j.control)
        self.assertEqual(self.cli("baseline")["B0"], 27)

    def development(self, miss: str = "resadd") -> None:
        self.baseline(miss)
        self.steps(miss=miss)
        self.model()
        for command in ("probes", "train", "gemmini --stage dev"):
            _ = self.cli(command)

    def test_review_launch_and_observer(self) -> None:
        name = "tiled_matmul_ws_perf"
        for group, fault in (("structure/bm", "D1"), ("ws/se", "F1"), ("ws-control/se", "F3"),
                             ("ws/se", "F2"), ("ws-control/se", "F2")):
            with self.subTest(fault=fault, group=group), tempfile.TemporaryDirectory() as tmp:
                j = fixture(Path(tmp))
                base = "measure/candidate/" + group
                put(j.root / f"nodes/{gate.PARENTS[base]}.json", dict(completed_ns=100))
                collect(j, "candidate/" + group, {name})
                path = f"{base}/{name}"
                folder = j.root / path
                run = j.obj(path + "/run.json")
                args = gate.strings(run["argv"])
                _ = j.program(base, name)
                if fault in ("D1", "F1"):
                    config = j.obj(path + "/config.json")
                    system = gate.obj(config["system"])
                    if fault == "D1":
                        wrong = j.root / "elf/rtl" / name
                        put(wrong, "substituted")
                        old = shlex.join(args)
                        args[-1] = str(wrong)
                        gate.obj(system["workload"])["bootloader"] = str(wrong)
                        put(folder / "simout.txt", (folder / "simout.txt").read_text().replace(old, shlex.join(args)))
                        cmd = j.obj(path + "/runner.command.json")
                        gate.change(folder / "runner.command.json", argv=[*gate.strings(cmd["argv"])[:-1], args[-1]])
                    else:
                        gate.obj(system.setdefault("gemmini", {}))["dataflow"] = "both"
                    put(folder / "config.json", config)
                    for ref in [path + "/run.json", *gate.strings(run["rows"])]:
                        gate.change(j.root / ref, argv=args, config_sha256=run_cpu.digest(folder / "config.json"))
                    with self.assertRaisesRegex(ValueError, "ELF|dataflow"):
                        _ = j.program(base, name)
                else:
                    obs = folder / "observer"
                    j.check_stream(path, args)
                    if fault == "F3":
                        cmd = run_cpu.load(obs / "runner.command.json")
                        argv = gate.strings(cmd["argv"])
                        argv[argv.index("-re")-1] = "/not/the/observer"
                        gate.change(obs / "runner.command.json", argv=argv)
                    else:
                        with gzip.open(obs / "cpu.gz", "ab") as trace:
                            _ = trace.write(b"5000: system.cpu: T0 : 0x14 : fence rw, rw : No_OpClass :\n")
                        for directory in (folder, obs):
                            stats = directory / "stats.txt"
                            key = "system.cpu.commitStats0.committedInstType::No_OpClass"
                            put(stats, "\n".join(l for l in stats.read_text().splitlines()
                                                 if not l.startswith(key)) + f"\n{key} 3\n")
                        put(folder / "commands.json", ws_stream.reduce_stream(
                            obs, (folder / "stdout.txt").read_text(), (obs / "stats.txt").read_text()))
                    with self.assertRaisesRegex(ValueError, "observer|retired|fence"):
                        j.check_stream(path, args)

    def test_review_stock_identity(self) -> None:
        path = self.root / "inputs/tests/bareMetalC/mvin_mvout.c"
        put(path, "#define N 8")
        head = model_contract.git("rev-parse", "HEAD")
        before = model_contract.model_id(self.root, head)
        put(path, "#define N 7")
        self.assertNotEqual(before, model_contract.model_id(self.root, head))

    def test_review_structure(self) -> None:
        self.development()
        path = self.root / "task-16/structure.tsv"
        model = self.root / "task-16/model.json"
        fields = self.j.columns("structure")
        mapping = gate.table(path.read_text(), fields)
        hunks = gate.strings(run_cpu.load(model)["hunks"])
        for case in ("D2", "D3", "source", "label", "optional"):
            with self.subTest(case=case):
                rows = [r.copy() for r in mapping]
                row = next(r for r in rows if r["config_path"] == "/system/l2cache/mshrs")
                if case == "D2":
                    row["C-row"] = "nonstructural"
                    for k in ("rtl_path_line", "transform", "realized_setting", "counterexample", "residual"):
                        row[k] = ""
                elif case == "D3":
                    rows = [r for r in rows if not r["diff_hunk"].startswith("configs/soc/rocket_htif.py ")]
                elif case == "label":
                    row["C-row"] = "C13"
                elif case == "optional":
                    next(r for r in rows if r["C-row"] == "nonstructural")["rtl_path_line"] = "rtl/chipyard/Missing.scala:12"
                else:
                    row["rtl_path_line"] = "rtl/chipyard/Test.scala:2"
                gate.change(model, hunks=[h for h in hunks if case != "D3" or not h.startswith("configs/soc/rocket_htif.py ")])
                put(path, gate.tsv(rows, fields))
                check = gate.Judge(self.root, self.j.source)
                check.manifests_cpu()
                with self.assertRaisesRegex(ValueError, "structure|hunk|source|nonstructural"):
                    _ = check.freeze()

    def test_recheck_observer(self) -> None:
        base = "candidate/ws/se"
        name = "mvin_mvout"
        put(self.root / "nodes/17.json", dict(completed_ns=100))
        collect(self.j, base, {name})
        ref = f"measure/{base}/{name}"
        args = gate.strings(self.j.obj(ref + "/run.json")["argv"])
        self.j.check_stream(ref, args)
        folder = self.root / ref / "observer"
        output = folder / "simout.txt"
        original = output.read_text()
        put(output, "gem5 started Jan  1 1960 00:00:00\n" + original.partition("\n")[2])
        with self.subTest(case="stale"), self.assertRaisesRegex(ValueError, "observer start"):
            self.j.check_stream(ref, args)
        put(output, original)
        config = folder / "config.json"
        saved = config.read_text()
        changed = run_cpu.load(config)
        gate.obj(gate.single_cpu(gate.obj(changed["system"]))["dcache"])["mshrs"] = 8
        put(config, changed)
        with self.assertRaisesRegex(ValueError, "D-cache"):
            self.j.check_stream(ref, args)
        put(config, saved)
        trace = folder / "commands-trace.json"
        put(trace, trace.read_text().replace('"CONFIG"', '"FLUSH"'))
        with self.subTest(case="label"), self.assertRaisesRegex(ValueError, "command label"):
            self.j.check_stream(ref, args)

    def test_recheck_stock_ticks(self) -> None:
        from . import stock
        config = dict(full_system=False, system=dict(cpu=[dict(type="BaseMinorCPU", dcache=dict(mshrs=8))],
                      clk_domain=dict(clock=[1000]), mem_ranges=["0:2147483648"],
                      iocache=dict(tag_latency=50, data_latency=50, response_latency=50),
                      gemmini=dict(precision="int8", dataflow="both", dma=dict(peer="system.iocache.cpu_side"))))
        put(self.root / "config.json", config)
        for a, b, c in ((1000, 1000, 1000), (2000, 1000, 1000), (1000, 2000, 1000), (1000, 1000, 2000)):
            put(self.root / "stats.txt", f"simTicks {a}\nfinalTick {b}\nsystem.gemmini.modelFaults 0\n")
            put(self.root / "simout.txt", f"Exiting @ tick {c} because exiting with last active thread context (code 0)\n")
            log = "mvin_mvout exit=0\nPASSED 1/1\n"
            if a == b == c:
                self.assertEqual(stock.verify("mvin_mvout", self.root, log), c)
                bad = run_cpu.load(self.root / "config.json")
                gate.obj(gate.single_cpu(gate.obj(bad["system"]))["dcache"])["mshrs"] = 1
                put(self.root / "config.json", bad)
                with self.subTest(case="stock"), self.assertRaisesRegex(ValueError, "stock configuration"):
                    _ = stock.verify("mvin_mvout", self.root, log)
                put(self.root / "config.json", config)
            else:
                with self.subTest(ticks=(a, b, c)), self.assertRaisesRegex(ValueError, "ticks"):
                    _ = stock.verify("mvin_mvout", self.root, log)

    def test_recheck_structure_identity(self) -> None:
        put(self.root / "nodes/28.json", dict(completed_ns=100))
        for name in ("mem", "tiled_matmul_ws_perf"):
            collect(self.j, "candidate/structure/bm", {name})
            folder = self.root / gate.STRUCTURE / name
            _ = self.j.program(gate.STRUCTURE, name)
            ref = self.root / gate.strings(run_cpu.load(folder / "run.json")["rows"])[0]
            row = run_cpu.load(ref)
            for field in ("roi_sha256", "input_sha256"):
                with self.subTest(name=name, field=field):
                    put(ref, {**row, field: V2})
                    with self.assertRaisesRegex(ValueError, field):
                        _ = self.j.program(gate.STRUCTURE, name)
                    put(ref, row)

    def test_recheck_missing_device(self) -> None:
        with self.assertRaisesRegex(ValueError, "loader device"):
            _ = gate.loader_devices({"system": {}})

    def test_mapping_uses_realized_operations(self) -> None:
        # Exercise the freeze mapping phase independently of launch collection.
        # Deliberately change the order of the ports and of the MulDiv timings.
        j = self.j
        j.dev = {"example"}
        j.builds["candidate"] = (H, H)
        p = "/system/cpu/0/"
        pool = p + "executeFuncUnits/funcUnits/"

        def ops(*names: str) -> gate.Row:
            return {"opClasses": [{"opClass": name} for name in names]}

        def timing(name: str, word: int, *classes: str) -> gate.Row:
            return dict(description=name, match=word, mask=0xfe00707f, extraAssumedLat=3, opClasses=ops(*classes))

        units = [
            dict(opClasses=ops("FloatAdd", "FloatMultAcc"), timings=[timing("FMA", 0, "FloatMultAcc")]),
            dict(opClasses=ops("IntDiv", "IntMult"), opLat=3, timings=[
                timing("DIV", 0x02004033), timing("MULW", 0x0200003b), timing("REMU", 0x02007033)]),
            dict(opClasses=ops("MemRead"), timings=[timing("LW/LWU/LD", 0x2003, "MemRead")]),
            dict(opClasses=ops("IntAlu"), opLat=3, cantForwardFromFUIndices=[1],
                 timings=[timing("JALR", 0x67), timing("Int", 0)]),
            dict(opClasses=ops("SimdPredAlu"), opLat=3),
            dict(opClasses=ops("InstPrefetch", "System"), opLat=1),
            dict(opClasses=ops("SimdAdd", "FloatAdd"), opLat=6),
        ]
        core = dict(executeFuncUnits=dict(funcUnits=units), fetch2InputBufferSize=5, decodeInputWidth=1,
                    branchPred=dict(rocketPackets=True, indirectBranchPred=None),
                    icache=dict(mshrs=1), dcache=dict(mshrs=1, wait_for_last_grant=True))
        image = str(self.root / "example")
        current = dict(system=dict(cpu=[core], workload=dict(bootloader=image),
                                  l2cache=dict(assoc=8), l2bus=dict(width=16),
                                  mem_ctrl=dict(command_window=8, dram=dict(tCL=10)), iocache=dict(tag_latency=1)))
        wrong = {
            pool+"0/timings/0/extraAssumedLat": ("C7", "C5"),
            pool+"1/timings/0/extraAssumedLat": ("C6", "C2"),
            pool+"1/timings/1/extraAssumedLat": ("C5", "C7"),
            pool+"1/timings/2/extraAssumedLat": ("C6", "C5"),
            pool+"1/opLat": ("C5", "C7"),
            pool+"2/timings/0/extraAssumedLat": ("C4", "C2"),
            pool+"3/opLat": ("C2", "C6"),
            pool+"3/timings/0/extraAssumedLat": ("C3", "C5"),
            pool+"3/cantForwardFromFUIndices/0": ("C3", "C2"),
            pool+"4/opLat": ("C7", "C2"), pool+"5/opLat": ("C2", "C7"),
            pool+"6/opLat": ("C7", "C5"),
            p+"fetch2InputBufferSize": ("C8", "C4"), p+"decodeInputWidth": ("C1", "C8"),
            p+"branchPred/rocketPackets": ("C8", "C11"),
            p+"branchPred/indirectBranchPred": ("C9", "C10"),
            p+"icache/mshrs": ("C13", "C16"), p+"dcache/mshrs": ("C12", "C16"),
            p+"dcache/wait_for_last_grant": ("C16", "C12"),
            "/system/l2cache/assoc": ("C14", "C16"), "/system/l2bus/width": ("C15", "C16"),
            "/system/mem_ctrl/command_window": ("C15", "C16"),
            "/system/mem_ctrl/dram/tCL": ("C16", "C15"), "/system/iocache/tag_latency": ("C15", "C17"),
        }
        # Keep unrelated leaves equal. Change just the submitted owner in each subtest.
        old = gate.decode(gate.encode(current))
        for pointer in wrong:
            keys = pointer.strip("/").split("/")
            parent: object = old
            for k in keys[:-1]:
                parent = gate.array(parent)[int(k)] if k.isdigit() else gate.obj(parent)[k]
            if keys[-1].isdigit():
                gate.array(parent)[int(keys[-1])] = 0
            else:
                gate.obj(parent)[keys[-1]] = 0
        old_system = gate.obj(old["system"])
        _ = old_system.pop("workload")
        old_units = gate.array(gate.obj(gate.single_cpu(old_system)["executeFuncUnits"])["funcUnits"])
        # A deleted rule on what is now the SIMD port belongs to the
        # old multiply unit. Neither its slot nor the new unit owns it.
        gate.obj(old_units[6]).update(opClasses=ops("IntMult"), timings=[timing("Mul", 0)])
        wrong[pool+"6/timings/0/extraAssumedLat"] = ("C5", "C7")
        paths = [f"{base}/example" for base in ("measure/old/dev/bm", gate.STRUCTURE, gate.CANDIDATE)]
        htif = gate.decode(gate.encode(current))
        gate.obj(htif["system"]).update(run_cpu.load(FIXTURES / "htif-devices.json"))
        for path, cfg in zip(paths, (old, current, htif), strict=True):
            j.runs[path] = dict(argv=[image], commit=COMMIT, elf_sha256=H, P_sha256=H)
            put(self.root / path / "config.json", cfg)
        put(self.root / "measure/candidate/dev/snapshot/inputs.json", {"gem5.opt": H})
        put(self.root / "rtl/Map.scala", "class Map")
        hunks = model_contract.source_hunks()
        put(self.root / "task-16/model.json", dict(hunks=hunks, gitlink=model_contract.git("rev-parse", "HEAD:gem5"), P_sha256=H))
        entry = dict.fromkeys(j.columns("structure"), "test")
        entry.update(config_path="", diff_hunk="", rtl_path_line="rtl/Map.scala:1")
        rows = [dict(entry, diff_hunk=h, **{"C-row": f"C{i%18+1}"}) for i, h in enumerate(hunks)]
        for a, b in ((old, current), (current, htif)):
            left, right = gate.leaves(a), gate.leaves(b)
            for k in left.keys() | right.keys():
                if left.get(k) != right.get(k):
                    if k in wrong:
                        label = wrong[k][0]
                    elif k.startswith(pool+"6/timings/"):
                        label = "C5"
                    elif k.startswith(pool+"6/opClasses/"):
                        label = "C7"
                    else:
                        label = "C18" if a is old else "nonstructural"
                    rows.append(dict(entry, config_path=k, before=left.get(k, ""), after=right.get(k, ""),
                                     **{"C-row": label}))
        def judge() -> None:
            put(self.root / "task-16/structure.tsv", gate.tsv(rows, j.columns("structure")))
            _ = j.freeze()
        with patch.object(j, "collect", return_value={"example": True}), patch.object(j, "prior"):
            judge()
            shared = next(r for r in rows if r["config_path"] == pool+"1/opLat")
            shared["C-row"] = "C6"
            judge()
            shared["C-row"] = "C5"
            for pointer, (right_label, wrong_label) in wrong.items():
                row = next(r for r in rows if r["config_path"] == pointer)
                row["C-row"] = wrong_label
                with self.subTest(pointer=pointer), self.assertRaisesRegex(ValueError, "structure label"):
                    judge()
                row["C-row"] = right_label

    def test_recheck_plain_cache(self) -> None:
        self.plain_cache_change(None)

    def test_silent_plain_cache(self) -> None:
        self.plain_cache_change("mvin_mvout")

    def test_silent_candidate_cache(self) -> None:
        collect(self.j, "rtl/all/rtl", {"mvin_mvout", "mvin_scale"})
        for role in ("dev/bm", "structure/bm", "gem-train/bm", "ws/se", "ws/bm",
                     "ws-control/se", "held/bm"):
            with self.subTest(role=role):
                name = "mvin_scale" if role == "held/bm" else "mvin_mvout"
                base = "measure/candidate/" + role
                put(self.root / f"nodes/{gate.PARENTS[base]}.json", dict(completed_ns=100))
                collect(self.j, "candidate/" + role, {name})
                folder = self.root / base / name
                self.assertEqual(self.j.program(base, name), {})
                cfg = run_cpu.load(folder / "config.json")
                gate.obj(gate.single_cpu(gate.obj(cfg["system"]))["dcache"])["mshrs"] = 8
                put(folder / "config.json", cfg)
                gate.change(folder / "run.json", config_sha256=run_cpu.digest(folder / "config.json"))
                with self.assertRaisesRegex(ValueError, "D-cache"):
                    _ = self.j.program(base, name)

    def plain_cache_change(self, name: str | None) -> None:
        self.development()
        _ = self.cli("freeze")
        self.training()
        base = "measure/candidate/control/plain"
        folder = self.root / base
        target = folder / (name or max(self.j.control))
        if name:
            self.assertEqual(run_cpu.load(target / "run.json")["rows"], [])
        cfg = run_cpu.load(target / "config.json")
        gate.obj(gate.single_cpu(gate.obj(cfg["system"]))["dcache"])["mshrs"] = 8
        put(target / "config.json", cfg)
        for file in (["run.json"] if name else ["run.json", "record.json"]):
            gate.change(target / file, config_sha256=run_cpu.digest(target / "config.json"))
        chain = gate.Revisit(run_cpu.digest(self.root / "nodes/16.json"), base)
        for name in sorted(self.j.control):
            path = folder / name
            run = run_cpu.load(path / "run.json")
            args = gate.strings(run["argv"])
            dump = chain.dump(name, gate.integer(run["started_ns"]), run)
            old = args[3].removeprefix("--dump-config=")
            if old != dump:
                (path / old).rename(path / dump)
                for file in ("run.json", "runner.command.json", "simout.txt", "record.json"):
                    if (path / file).exists():
                        put(path / file, (path / file).read_text().replace(old, dump))
            run_cpu.capture(chain, folder / name)
        put(folder.with_suffix(".json"), chain.manifest())
        self.assertIn("plain config", gate.string(self.cli("parity train", 2)["error"]))

    def test_hunks_are_not_self_attested(self) -> None:
        self.baseline()
        self.steps()
        for command in ("probes", "train", "gemmini --stage dev"):
            _ = self.cli(command)
        self.model()
        # A model and map that agree with each other are not a Git diff.
        path = self.root / "task-16/model.json"
        gate.change(path, hunks=[])
        table = self.root / "task-16/structure.tsv"
        put(table, "\n".join(line for line in table.read_text().splitlines()
                             if not line.split("\t")[2] or line.startswith("C-row\t")) + "\n")
        self.assertIn("code hunk", gate.string(self.cli("freeze", 2)["error"]))
        self.assertFalse((self.root / "freeze.json").exists())

    def test_forged_train_cannot_freeze(self) -> None:
        self.development()
        put(self.root / "judged/train/result.json", {"stage": "train", "exit": 0, "inputs": {},
            "artifacts": {}, "ok": False, "count": 8, "passed": 0})
        self.assertIn("train", gate.string(self.cli("freeze", 2)["error"]))
        self.assertFalse((self.root / "freeze.json").exists())

    def test_alignment_stops_once_at_the_roi_counter(self) -> None:
        name = min(self.j.train)
        base = "measure/candidate/align-train/se"
        put(self.root / "nodes/16.json", dict(completed_ns=100))
        collect(self.j, "candidate/align-train/se", {name})
        folder = self.root / base / name
        run = self.j.obj(f"{base}/{name}/run.json")
        config = self.j.obj(f"{base}/{name}/config.json")
        _ = launch.verify(self.j, f"{base}/{name}", run, config)
        log = (folder / "simerr.txt").read_text()
        for bad in ("", log * 2, log.replace("0x1000", "0x1004")):
            put(folder / "simerr.txt", bad)
            with self.subTest(log=bad), self.assertRaisesRegex(ValueError, "alignment"):
                _ = launch.verify(gate.Judge(self.root, self.j.source), f"{base}/{name}", run, config)
        put(folder / "simerr.txt", log)
        args = gate.strings(run["argv"])
        at = args.index("--rocket-align")
        for index, value in ((at + 1, "0x1004"), (at + 2, "0x2000"), (at + 3, "0x100")):
            wrong = [value if i == index else a for i, a in enumerate(args)]
            with self.subTest(argument=index - at), self.assertRaisesRegex(ValueError, "launch|runner"):
                _ = launch.verify(gate.Judge(self.root, self.j.source), f"{base}/{name}", run | {"argv": wrong}, config)
        put(folder / "diagnostic/execution.log", "cpu 0x1004 : rdcycle\n")
        self.assertEqual(run_cpu.regions.traced_counter(folder / "diagnostic/execution.log", 4096, 128), 0x1004)

    def test_first_counter_skips_code_outside_the_roi(self) -> None:
        # c.nop; addi; rdcycle a0; rdcycle a1, loaded at 0x1000.
        code = bytes.fromhex("0100" "13000000" "732500c0" "f32500c0")
        header = b"\x7fELF\x02\x01" + bytes(26) + (64).to_bytes(8, "little") + bytes(14) + bytes.fromhex("38000100")
        segment = struct.pack("<IIQQQQQQ", 1, 5, 120, 0x1000, 0x1000, len(code), len(code), 8)
        path = self.root / "tiny"
        _ = path.write_bytes(header.ljust(64, b"\0") + segment + code)
        self.assertEqual(run_cpu.regions.first_counter(path, 0x1000, 64), 0x1006)
        with self.assertRaisesRegex(ValueError, "no ROI counter"):
            _ = run_cpu.regions.first_counter(path, 0x1000, 6)

    def test_failed_parity_with_forged_success(self) -> None:
        self.development()
        _ = self.cli("freeze")
        self.training()
        _ = self.cli("parity train")
        self.ws("resadd")
        self.holdout({min(self.j.held): 101})
        self.assertEqual(self.cli("parity held", 1)["passed"], 11)
        path = self.root / "judged/parity-held/result.json"
        for flags in ({"exit": 0}, {"exit": 0, "ok": True, "passed": 12}):
            gate.change(path, **flags)
            self.assertIn("parity-held", gate.string(self.cli("held", 2)["error"]))
            self.assertFalse((self.root / "judged/held/result.json").exists())

    def test_swap_from_all_pass_has_a_real_27_row_baseline(self) -> None:
        self.baseline()
        rows: list[gate.Row] = [dict(gate.ratio(k, 100, 100, True), record_ref=f"{k[0]}/{k[1]}")
                                for k, enabled in self.j.gates.items() if enabled]
        self.assertEqual(len(rows), 28)
        for case, expected in (("swap", 27), ("drop", 26)):
            self.j.qa_rows.clear()
            proof = gate.inject(self.j, case, dict(rows=rows, stage="gemmini"))
            self.assertIsNotNone(proof)
            assert proof is not None
            self.assertEqual(proof["passed"], 27)
            changed = [gate.ratio(gate.key(r), 100, self.j.qa_rows.get(str(r["record_ref"]), {}).get(
                "cycles", 100), True) for r in rows]
            final = self.j.pass_set(changed, self.j.obj("judged/baseline/result.json"))
            self.assertEqual(final["passed"], expected)
            self.assertEqual(len(gate.array(final["lost"])), 1)
            self.assertFalse(final["ok"])

    def test_ws_reduction_rejects_missing_dma_and_os(self) -> None:
        path = self.root / "trace"
        path.mkdir()
        stats = ("system.gemmini.commands 1\nsystem.gemmini.modelFaults 0\n"
                 "system.gemmini.dmaReadBytes 16\nsystem.gemmini.dmaWriteBytes 0\n")
        for rs1, message in ((0, "OS mixing"), (4, "DMA")):
            with gzip.open(path / "cpu.gz", "wt") as f:
                _ = f.write(f"1000: system.gemmini: cmd 1 funct 0 rs1 {rs1} rs2 0\n"
                            "4000: system.cpu: T0 : 0x10 : fence iorw, iorw : No_OpClass\n")
            put(path / "commands-trace.json", [])
            with self.assertRaisesRegex(ValueError, message):
                _ = ws_stream.reduce_stream(path, "", stats)

    def test_gemmini_identity(self) -> None:
        self.baseline()
        self.steps()
        ref = "measure/candidate/dev/bm/conv/rows/conv/gemmini_conv/0/record.json"
        original = self.j.obj(ref)
        for field, value in (("split", "held"), ("group", "unrelated"), ("roi_sha256", "0" * 64),
                             ("output_sha256", "0" * 64), ("input_sha256", "0" * 64)):
            with self.subTest(field=field):
                put(self.root / ref, {**original, field: value})
                self.assertIn(field, gate.string(self.cli("gemmini --stage dev", 2)["error"]))

    def test_rtl_repeat_ignores_only_host_framing(self) -> None:
        guest = b"- Verilator: guest\r\ncycles: 139"
        for build in ("rtl", "rtl-rebuild"):
            collect(self.j, build + "/all/rtl", gate.GEM | gate.HELD | set(self.j.manifests))
            folder = self.root / "measure" / build / "all/rtl/gemmini_counter"
            console(folder, guest, build)
            shared = self.j.obj(str(folder.relative_to(self.root) / "run.json"))
            for field in ("rtl_stdout_sha256", "rtl_host_sha256", "stdout_sha256", "rows", "id", "functional"):
                del shared[field]
            (folder / "run.json").unlink()
            (folder / "rtl.log.host").unlink()
            (folder / "stdout.txt").unlink()
            run_cpu.record(self.j, folder, shared, {})
            self.assertEqual((folder / "stdout.txt").read_bytes(), guest)
        self.assertEqual(self.j.reference()["historical_rows"], 60)
        repeat = self.root / "measure/rtl-rebuild/all/rtl/gemmini_counter"
        changed = guest[:-1] + b"8"
        console(repeat, changed, "rtl-rebuild")
        _ = (repeat / "stdout.txt").write_bytes(changed)
        gate.change(repeat / "run.json", stdout_sha256=gate.digest(changed))
        with self.assertRaisesRegex(ValueError, "RTL repeat stdout"):
            _ = self.j.reference()
        _ = (repeat / "rtl.log.stdout").write_bytes(b"SUCCESS\n")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            _ = self.j.program("measure/rtl-rebuild/all/rtl", "gemmini_counter")

    def test_conflicting_rtl_status(self) -> None:
        for build in ("rtl", "rtl-rebuild"):
            collect(self.j, build + "/all/rtl", gate.GEM | gate.HELD | set(self.j.manifests))
            folder = self.root / "measure" / build / "all/rtl/mvin_mvout"
            put(folder / "stdout.txt", "RTL_EXIT=0\n")
            gate.change(folder / "run.json", stdout_sha256=gate.digest(b"RTL_EXIT=0\n"))
        put(self.root / "measure/rtl/all/rtl/mvin_mvout/rtl.log", "RTL_EXIT=1\n")
        self.assertIn("RTL_EXIT", gate.string(self.cli("reference", 2)["error"]))
        self.assertFalse((self.j.source / "reference-1ghz.json").exists())

    def test_carry_forward(self) -> None:
        self.baseline()
        j = self.j
        name = min(j.train)
        ledger = j.source / "carry-forward.tsv"
        put(self.root / "proof.txt", "train timing")
        collect(j, "step-9/mem/bm", j.dev)
        gate.retime(j, f"measure/step-9/mem/bm/{name}/record.json", 111)
        row = dict(test=name, metric="cycles", ordinal=0, error_cycles=11,
                   owner=11, evidence="proof.txt", introduced=9)
        for changes in ({"owner": 9}, {"owner": 8}, {"error_cycles": 10}, {"owner": 17}):
            put(ledger, gate.tsv([row | changes], gate.CARRY))
            self.assertIn("carry-forward", gate.string(self.cli("step 9 mem", 2)["error"]))
        put(ledger, gate.tsv([row], gate.CARRY))
        self.assertEqual(self.cli("step 9 mem")["carried"], [[name, "cycles", 0]])
        for cmd in ("probes", "train", "gemmini --stage dev", "gemmini", "freeze",
                    "parity train", "held", "seal", "qualify"):
            self.assertIn("open carry-forward", gate.string(self.cli(cmd, 2)["error"]))
        # Replay 9 with its historical ledger, but do not let the loss vanish.
        collect(j, "step-10/cache/bm", j.dev)
        gate.retime(j, f"measure/step-10/cache/bm/{name}/record.json", 111)
        put(ledger, gate.tsv([row | {"owner": 12}], gate.CARRY))
        self.assertIn("deadline", gate.string(self.cli("step 10 cache", 2)["error"]))
        put(ledger, gate.tsv([], gate.CARRY))
        self.assertEqual(self.cli("step 10 cache", 1)["uncovered"], [[name, "cycles", 0]])

    def test_step_requires_each_lost_gemmini_key(self) -> None:
        self.baseline()
        collect(self.j, "step-9/mem/bm", self.j.dev, "conv")
        self.assertEqual(self.cli("step 9 mem", 1)["uncovered"], [["conv", "gemmini_conv", 0]])

    def step_node(self, number: int, completed: int) -> None:
        def ref(path: Path) -> gate.Row:
            return dict(path=str(path), sha256=gate.digest(path.read_bytes()))

        result = self.root / f"judged/{gate.judgment(number)}/result.json"
        receipt = self.root / f"task-{number}-rocket-cpu-calibration.json"
        node = self.root / f"nodes/{number}.json"
        paths = [self.root / f"judged/step-{number-1}/result.json"]
        details: gate.Row = {"step": ref(result)}
        info: gate.Row = dict(task=number, status="PASS", completed_ns=completed,
                              base=COMMIT, head=COMMIT, happy=[], failure=[])
        if number == 10:
            info.update(status="PASS-with-revisit", next_allowed=True)
            log = self.root / "task-10/check.log"
            put(log, "verified\n")
            manifest = log.with_name("artifacts.json")
            put(manifest, {str(log): gate.digest(log.read_bytes())})
            info["artifacts"] = ref(manifest)
        elif number == 15:
            parent = self.root / "nodes/10.json"
            if not parent.exists():
                self.step_node(10, 80)
            details["parent"] = ref(parent)
        elif number == 28:
            paths = [self.root / "nodes/15.json", self.root / "measure/step-28/cache/bm.json"]
        elif number in (16, 17, 18):
            previous = 28 if number == 16 else number - 1
            paths = [self.root / f"nodes/{previous}.json"]
        info["inputs"] = {str(p): gate.digest(p.read_bytes()) for p in paths}
        seal = gate.Judge(self.root, self.j.source).seal_step(number, info | details)
        info["seal_sha256"] = gate.digest(gate.encode(seal).encode())
        put(receipt, info | details)
        put(node, info | {"seal": seal, "receipt": str(receipt), "sha256": gate.digest(receipt.read_bytes())})

    def stage_version(self) -> set[str]:
        """Collect the step-14 predictor version: manifest copy and RTL reference runs."""
        j = self.j
        names = {t for t, r in j.probes.items() if r["group"] in gate.strings(gate.VERSIONS[VERSION]["groups"])}
        probes = {t: {"images": {m: {"sha256": V2, "base_sha256": H} for m in run_cpu.MODES},
                      "roi_sha256": V2, "init_sha256": H, "offset": 16384, "length": 32544,
                      "openings": [316, 508], "calls": [168, 408]} for t in names}
        put(self.root / f"measure/{VERSION}/manifest.json",
            {"version": VERSION, "parent": H, "probes": probes, "elf_root": str(self.root / "elf")})
        collect(j, f"{VERSION}/probes/rtl", names)
        return names

    def version(self) -> None:
        """Publish the step-14 predictor version as its own judged reference."""
        names = self.stage_version()
        result = self.cli(f"version {VERSION}")
        self.assertEqual((result["programs"], result["step"]), (len(names), 14))
        self.assertEqual(result, self.cli(f"version {VERSION}"))

    def collect_revisit(self) -> None:
        self.step_node(15, 100)
        parent = gate.digest((self.root / "nodes/15.json").read_bytes())
        chain = gate.Revisit(parent)
        collect(self.j, "step-28/cache/bm", self.j.dev, miss="", revisit=chain)
        put(self.root / "measure/step-28/cache/bm.json", chain.manifest())

    def test_version_reference_binds_manifest_elf_and_parent_identity(self) -> None:
        j = self.j
        self.baseline()
        for n, group in enumerate(("mem", "cache", "int", "md", "fp"), 9):
            collect(j, f"step-{n}/{group}/bm", j.dev, "conv_rect" if n >= 10 else "")
            if n == 10:
                put(j.source / "carry-forward.tsv", gate.tsv([dict(
                    test="conv_rect", metric="gemmini_conv", ordinal=0, error_cycles=-20, owner=28,
                    introduced=10, evidence=f"measure/step-{n}/{group}/bm/conv_rect/run.json")], gate.CARRY))
            _ = self.cli(f"step {n} {group}")
            if n >= 10:
                self.step_node(n, 80 + 2 * (n - 10))
        self.assertIn("manifest.json", gate.string(self.cli(f"version {VERSION}", 2)["error"]))
        parent = [(j.source / f).read_bytes() for f in ("reference-1ghz.json", "rtl-reference-1ghz.tsv")]
        _ = self.stage_version()
        record = self.root / f"measure/{VERSION}/probes/rtl/pred/record.json"
        original = record.read_bytes()
        # Before publication, a row of the parent's ROI bytes is not the version.
        gate.change(record, roi_sha256=H)
        self.assertIn("version ELF identity", gate.string(self.cli(f"version {VERSION}", 2)["error"]))
        _ = record.write_bytes(original)
        run = record.with_name("run.json")
        launched = run.read_bytes()
        for path in (record, run):
            gate.change(path, elf_sha256=H)
        self.assertIn("version ELF identity", gate.string(self.cli(f"version {VERSION}", 2)["error"]))
        _ = record.write_bytes(original)
        _ = run.write_bytes(launched)
        self.version()
        reference = j.source / f"reference-{VERSION}.json"
        locked = gate.decode(reference.read_bytes())
        rows = {gate.key(gate.obj(r)): gate.obj(r) for r in gate.array(locked["rows"])}
        self.assertEqual(set(rows), {("pred", "repeated", 0), ("front", "repeated", 0)})
        self.assertEqual({r["roi_sha256"] for r in rows.values()}, {V2})
        self.assertEqual({r["base_elf_sha256"] for r in rows.values()}, {H})
        self.assertEqual((j.source / f"rtl-reference-{VERSION}.tsv").read_text().count("\n"), 3)
        # The parent's reference files stay untouched beside the version.
        self.assertEqual([(j.source / f).read_bytes() for f in ("reference-1ghz.json", "rtl-reference-1ghz.tsv")],
                         parent)
        # After publication the step-14 seal binds the version's rows first.
        gate.change(record, roi_sha256=H)
        self.assertIn("seal: changed", gate.string(self.cli(f"version {VERSION}", 2)["error"]))
        _ = record.write_bytes(original)
        collect(j, "step-14/pred/bm", j.dev, "conv_rect")
        self.assertIn("stale carry-forward evidence", gate.string(self.cli("step 14 pred", 2)["error"]))
        ledger = j.source / "carry-forward.tsv"
        put(ledger, ledger.read_text().replace("measure/step-10/cache/bm/conv_rect/run.json", PRED_CONV))
        # The published reference and the manifest copy are sealed with the version.
        saved = reference.read_bytes()
        retimed = gate.decode(saved)
        gate.obj(gate.array(retimed["rows"])[0])["cycles"] = 99
        put(reference, retimed)
        self.assertEqual(gate.string(self.cli("step 14 pred", 2)["error"]),
                         f"seal: changed @/reference-{VERSION}.json")
        _ = reference.write_bytes(saved)
        manifest = self.root / f"measure/{VERSION}/manifest.json"
        kept = manifest.read_bytes()
        gate.change(manifest, parent=V2)
        self.assertEqual(gate.string(self.cli("step 14 pred", 2)["error"]),
                         f"seal: changed measure/{VERSION}/manifest.json")
        _ = manifest.write_bytes(kept)
        proof = self.root / gate.ORDER_PROOF / "front/proof.json"
        saved = proof.read_bytes()
        damaged = gate.decode(saved)
        gate.obj(gate.array(damaged["bm"])[-1])["bits"] = 1
        put(proof, damaged)
        self.assertIn("predictor state mismatch", gate.string(self.cli("step 14 pred", 2)["error"]))
        _ = proof.write_bytes(saved)
        result = self.cli("step 14 pred")
        self.assertIn(["pred", "repeated", 0], gate.array(result["passes"]))
        judged = j.obj("judged/step-14/result.json")
        rtl = {gate.key(gate.obj(r)): gate.obj(r)["rtl_ref"] for r in gate.array(judged["rows"])}
        self.assertEqual(rtl["pred", "repeated", 0], "measure/rtl/all/rtl/pred/record.json")
        self.assertEqual(rtl["front", "repeated", 0], "measure/rtl/all/rtl/front/record.json")
        self.assertEqual(rtl["int", "repeated", 0], "measure/rtl/all/rtl/int/record.json")

    def test_seal_reveals_later_changes_and_unsealed_reads(self) -> None:
        j = self.j
        self.baseline()
        ledger = j.source / "carry-forward.tsv"
        debt = dict(test="conv_rect", metric="gemmini_conv", ordinal=0, error_cycles=-20, owner=28,
                    introduced=10, evidence="measure/step-10/cache/bm/conv_rect/run.json")
        collect(j, "step-9/mem/bm", j.dev, "")
        _ = self.cli("step 9 mem")
        collect(j, "step-10/cache/bm", j.dev, "conv_rect")
        put(ledger, gate.tsv([debt], gate.CARRY))
        _ = self.cli("step 10 cache")
        self.step_node(10, 80)
        collect(j, "step-11/int/bm", j.dev, "conv_rect")
        # Node 10 seals this whole directory, but no judgment reads these files.
        folder = self.root / "measure/step-10/cache/bm" / min(j.train)
        regions, extra = folder / "regions.json", folder / "unsealed.txt"
        name = str(regions.relative_to(self.root))
        original = regions.read_bytes()
        gate.change(regions, seed=2)
        self.assertEqual(gate.string(self.cli("step 11 int", 2)["error"]), f"seal: changed {name}")
        _ = regions.write_bytes(original)
        put(extra, "added after the node")
        self.assertEqual(gate.string(self.cli("step 11 int", 2)["error"]),
                         f"seal: unsealed {extra.relative_to(self.root)}")
        extra.unlink()
        regions.unlink()
        self.assertEqual(gate.string(self.cli("step 11 int", 2)["error"]), f"seal: missing {name}")
        _ = regions.write_bytes(original)
        # Evidence that appears only after step 10 closed is not covered by a seal.
        put(self.root / "late.txt", "unsealed proof")
        put(ledger, gate.tsv([debt | {"evidence": "late.txt"}], gate.CARRY))
        self.assertEqual(gate.string(self.cli("step 11 int", 2)["error"]), "seal: unsealed late.txt")
        put(ledger, gate.tsv([debt], gate.CARRY))
        self.assertFalse((self.root / "judged/step-11").exists())
        self.assertTrue(self.cli("step 11 int")["ok"])
        self.assertTrue((self.root / "judged/step-11/seal.json").is_file())

    def test_seal_rejects_attempt_7_declarations(self) -> None:
        self.development()
        # Witness 1: a sealed step-16 declaration contradicting every candidate launch.
        model = self.root / "task-16/model.json"
        original = model.read_bytes()
        gate.change(model, P_sha256=gate.digest(b"unrelated simulator configuration"))
        self.assertEqual(gate.string(self.cli("freeze", 2)["error"]), "seal: changed task-16/model.json")
        self.assertFalse((self.root / "freeze.json").exists())
        _ = model.write_bytes(original)
        _ = self.cli("freeze")
        self.training()
        _ = self.cli("parity train")
        self.step_node(17, 106)
        collect(self.j, "candidate/gem-train/bm", gate.GEM)
        for group in ("ws/bm", "ws/se", "ws-control/se"):
            collect(self.j, "candidate/" + group, gate.WS)
        _ = self.cli("gemmini")
        self.holdout()
        for command in ("parity held", "held"):
            _ = self.cli(command)
        # Witness 2: a false output digest for the step-28 judgment in the access history.
        log = self.root / "access.jsonl"
        row = next(r for r in map(gate.decode, log.read_bytes().splitlines())
                   if r["stage"] == "step-28" and r["exit"] == 0 and not r["control"])
        actual = gate.string(row["output_sha256"]).encode()
        wrong = gate.digest(b"unrelated output").encode()
        self.assertEqual(log.read_bytes().count(actual), 1)
        _ = log.write_bytes(log.read_bytes().replace(actual, wrong))
        self.assertEqual(gate.string(self.cli("seal", 2)["error"]), "seal: changed access.jsonl")
        self.assertFalse((self.root / "sealed/summary.json").exists())
        _ = log.write_bytes(log.read_bytes().replace(wrong, actual))
        _ = self.cli("seal")
        self.assertTrue((self.root / "sealed/summary.json").is_file())

    def test_adopted_node_inputs_and_successor_hashes(self) -> None:
        self.baseline()
        self.steps()
        self.model()
        node15 = self.root / "nodes/15.json"
        node28 = self.root / "nodes/28.json"
        # An earlier publication of the very same passing judgment.
        self.step_node(15, 90)
        old = gate.digest(node15.read_bytes())
        self.step_node(15, 100)
        previous = self.root / "judged/step-14/result.json"
        stale = gate.digest((self.root / "judged/step-13/result.json").read_bytes())
        for node, ref, wrong in ((node28, node15, old), (node15, previous, stale)):
            original = node.read_text()
            bad = gate.decode(original)
            gate.obj(bad["inputs"])[str(ref)] = wrong
            put(node, bad)
            if node == node15:
                collector = gate.Judge(self.root, self.j.source)
                _ = collector.prior("step-15")
                with self.assertRaisesRegex(ValueError, "inputs disagree"):
                    _ = collector.step_receipt(15)
            for command in ("probes", "train", "gemmini --stage dev", "freeze"):
                self.assertIn("inputs disagree", gate.string(self.cli(command, 2)["error"]))
            self.assertFalse((self.root / "freeze.json").exists())
            put(node, original)

        for path, error in ((self.root / "nodes/10.json", "stale step-10 node"),
                            (node15, "stale step-15 node"), (node28, "stale step-28 node"),
                            (self.root / "task-10/check.log", "stale evidence")):
            original = path.read_text()
            put(path, original + " ")
            self.assertIn(error, gate.string(self.cli("probes", 2)["error"]))
            put(path, original)
        original = node15.read_text()
        gate.change(node15, sha256=H)
        self.assertIn("digest mismatch", gate.string(self.cli("probes", 2)["error"]))
        put(node15, original)
        for command in ("probes", "train", "gemmini --stage dev", "freeze"):
            _ = self.cli(command)
        self.assertTrue((self.root / "freeze.json").is_file())

    def test_restamping_a_batch_cannot_adopt_old_runs(self) -> None:
        self.baseline()
        self.steps()
        self.model()
        j = self.j

        def restamp(base: str, number: int, command: str) -> None:
            index = self.root / f"measure/{base}.json"
            parent = gate.digest((self.root / f"nodes/{number}.json").read_bytes())
            field = f"step{number}_sha256"
            self.assertNotEqual(run_cpu.load(index)[field], parent)
            gate.change(index, **{field: parent})
            commands = ("probes", "train", "gemmini --stage dev", "freeze") if number == 28 else (command,)
            for cmd in commands:
                error = gate.string(self.cli(cmd, 2)["error"])
                self.assertIn(f"stale step-{number} node: measure/{base}", error)

        # The old inventory and all captures were legitimate before reissue.
        self.step_node(28, 110)
        restamp("candidate/dev/bm", 28, "probes")
        self.assertFalse((self.root / "freeze.json").exists())
        submitted = self.root / "superseded"
        (submitted / "dev").mkdir(parents=True)
        _ = shutil.copytree(self.root / "measure/candidate/dev/snapshot", submitted / "dev/snapshot")
        (self.root / gate.CANDIDATE).rename(submitted / "dev/bm")
        (self.root / f"{gate.CANDIDATE}.json").rename(submitted / "dev/bm.json")
        (self.root / "measure/candidate/structure").rename(submitted / "structure")
        collect(j, "candidate/structure/bm", j.dev)
        collect(j, "candidate/dev/bm", j.dev)
        log = self.root / gate.CANDIDATE / "mem/simout.txt"
        original = log.read_text()
        put(log, original.replace("--dump-config=revisit-", "--dump-config=old-"))
        self.assertIn("gem5 command line", gate.string(self.cli("probes", 2)["error"]))
        put(log, original)
        for cmd in ("probes", "train", "gemmini --stage dev", "freeze"):
            _ = self.cli(cmd)

        groups = (
            (16, 120, "parity train", {"train/se": j.train, "control/plain": j.control,
                                       "align-train/bm": j.train, "align-train/se": j.train}),
            (17, 130, "gemmini", {"gem-train/bm": gate.GEM, "ws/bm": gate.WS,
                                  "ws/se": gate.WS, "ws-control/se": gate.WS}),
            (18, 140, "parity held", {"held/bm": j.held | gate.HELD, "held/se": j.held,
                                      "align-held/bm": j.held, "align-held/se": j.held}),
        )
        for number, completed, command, sets in groups:
            self.step_node(number, completed)
            for suffix, names in sets.items():
                collect(j, f"candidate/{suffix}", names)
            for suffix, names in sets.items():
                # Keep all sibling sets fresh. Only this directory is reused.
                base = f"candidate/{suffix}"
                folder = self.root / f"measure/{base}"
                fresh = self.root / "fresh"
                folder.rename(fresh)
                inventory = folder.with_suffix(".json")
                saved = inventory.read_bytes()
                self.step_node(number, completed - 5)
                collect(j, base, names)
                self.step_node(number, completed)
                restamp(base, number, command)
                folder.rename(self.root / ("stale-" + suffix.replace("/", "-")))
                fresh.rename(folder)
                _ = inventory.write_bytes(saved)
            _ = self.cli(command)
        _ = self.cli("held")
        _ = self.cli("seal")
        binary = self.root / "fast"
        _ = binary.write_bytes(b"synthetic")
        stale = self.cli(f"qualify --binary {binary} --measure {submitted}", 2)
        self.assertIn("stale step-28 node", gate.string(stale["error"]))

    def test_revisit_after_front_before_freeze(self) -> None:
        self.baseline()
        j = self.j
        collect(j, "step-9/mem/bm", j.dev)
        _ = self.cli("step 9 mem")
        put(self.root / "proof.txt", "measured cache regression")
        row = dict(test="conv_rect", metric="gemmini_conv", ordinal=0, error_cycles=-20,
                   owner=28, evidence="proof.txt", introduced=10)
        ledger = j.source / "carry-forward.tsv"
        collect(j, "step-10/cache/bm", j.dev, "conv_rect")
        for owner in ("028", "+28", "28 ", "２８", "29"):
            put(ledger, gate.tsv([row | {"owner": owner}], gate.CARRY))
            self.assertIn("invalid carry-forward owner", gate.string(self.cli("step 10 cache", 2)["error"]))
        put(ledger, gate.tsv([row], gate.CARRY))
        for number, group in enumerate(("cache", "int", "md", "fp", "pred", "front"), 10):
            if number > 10:
                collect(j, f"step-{number}/{group}/bm", j.dev, "conv_rect")
            if number == 14:
                put(ledger, gate.tsv([row | dict(evidence=PRED_CONV)], gate.CARRY))
            if number == 15:
                put(ledger, gate.tsv([row | dict(evidence=FRONT_CONV)], gate.CARRY))
            result = self.cli(f"step {number} {group}")
            self.assertEqual(result["carried"], [["conv_rect", "gemmini_conv", 0]])
            if number < 15:
                self.step_node(number, 80 + 2 * (number - 10))
            if number == 13:
                self.version()
        self.assertIn("open carry-forward", gate.string(self.cli("probes", 2)["error"]))
        # Recover conv_rect without introducing the fixture's default resadd miss.
        self.collect_revisit()
        self.assertIn("later than", gate.string(self.cli("step 10 cache", 2)["error"]))
        put(ledger, gate.tsv([], gate.CARRY))
        history = self.root / "judged/step-10/carry-forward.tsv"
        original = history.read_text()
        put(history, gate.tsv([], gate.CARRY))
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            _ = gate.Judge(self.root, j.source).prior("step-10")
        for cmd in ("probes", "train", "gemmini --stage dev", "freeze"):
            self.assertIn("step-28", gate.string(self.cli(cmd, 2)["error"]))
        put(history, original)
        self.assertIn("step-28", gate.string(self.cli("probes", 2)["error"]))
        self.assertIn("step-28/result.json", gate.string(self.cli("freeze", 2)["error"]))
        self.assertFalse((self.root / "freeze.json").exists())
        base = self.root / "measure/step-28/cache/bm"
        run = base / "mem/run.json"
        record = base / "mem/record.json"
        inventory = base.with_suffix(".json")
        saved = {p: p.read_text() for p in (run, record, inventory)}
        gate.change(run, started_ns=102)
        self.assertIn("run mismatch started_ns", gate.string(self.cli("step 10 cache", 2)["error"]))
        put(run, saved[run])
        gate.change(run, step15_sha256=H)
        self.assertIn("run mismatch step15_sha256", gate.string(self.cli("step 10 cache", 2)["error"]))
        put(run, saved[run])
        # The reviewer refreshed the run inventory but left the old CPU row intact.
        gate.change(record, started_ns=99, step15_sha256=H)
        put(inventory, {p.parent.name: gate.digest(p.read_bytes()) for p in base.glob("*/run.json")})
        self.assertIn("run mismatch started_ns", gate.string(self.cli("step 10 cache", 2)["error"]))
        put(inventory, saved[inventory])
        gate.change(run, started_ns=99, step15_sha256=H)
        self.assertIn("stale step-15 node", gate.string(self.cli("step 10 cache", 2)["error"]))
        for file in (record, run):
            put(file, saved[file])
            gate.change(file, started_ns=99)
        self.assertIn("after step-15", gate.string(self.cli("step 10 cache", 2)["error"]))
        for file in (record, run):
            put(file, saved[file])
        other = base / "conv_rect/rows/conv_rect/gemmini_conv/0/record.json"
        original = other.read_text()
        gate.change(other, step15_sha256=H)
        self.assertIn("run mismatch step15_sha256", gate.string(self.cli("step 10 cache", 2)["error"]))
        put(other, original)
        self.check_revisit_outputs(base)
        result = self.cli("step 10 cache")
        self.assertEqual((result["stage"], result["carried"]), ("step-28", []))
        self.assertIn("nodes/28.json", gate.string(self.cli("probes", 2)["error"]))
        self.step_node(28, 99)
        self.assertIn("predates", gate.string(self.cli("train", 2)["error"]))
        self.step_node(28, 102)
        gate.change(self.root / "nodes/28.json", sha256=H)
        self.assertIn("digest mismatch", gate.string(self.cli("probes", 2)["error"]))
        self.step_node(28, 102)
        collect(j, "candidate/dev/bm", j.dev)
        self.assertTrue(self.cli("probes")["ok"])
        put(inventory, {})
        self.assertIn("manifest mismatch", gate.string(self.cli("freeze", 2)["error"]))
        self.assertFalse((self.root / "freeze.json").exists())

    def check_revisit_outputs(self, base: Path) -> None:
        # Rebuild the entire inventory, even its final entry, around inconsistent raw output.
        inventory = base.with_suffix(".json")
        original = inventory.read_text()
        parent = gate.digest((self.root / "nodes/15.json").read_bytes())
        last = max(self.j.dev)

        def rewrite(node: str, start: int) -> None:
            chain = gate.Revisit(node)
            entries = gate.obj(gate.decode(original)["entries"])
            for test in sorted(self.j.dev):
                files = gate.obj(gate.obj(entries[test])["files"])
                chain.append(test, start, {f: gate.digest((base / test / f).read_bytes()) for f in files})
            put(inventory, chain.manifest())

        # Reissue node 15 after this entire batch. Re-date every row and run,
        # then rehash even the raw outputs. The first gem5 invocation still binds A.
        self.step_node(15, 102)
        newer = gate.digest((self.root / "nodes/15.json").read_bytes())
        saved = {p: p.read_text() for file in ("run.json", "record.json") for p in base.rglob(file)}
        for path in saved:
            gate.change(path, step15_sha256=newer, started_ns=103)
        rewrite(newer, 103)
        self.assertIn("launch chain", gate.string(self.cli("step 10 cache", 2)["error"]))
        self.step_node(15, 100)
        for path, text in saved.items():
            put(path, text)

        for name, file, before, after, reason in (
                (last, "simout.txt", "Jan  1 1970", "Dec 31 1969", "pre-launch"),
                (last, "simout.txt", "command line: sim", "command line: old", "gem5 command"),
                ("mem", "simout.txt", "RAW mem 64", "RAW mem 32", "guest output"),
                ("mem", "stats.txt", "finalTick 300000", "finalTick 301000", "gem5 ticks"),
                ("mem", "simerr.txt", "", "different capture", "launch chain")):
            path = base / name / file
            text = path.read_text()
            put(path, text.replace(before, after, 1))
            rewrite(parent, 101)
            self.assertIn(reason, gate.string(self.cli("step 10 cache", 2)["error"]))
            put(path, text)
        put(inventory, original)

    def test_only_documented_cold_transfer(self) -> None:
        j = self.j
        old = dict(test="cold_ld", metric="aggregate", ordinal=0, error_cycles=1285,
                   owner=10, evidence="old.txt", introduced=9)
        put(self.root / "judged/step-9/carry-forward.tsv", gate.tsv([old], gate.CARRY))
        put(self.root / "proof.txt", "verified")
        current = old | dict(owner=28, evidence="proof.txt", error_cycles=638)
        put(j.source / "carry-forward.tsv", gate.tsv([current], gate.CARRY))
        k = ("cold_ld", "aggregate", 0)
        rows = [gate.ratio(k, 1365, 2003, True)]
        closed = j.source / "carry-forward-closed.tsv"
        decision = old | dict(new_owner=28, decision="핵심 구조 먼저, 10번은 나중에")
        for patch in ({"decision": ""}, {"owner": 11}, {"new_owner": 15}, {"test": "cold_sd"}):
            put(closed, gate.tsv([decision | patch], gate.CLOSED))
            with self.assertRaisesRegex(ValueError, "user decision"):
                gate.Judge(self.root, j.source).carry(10, rows, False)
        put(closed, gate.tsv([decision], gate.CLOSED))
        self.assertEqual(j.carry(10, rows, False), {k})

    def test_os_reopen_requires_recovery_and_expires_at_revisit(self) -> None:
        j = self.j
        put(self.root / "judged/step-13/carry-forward.tsv", gate.tsv([], gate.CARRY))
        put(self.root / "placement.txt", "ELF alignment and I-cache refill")
        debt = dict(test="tiled_matmul_os", metric="gemmini_cycles", ordinal=0,
                    introduced=14, error_cycles=727, owner=28, evidence="placement.txt")
        put(j.source / "carry-forward.tsv", gate.tsv([debt], gate.CARRY))
        closed = j.source / "carry-forward-closed.tsv"
        prior = debt | dict(introduced=11, error_cycles=348, decision="recovered",
                            resolved_attempt=2, resolved_error_cycles=160, new_owner="-")
        transfer = debt | dict(owner=14, new_owner=28, decision="matmul_os: owner 28로 다시 이관")
        rows = [gate.ratio(gate.OS_REFILL, 4064, 4791, True)]
        for entries in ([prior], [transfer]):
            put(closed, gate.tsv(entries, gate.CLOSED))
            with self.assertRaisesRegex(ValueError, "user decision|recovery"):
                gate.Judge(self.root, j.source).carry(14, rows, False)
        put(closed, gate.tsv([prior, transfer], gate.CLOSED))
        self.assertEqual(j.carry(14, rows, False), {gate.OS_REFILL})
        put(self.root / "judged/step-15/carry-forward.tsv", gate.tsv([debt], gate.CARRY))
        with self.assertRaisesRegex(ValueError, "later than"):
            j.carry(28, rows, False)

    def test_revisit_cannot_cover_another_key(self) -> None:
        j = self.j
        put(self.root / "judged/step-9/carry-forward.tsv", gate.tsv([], gate.CARRY))
        put(self.root / "proof.txt", "verified")
        for name, metric, gated in (("l2_hit", "aggregate", False), ("conv", "gemmini_conv", True)):
            row = dict(test=name, metric=metric, ordinal=0, error_cycles=10, owner=28,
                       evidence="proof.txt", introduced=10)
            put(j.source / "carry-forward.tsv", gate.tsv([row], gate.CARRY))
            k = (name, metric, 0)
            rows = [gate.ratio(k, 100, 110, gated)]
            if gated:
                with self.assertRaisesRegex(ValueError, "unapproved revisit"):
                    j.carry(10, rows, False)
            else:
                self.assertEqual(j.carry(10, rows, False), {k})
                self.assertFalse(rows[0]["gate"])

    def test_own_trace_cannot_be_carried(self) -> None:
        self.baseline()
        collect(self.j, "step-9/mem/bm", self.j.dev)
        gate.change(self.root / "measure/step-9/mem/bm/mem/trace.jsonl", issue=2)
        self.assertEqual(self.cli("step 9 mem", 1)["fatal_divergences"], 1)

    def test_wb_refill_requires_decision_and_expires_at_revisit(self) -> None:
        j = self.j
        debt = dict(test="wb_overlap", metric="repeated", ordinal=0, error_cycles=-14,
                    owner=28, evidence="proof.txt", introduced=12)
        put(self.root / "proof.txt", "WB order")
        put(self.root / "judged/step-11/carry-forward.tsv", gate.tsv([], gate.CARRY))
        put(j.source / "carry-forward.tsv", gate.tsv([debt], gate.CARRY))
        closed = j.source / "carry-forward-closed.tsv"
        put(closed, gate.tsv([], gate.CLOSED))
        k = ("wb_overlap", "repeated", 0)
        rows = [gate.ratio(k, 910, 896, True)]
        with self.assertRaisesRegex(ValueError, "user decision"):
            gate.Judge(self.root, j.source).carry(12, rows, False)
        decision = debt | dict(owner=12, new_owner=28, decision="wb_overlap: owner를 28로 이관")
        put(closed, gate.tsv([decision], gate.CLOSED))
        self.assertEqual(j.carry(12, rows, False), {k})
        put(self.root / "judged/step-15/carry-forward.tsv", gate.tsv([debt], gate.CARRY))
        with self.assertRaisesRegex(ValueError, "later than"):
            j.carry(28, rows, False)

    def test_indirect_requires_transfer_and_expires_at_front(self) -> None:
        j = self.j
        debt = dict(test="indirect", metric="repeated", ordinal=0, error_cycles=384,
                    owner=15, evidence="s2.txt", introduced=14)
        put(self.root / "s2.txt", "S2 next packet")
        put(self.root / "judged/step-13/carry-forward.tsv", gate.tsv([], gate.CARRY))
        put(j.source / "carry-forward.tsv", gate.tsv([debt], gate.CARRY))
        closed = j.source / "carry-forward-closed.tsv"
        put(closed, gate.tsv([], gate.CLOSED))
        k = ("indirect", "repeated", 0)
        rows = [gate.ratio(k, 256, 640, True)]
        with self.assertRaisesRegex(ValueError, "user decision"):
            gate.Judge(self.root, j.source).carry(14, rows, False)
        decision = debt | dict(owner=14, new_owner=15, decision="indirect: owner를 15로 이관")
        put(closed, gate.tsv([decision], gate.CLOSED))
        self.assertEqual(j.carry(14, rows, False), {k})
        put(self.root / "judged/step-14/carry-forward.tsv", gate.tsv([debt], gate.CARRY))
        with self.assertRaisesRegex(ValueError, "later than"):
            j.carry(15, rows, False)

    def test_jalr_refresh_binds_the_actual_error_at_step_14(self) -> None:
        j = self.j
        old = dict(test="jalr_add", metric="repeated", ordinal=0, error_cycles=14,
                   owner=15, evidence="s2.txt", introduced=11)
        put(self.root / "s2.txt", "S2 issue")
        put(self.root / "judged/step-13/carry-forward.tsv", gate.tsv([old], gate.CARRY))
        ledger = j.source / "carry-forward.tsv"
        rows = [gate.ratio(gate.JALR, 320, 708, True)]
        put(ledger, gate.tsv([old], gate.CARRY))
        with self.assertRaisesRegex(ValueError, "stale carry-forward"):
            j.carry(14, rows, False)
        put(ledger, gate.tsv([old | dict(error_cycles=388)], gate.CARRY))
        self.assertEqual(j.carry(14, rows, False), {gate.JALR})

    def test_exception_capture_binds_raw_fields_and_order(self) -> None:
        cases: tuple[tuple[str, str, list[int | str]], ...] = (
            ("ras8", "ways", [100, 108, 1, 2]),
            ("ras8", "responses", [100, 1, 4, 108, 20, 7]),
            ("ras8", "mutations", ["install", 100, 4, 108, 20, 7]),
            ("indirect", "mutations", ["install", 100, 20, 108, 26, 7]),
        )
        for name, field, event in cases:
            folder = self.root / gate.EXCEPTION_CAPTURE / name
            stream = [event, [*event[:-1], 3]]
            proof: gate.Row = {"rtl": [{field: stream}]} if field == "ways" else {}
            events: gate.Row = {} if proof else {"bm": [{field: stream}]}
            put(folder / "proof.json", proof)
            put(folder / "btb.json", events)
            self.j.check_exception_capture(name, proof, events)
            original = stream.copy()
            variants = [original[1:], [event, *original], original[::-1]]
            for i, value in enumerate(event):
                changed = event.copy()
                changed[i] = value + 1 if isinstance(value, int) else "invalidate"
                variants.append([changed, original[1]])
            for i, variant in enumerate(variants):
                stream[:] = variant
                with self.subTest(name=name, field=field, variant=i), self.assertRaisesRegex(
                        ValueError, "changed exception capture"):
                    self.j.check_exception_capture(name, proof, events)

    def test_predictor_debts_require_observation_decision_and_expire_at_owner(self) -> None:
        put(self.root / "trace.txt", "paired trace")
        src = self.j.source
        put(self.root / "judged/step-13/carry-forward.tsv", gate.tsv([], gate.CARRY))
        for k, rtl, actual, owner, decision in (
            (gate.RAS8, 2244, 4417, 15, "ras8: owner를 15로 이관"),
            (gate.PC_ALIAS, 1792, 2182, 15, "pc_alias: owner를 15로 이관"),
            (gate.WS_REFILL, 2444, 2650, 28, "matmul_ws: 28번으로 이관"),
        ):
            with self.subTest(row=k):
                j = gate.Judge(self.root, src)
                j.manifests_cpu()
                if owner == 15:
                    j.probes[k[0]] = j.probes["pred"]
                debt = dict(test=k[0], metric=k[1], ordinal=0, evidence="trace.txt",
                            owner=owner, introduced=14, error_cycles=actual-rtl)
                put(src / "carry-forward.tsv", gate.tsv([debt], gate.CARRY))
                closed = src / "carry-forward-closed.tsv"
                put(closed, gate.tsv([], gate.CLOSED))
                rows = [gate.ratio(k, rtl, actual, True)]
                with self.assertRaisesRegex(ValueError, "user decision"):
                    gate.Judge(self.root, src).carry(14, rows, False)
                transfer = debt | dict(owner=14, new_owner=owner, decision=decision)
                put(closed, gate.tsv([transfer], gate.CLOSED))
                with self.assertRaisesRegex(ValueError, "stale carry-forward"):
                    j.carry(14, [gate.ratio(k, rtl, actual+1, True)], False)
                self.assertEqual(j.carry(14, rows, False), {k})
                parent = gate.predecessor(owner)
                put(self.root / f"judged/step-{parent}/carry-forward.tsv", gate.tsv([debt], gate.CARRY))
                with self.assertRaisesRegex(ValueError, "later than"):
                    j.carry(owner, rows, False)

    def test_jalr_issue_debt_expires_at_front(self) -> None:
        source = self.j.source
        probes = source / "cpu/probes.tsv"
        put(probes, probes.read_text().replace("int\tint\t", "jalr_add\tint\t"))
        j = self.j = gate.Judge(self.root, source)
        j.manifests_cpu()
        self.baseline()
        trace = "jalr_add/trace.jsonl"
        def timing(issue: int) -> gate.Row:
            return dict(issue=[issue], wb=[issue + 3], events=[[issue, "issue", 1], [issue + 3, "wb", 1]])

        gate.change(self.root / "measure/rtl/all/rtl" / trace, **timing(4))
        collect(j, "step-9/mem/bm", j.dev)
        _ = self.cli("step 9 mem")
        ledger = source / "carry-forward.tsv"
        proof = "task-10/proof.txt"
        put(self.root / proof, "measured")
        cache = dict(test="conv_rect", metric="gemmini_conv", ordinal=0, error_cycles=-20,
                     owner=28, evidence=proof, introduced=10)
        debt = dict(test="jalr_add", metric="repeated", ordinal=0, error_cycles=0,
                    owner=15, evidence=proof, introduced=11)
        put(ledger, gate.tsv([cache], gate.CARRY))
        collect(j, "step-10/cache/bm", j.dev, "conv_rect")
        _ = self.cli("step 10 cache")
        self.step_node(10, 80)
        put(ledger, gate.tsv([cache, debt], gate.CARRY))
        closed = source / "carry-forward-closed.tsv"
        decision = debt | dict(owner=11, new_owner=15, decision="jalr_add: owner를 15로 이관")
        put(closed, gate.tsv([decision], gate.CLOSED))
        for number in range(11, 16):
            group = gate.STEPS[number]
            base = f"step-{number}/{group}/bm"
            collect(j, base, j.dev, "conv_rect")
            path = self.root / "measure" / base / trace
            gate.change(path, **timing(10))
            if number == 14:
                put(ledger, gate.tsv([cache | dict(evidence=PRED_CONV),
                    debt | dict(evidence=f"measure/{base}/jalr_add/record.json")], gate.CARRY))
            if number == 11:
                for mismatch in (dict(branch_history=[1]), dict(wb=[14]), dict(operand_ready=2)):
                    original = run_cpu.load(path)
                    put(path, original | mismatch)
                    check = gate.Judge(self.root, source)
                    check.manifests_cpu()
                    self.assertEqual(check.step(11, group)["fatal_divergences"], 1)
                    put(path, original)
            if number == 15:
                self.assertIn("later than", gate.string(self.cli("step 15 front", 2)["error"]))
                put(ledger, gate.tsv([cache | dict(evidence=FRONT_CONV)], gate.CARRY))
                self.assertEqual(self.cli("step 15 front", 1)["fatal_divergences"], 1)
            else:
                result = self.cli(f"step {number} {group}")
                self.assertIn(list(gate.JALR), gate.array(result["carried"]))
                self.step_node(number, 80 + 2 * (number - 10))
                if number == 13:
                    self.version()

    def test_blocking_order(self) -> None:
        def attempt(again: int = 9, wb: int = 12) -> gate.Row:
            return {"pc": 100, "instruction": "00663023", "issue": [1, again], "wb": [wb],
                    "memory_response": [9, 12],
                    "events": [[1, "issue", 1], [2, "lsq", 1], [4, "nack", 1],
                               [9, "response", 1], [9, "grant", 1], [again, "issue", 1],
                               [again + 1, "lsq", 1], [12, "response", 1], [wb, "wb", 1]]}

        accepted = {(100, 1): (2, "miss", 9), (100, 9): (10, "hit", 12)}
        self.assertEqual(gate.blocking_order([attempt()], 1, rtl=False, accepted=accepted)["grant"], 1)
        for again, wb, reason in ((8, 12, "before Grant"), (9, 13, "store retirement")):
            with self.assertRaisesRegex(ValueError, reason):
                gate.blocking_order([attempt(again, wb)], 1, rtl=False, accepted={
                    (100, 1): (2, "miss", 9), (100, again): (again + 1, "hit", 12)})
        hit: gate.Row = {"pc": 104, "instruction": "0005be83", "issue": [4], "wb": [13],
                         "memory_response": [7], "events": [[4, "issue", 1], [5, "lsq", 1],
                                                            [7, "response", 1], [13, "wb", 1]]}
        with self.assertRaisesRegex(ValueError, "overlapping fill or hit"):
            gate.blocking_order([attempt(), hit], 1, rtl=False, accepted=accepted | {(104, 4): (5, "hit", 7)})
        # A late response does not excuse early D$ acceptance. A queued
        # LSQ request that actually reaches the cache after Grant is legal.
        hit.update(memory_response=[11], events=[[4, "issue", 1], [5, "lsq", 1],
                                                [11, "response", 1], [13, "wb", 1]])
        with self.assertRaisesRegex(ValueError, "overlapping fill or hit"):
            gate.blocking_order([attempt(), hit], 1, rtl=False, accepted=accepted | {(104, 4): (8, "hit", 11)})
        gate.blocking_order([attempt(), hit], 1, rtl=False, accepted=accepted | {(104, 4): (9, "hit", 11)})

    def cold_step(self) -> Path:
        j = self.j
        j.probes["mem"].update(metric="aggregate", N="1")
        put(j.source / "cpu/probes.tsv", gate.tsv(j.probes.values(), gate.strings(j.contract["probes"])))
        self.j = j = gate.Judge(self.root, j.source)
        j.manifests_cpu()
        self.baseline()
        collect(j, "step-9/mem/bm", j.dev, "mem")
        bm = self.root / "measure/step-9/mem/bm/mem"
        put(j.source / "carry-forward.tsv", gate.tsv([dict(test="mem", metric="aggregate", ordinal=0,
            error_cycles=-20, owner=10, evidence="proof.txt", introduced=9)], gate.CARRY))
        put(self.root / "proof.txt", "lower hierarchy timing")
        return bm

    def test_multi_attempt_cold_replay_with_timing_debt(self) -> None:
        bm = self.cold_step()
        put(bm / "cache.json", {"minor": [[100, 1, 2, "release", 4], [100, 9, 10, "miss", 66],
                                         [100, 66, 67, "hit", 73]],
                                "rtl": [[100, 1, 2, "nack", 4], [100, 9, 12, "miss", 66],
                                        [100, 66, 67, "hit", 69]]})
        row = dict(pc=100, pc_ordinal=0, instruction="00063e03", operand_ready=None,
                   issue=[1, 9, 66], memory_response=[66, 73], wb=[74], branch_history=[])
        events = [[1, "issue", 1], [2, "lsq", 1], [2, "release", 1], [4, "handoff", 1],
                  [4, "nack", 1], [9, "issue", 1], [10, "lsq", 1], [12, "nack", 1],
                  [66, "response", 1], [66, "grant", 1], [66, "issue", 1],
                  [67, "lsq", 1], [73, "response", 1], [74, "wb", 1]]
        rtl = events[:2] + events[4:7] + [[10, "release_ack", 1], events[7]] + events[9:12]
        rtl += [[69, "response", 1], [69, "wb", 1]]
        put(self.root / "measure/rtl/all/rtl/mem/trace.jsonl", dict(row, events=rtl, memory_response=[69], wb=[69]))
        for index, reason in ((5, "distinct ID"), (7, "missing nack"), (9, "refill is not a hit")):
            with self.subTest(removed=events[index]):
                damaged = events[:index] + events[index+1:]
                put(bm / "trace.jsonl", dict(row, events=damaged,
                    issue=[t for t, kind, _ in damaged if kind == "issue"]))
                self.assertIn(reason, gate.string(self.cli("step 9 mem", 2)["error"]))
        early = events[:8] + [[65, "issue", 1]] + events[8:10] + events[11:]
        put(bm / "trace.jsonl", dict(row, events=early, issue=[1, 9, 65]))
        self.assertIn("before Grant", gate.string(self.cli("step 9 mem", 2)["error"]))
        put(bm / "trace.jsonl", dict(row, events=events))
        self.assertTrue(self.cli("step 9 mem")["ok"])

    def test_rtl_independent_hit_during_refill(self) -> None:
        bm = self.cold_step()
        trace = self.root / "measure/rtl/all/rtl/mem/trace.jsonl"
        # cold_ld: an older load kills two S1 slots before the independent
        # load succeeds. Neither killed request is a hit.
        first = dict(pc=100, pc_ordinal=0, instruction="00063e03", operand_ready=None,
                     issue=[143, 155, 167], memory_response=[170], wb=[170], branch_history=[],
                     events=[[143, "issue", 1], [144, "lsq", 1], [146, "nack", 1],
                             [155, "issue", 1], [156, "lsq", 1], [156, "release_ack", 1],
                             [158, "nack", 1], [167, "issue", 1], [167, "grant", 1],
                             [168, "lsq", 1], [170, "response", 1], [170, "wb", 1]])
        def hit(issue: int, reply: int) -> str:
            second = dict(first, pc=104, instruction="0005be83", issue=[144, 156, issue],
                          memory_response=[reply], wb=[171],
                          events=[[144, "issue", 1], [145, "lsq", 1], [156, "issue", 1],
                                  [157, "lsq", 1], [issue, "issue", 1], [issue + 1, "lsq", 1],
                                  [reply, "response", 1], [171, "wb", 1]])
            return gate.encode(first) + "\n" + gate.encode(second) + "\n"

        miss = dict(first, issue=[1, 9], memory_response=[9, 12], wb=[12],
                    events=[[1, "issue", 1], [2, "lsq", 1], [4, "nack", 1], [9, "response", 1],
                            [9, "grant", 1], [9, "issue", 1], [10, "lsq", 1], [12, "response", 1], [12, "wb", 1]])
        load = dict(first, pc=104, instruction="0005be83", issue=[10], memory_response=[13], wb=[13],
                    events=[[10, "issue", 1], [11, "lsq", 1], [13, "response", 1], [13, "wb", 1]])
        put(bm / "trace.jsonl", gate.encode(miss) + "\n" + gate.encode(load) + "\n")
        cache = {"minor": [[100, 1, 2, "miss", 9], [100, 9, 10, "hit", 12], [104, 10, 11, "hit", 13]],
                 "rtl": [[100, 143, 144, "nack", 146], [100, 155, 158, "miss", 167],
                         [100, 167, 168, "hit", 170], [104, 168, 169, "hit", 171]]}
        put(bm / "cache.json", cache)
        for issue, reply in ((163, 166), (165, 171)):
            put(trace, hit(issue, reply))
            self.assertIn("hit acceptance", gate.string(self.cli("step 9 mem", 2)["error"]))
        cache["rtl"][-1] = [104, 165, 166, "hit", 171]
        put(bm / "cache.json", cache)
        self.assertIn("overlapping fill or hit", gate.string(self.cli("step 9 mem", 2)["error"]))
        cache["rtl"][-1] = [104, 168, 169, "hit", 171]
        put(bm / "cache.json", cache)
        intact = hit(168, 171)
        gate.array(first["events"]).remove([167, "grant", 1])
        put(trace, hit(168, 171))
        self.assertIn("before Grant", gate.string(self.cli("step 9 mem", 2)["error"]))
        put(trace, intact)
        self.assertTrue(self.cli("step 9 mem")["ok"])

    def test_overlapping_refills_on_either_side(self) -> None:
        for rtl in (True, False):
            accepted = {}
            entries: list[gate.Row] = []
            for pc, issue, grant in ((100, 1, 9), (104, 5, 10)):
                accepted[pc, issue] = (issue + (3 if rtl else 1), "miss", grant)
                accepted[pc, grant] = (grant + 1, "hit", grant + 3)
                responses = [] if rtl else [grant]
                entries.append(dict(pc=pc, instruction="00063e03", issue=[issue, grant],
                    memory_response=responses + [grant+3], wb=[grant+3],
                    events=[[issue, "issue", 1], [issue+1, "lsq", 1], [issue+3, "nack", 1],
                            *[[t, "response", 1] for t in responses], [grant, "grant", 1],
                            [grant, "issue", 1], [grant+1, "lsq", 1], [grant+3, "response", 1],
                            [grant+3, "wb", 1]]))
            with self.assertRaisesRegex(ValueError, "overlapping fill or hit"):
                gate.blocking_order(entries, 2, rtl=rtl, accepted=accepted)

    def test_report_only_memory_response(self) -> None:
        self.baseline()
        for n, group in ((9, "mem"), (10, "cache")):
            collect(self.j, f"step-{n}/{group}/bm", self.j.dev)
        _ = self.cli("step 9 mem")
        gate.change(self.root / "measure/step-10/cache/bm/cache/trace.jsonl", memory_response=3)
        self.assertEqual(self.cli("step 10 cache")["divergences"], 1)
        trace = self.j.obj("judged/step-10/first-divergence.jsonl")
        self.assertEqual(trace["stage"], "memory_response")

    def test_swap_ws_at_only_miss(self) -> None:
        self.development("tiled_matmul_ws_At")
        _ = self.cli("freeze")
        self.training()
        _ = self.cli("parity train")
        self.ws("tiled_matmul_ws_At")

    def missing_held(self) -> str:
        (self.root / "measure/candidate/held/bm").mkdir(parents=True)
        self.assertEqual(self.cli("parity held", 2)["error"], "seal: missing nodes/18.json")
        self.step_node(18, 108)
        return gate.string(self.cli("parity held", 2)["error"])

    def steps(self, *, controls: bool = False, miss: str = "resadd", times: dict[str, int] | None = None) -> None:
        def stale_step(base: str, parent: int, when: int, command: str) -> None:
            index = self.root / f"measure/{base}.json"
            saved = index.read_bytes()
            self.step_node(parent, when + 1)
            newer = gate.digest((self.root / f"nodes/{parent}.json").read_bytes())
            gate.change(index, **{f"step{parent}_sha256": newer})
            self.assertIn(f"stale step-{parent} node: measure/{base}",
                          gate.string(self.cli(command, 2)["error"]))
            self.step_node(parent, when)
            _ = index.write_bytes(saved)

        ledger = self.j.source / "carry-forward.tsv"
        for n, group in enumerate(("mem", "cache", "int", "md", "fp", "pred", "front"), 9):
            base = f"step-{n}/{group}/bm"
            collect(self.j, base, self.j.dev, "conv_rect" if n >= 10 else "")
            if n in (10, 14, 15):
                evidence = {14: PRED_CONV, 15: FRONT_CONV}.get(n, f"measure/{base}/conv_rect/run.json")
                row = dict(test="conv_rect", metric="gemmini_conv", ordinal=0, error_cycles=-20,
                           owner=28, introduced=10, evidence=evidence)
                put(ledger, gate.tsv([row], gate.CARRY))
            cmd = f"step {n} {group}"
            if controls and n > 10:
                stale_step(base, n - 1, 80 + 2 * (n - 11), cmd)
            _ = self.cli(cmd)
            if 10 <= n < 15:
                self.step_node(n, 80 + 2 * (n - 10))
            if n == 13:
                self.version()
            if not controls:
                continue
            name = gate.STEP_CONTROLS[n - 9]
            replica = self.root / f"task-{n}/controls" / name / "injected"
            for d in ("inputs", "measure", "judged"):
                _ = shutil.copytree(self.root / d, replica / d,
                                ignore=shutil.ignore_patterns(f"step-{n}") if d == "judged" else None)
            if n > 10:
                for pattern in ("nodes/*.json", "task-*.json", "task-10/*.*"):
                    for source in self.root.glob(pattern):
                        target = replica / source.relative_to(self.root)
                        target.parent.mkdir(exist_ok=True)
                        _ = shutil.copyfile(source, target)
            path = replica / "measure" / base / group
            if n <= 10:
                config = gate.decode((path / "config.json").read_text())
                system = gate.obj(config["system"])
                if n == 9:
                    gate.obj(gate.array(system["cpu"])[0])["executeMaxAccessesInMemory"] = 1
                else:
                    gate.obj(system["l2cache"])["mshrs"] = 32
                put(path / "config.json", config)
                for f in ("run", "record"):
                    gate.change(path / f"{f}.json", config_sha256=gate.digest((path / "config.json").read_bytes()))
                _ = self.control(f"{cmd} --control {name}", 2, "LSQ" if n == 9 else "L2")
            else:
                fault: dict[int, gate.Row] = {
                    11: {"instruction": "LW instead of LB"},
                    12: {"events": [[1, "issue", "separate-div"]]},
                    13: {"instruction": "FADD.S instead of FADD.D"},
                    14: {"branch_history": [128]},
                    15: {"events": [[1, "issue", 1], [2, "update", 2], [3, "update", 2]]},
                }
                trace = replica / gate.ORDER_PROOF / group / "bm.jsonl" if n == 14 else path / "trace.jsonl"
                if n == 14:
                    first, second = trace.read_text().splitlines()
                    put(trace, gate.encode(gate.decode(first) | fault[n]) + "\n" + second + "\n")
                else:
                    gate.change(trace, **fault[n])
                res = self.control(f"{cmd} --control {name}", 1)
                self.assertEqual(res["injected"]["divergences"], 1)
        put(ledger, gate.tsv([], gate.CARRY))
        self.collect_revisit()
        if controls:
            stale_step("step-28/cache/bm", 15, 100, "step 10 cache")
        self.assertEqual(self.cli("step 10 cache")["stage"], "step-28")
        self.step_node(28, 102)
        collect(self.j, "candidate/dev/bm", self.j.dev, miss, times=times)

    def test_floor_and_single_outlier(self):
        j = self.j
        before: gate.Row = {"B0": 0, "passes": []}
        rows = [gate.ratio(k, 100, 100 if n < 25 else 110, True)
                for n, k in enumerate(k for k, active in j.gates.items() if active)]
        self.assertFalse(j.pass_set(rows, before)["ok"])
        rows[25] = gate.ratio(gate.key(rows[25]), 100, 105, True)
        self.assertTrue(j.pass_set(rows, before)["ok"])
