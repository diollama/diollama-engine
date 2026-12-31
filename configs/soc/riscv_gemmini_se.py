"""RISC-V core + Gemmini (RoCC) SoC in gem5 SE mode or bare metal.

    gem5.opt configs/soc/riscv_gemmini_se.py [--cpu atomic|minor|timing|o3]
             [--switch-to minor|timing|o3] [--caches] [--bare-metal] [--num-cores N]
             [--secondary-binary ELF] [--env KEY=VALUE] [--validate-only]
             <binary> [args...]

SE mode runs a static riscv64 Linux binary with emulated syscalls.
--bare-metal runs a bare-metal ELF instead (full system, no OS): it
starts at its entry point in machine mode with physical memory at
0x80000000, and printf / exit go through RISC-V semihosting.

The exit code of the simulated program becomes gem5's exit code; a
Gemmini model fault ends the run with code 1.

--num-cores N builds N identical cores. Gemmini's RoCC port is wired to
core 0 only; a RoCC instruction on another core raises an illegal
instruction exception. With --caches each core has private L1s and all
share the L2. Bare metal starts every hart at the ELF entry (the test
startup code parks the others). In SE mode, with --secondary-binary cores
1..N-1 each run that program; without it every core holds the one process,
which starts on core 0 and whose threads gem5 places on the idle cores as the
program creates them (as gem5's se.py runs a multithreaded program).

--validate-only builds and instantiates the system (writing config.ini
and config.json), prints DIOLLAMA_VALIDATE_OK and exits without simulating.

A guest m5_work_begin (workloads/llama/diollama_roi.h) starts the region of
interest: gem5 dumps the stats gathered so far (the pre-ROI block) and
resets them. With --switch-to the cores also switch there from --cpu to
the detailed model, so a run can fast-forward start-up (e.g. model load)
on --cpu atomic and time only the ROI. Results are unchanged by the
switch; atomic cycle counts are not timing.
With instrumentation on, --dio-switch-at overrides the switch boundary
and --dio-exit-at ends simulation at a coordinator step or layer marker.
"""

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from struct import error as StructError

import m5
from gemmini_options import add_gemmini_options, add_npu_profile, gemmini_overrides
from m5.objects import *
from m5.params import NULL


def dio_marker(text: str) -> tuple[int, int]:
    """Parse a coordinator marker into signed gem5 Int parameters."""
    match = re.fullmatch(r"([0-9]+)(?:\.([0-9]+))?", text)
    if match is None:
        raise argparse.ArgumentTypeError("expected S or S.L")
    try:
        step = int(match[1])
        layer = int(match[2]) if match[2] is not None else -2
    except ValueError as err:
        raise argparse.ArgumentTypeError("marker indices must fit a gem5 Int") from err
    if max(step, layer) > 0x7fffffff:
        raise argparse.ArgumentTypeError("marker indices must fit a gem5 Int")
    return step, layer


def dio_exit_marker(text):
    marker, at, count = text.partition("@")
    if at and not re.fullmatch(r"[1-9][0-9]*", count):
        raise argparse.ArgumentTypeError("expected a positive marker occurrence after @")
    return dio_marker(marker), int(count) if at else 1


def dio_units(text: str) -> tuple[int, list[int]]:
    """Parse DEPTH:N[,N-M...] into a span depth and the unit ordinals it selects."""
    match = re.fullmatch(r"([1-9][0-9]*):([0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*)", text)
    if match is None:
        raise argparse.ArgumentTypeError("expected DEPTH:N[,N-M...]")
    units = set()
    for part in match[2].split(","):
        lo, _, hi = part.partition("-")
        units.update(range(int(lo), int(hi or lo) + 1))
    return int(match[1]), sorted(units)


def dio_preflight(binary: str, instrumentation: bool,
                  gemmini: GemminiRocc) -> int:
    """Check the ELF against actual SimObject parameters before launch."""
    sdk = os.environ.get("DIOLLAMA_SDK")
    root = Path(sdk) if sdk else Path(__file__).resolve().parents[2] / "sdk"
    path = root / "tools/dio_preflight.py"
    spec = importlib.util.spec_from_file_location("dio_preflight", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load DioLlama preflight from {path}")
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    try:
        effective_npu = None
        if preflight.read_npu_profile(binary) is not None:
            config = preflight.npu_config
            fields = {"isa_revision": config.ISA_GEMMINI_AISA_V1,
                      "wired_hart": int(gemmini.host_context),
                      "precision": str(gemmini.precision)}
            fields.update({key: getattr(gemmini, key)
                           for key in config.CONFIG_FIELDS
                           if key not in fields})
            effective_npu = config.build_config(overrides=fields)
        profile = str(gemmini.npu_profile)
        if profile.startswith("gemmini@"):
            # Use the build's gate-qualified record, not the ELF's revision
            # or the structural digest in the profile name.
            path = os.environ.get("DIOLLAMA_ACCELERATOR_BUILD")
            if not path:
                raise ValueError(f"{profile} requires DIOLLAMA_ACCELERATOR_BUILD (build.json)")
            build = json.loads(Path(path).read_text())
            if (not isinstance(build, dict) or build.get("status") != "built"
                    or build.get("profile") != profile):
                raise ValueError(f"accelerator build does not match {profile}")
            record = build.get("preflight")
            if not isinstance(record, dict) or not isinstance(record.get("isa"), dict):
                raise ValueError("accelerator build is missing preflight.isa")
            isa = preflight.npu_config.isa_record(record["isa"])
            execution = preflight.check(binary, instrumentation, effective_npu, isa,
                                        os.environ.get("DIOLLAMA_LEGACY_SHA256"))
            # Studio owns the shared run snapshot. Concurrent gem5 workers
            # each record the SDK decision in their own output directory.
            preflight.record_execution(str(Path(m5.options.outdir) / "accelerator.json"), execution)
        else:
            preflight.check(binary, instrumentation, effective_npu)
        info = preflight.read_build_info(binary) if instrumentation else None
        return info["sdk_version"] if info else 0
    except (preflight.PreflightError, ValueError, OSError, StructError,
            IndexError) as err:
        print(f"DIO preflight failed: {err}", file=sys.stderr)
        sys.exit(2)


parser = argparse.ArgumentParser()
parser.add_argument("--cpu", choices=["atomic", "minor", "timing", "o3"],
                    default="minor")
parser.add_argument("--switch-to", choices=["minor", "timing", "o3"], default="",
                    help="start on --cpu, switch to this CPU at the guest's "
                         "m5_work_begin unless --dio-switch-at is set")
parser.add_argument("--env", action="append", default=[],
                    help="SE mode: KEY=VALUE environment of the program")
parser.add_argument("--instrumentation", choices=["on", "off"], default="off",
                    help="record DioLlama SDK events from a matching ELF")
parser.add_argument("--dio-counters", choices=["on", "off"], default="on",
                    help="record counter and counter-control rows (instrumentation on)")
parser.add_argument("--dio-no-counter-groups", action="store_true",
                    help="QA only: write legacy counter rows for the timing A/B")
parser.add_argument("--dio-states", choices=["on", "off"], default="on",
                    help="record exact per-hart ROI state transitions (instrumentation on)")
parser.add_argument("--dio-sample-ns", type=int, default=0,
                    help="per-hart ROI activity sample period in simulated ns (0 disables)")
parser.add_argument("--dio-switch-at", type=dio_marker, metavar="S[.L]",
                    help="switch at this coordinator marker (instrumentation on)")
parser.add_argument("--dio-units", type=dio_units, metavar="DEPTH:N[,N-M...]",
                    help="in the --dio-switch-at layer, run only these coordinator spans at DEPTH "
                         "(ordinals from 0) on the switch CPU, the rest on --cpu")
parser.add_argument("--dio-exit-at", type=dio_exit_marker, metavar="S[.L][@N]",
                    help="exit at this coordinator marker (instrumentation on)")
# QA-only options (default off): settled readings and cut evidence for the counter protocol.
parser.add_argument("--dio-dump-at-roi-end", action="store_true",
                    help="QA: dump stats (no reset) right after the ROI end rows")
parser.add_argument("--dio-dump-at-units", action="store_true",
                    help="QA: dump stats (no reset) after each handoff's post-switch rows and print "
                         "each DRAM rank's energy read before resume")
parser.add_argument("--dio-dump-at-layers", type=int, metavar="N",
                    help="QA: dump stats (no reset) at the step, layer and part markers of step N "
                         "and at the step marker after it")
parser.add_argument("--dio-report-queued", action="store_true",
                    help="QA: at exit print the commands still queued in the frontend and mark "
                         "unfinished commands in the trace")
parser.add_argument("--dio-qa-stop-after-post", default="", metavar="NAME",
                    help="QA: exit (code 0) right after the frontend queues a post of this command, "
                         "e.g. LOOP_WS")
parser.add_argument("--clock", default="1GHz")
parser.add_argument("--max-tick", type=int, help="absolute simulation tick limit")
parser.add_argument("--rocket", action="store_true",
                    help="shape the Minor core like Rocket (needs --cpu minor)")
parser.add_argument("--iocache-latency", type=int, default=50,
                    help="IOCache tag/data/response latency in cycles (--caches)")
parser.add_argument("--caches", action="store_true",
                    help="private L1I/L1D + shared L2; DMA via an IOCache on the "
                     "shared L2 bus")
parser.add_argument("--mem-size", choices=["2GiB", "4GiB", "8GiB"], default="2GiB",
                    help="physical memory; the program's image, a model's weights "
                         "and its buffers must fit (one DDR3_1600_8x8 channel "
                         "holds 8GiB)")
parser.add_argument("--trace", default="",
                    help="write a Chrome/Perfetto trace JSON to this file "
                         "in the output directory")
parser.add_argument("--trace-dma-requests", action="store_true",
                    help="with --trace: one DMA slice per request instead of "
                         "one per command and direction")
parser.add_argument("--function-trace", action="store_true",
                    help="write ftrace.<cpu> in the output directory: the tick "
                         "at which each committed instruction entered another "
                         "function (the binary's symbols), from the timed CPU "
                         "only, so with --switch-to it covers the ROI")
parser.add_argument("--checkpoint-dir", default="",
                    help="write a checkpoint at each m5_checkpoint of the "
                         "guest, as <dir>/cpt.<n> in order, and go on")
parser.add_argument("--checkpoint-raw", action="store_true",
                    help="write checkpoint memory as a sparse raw file")
parser.add_argument("--checkpoint-at-start", action="store_true",
                    help="with --checkpoint-dir: write cpt.0 before the first "
                         "instruction and exit (a start for fastforward.py)")
parser.add_argument("--exit-after-checkpoint", action="store_true",
                    help="with --checkpoint-dir: end after the first checkpoint")
parser.add_argument("--restore", default="",
                    help="start from this checkpoint directory (the same "
                         "program and system as the run that wrote it)")
parser.add_argument("--init-param", type=int, default=0,
                    help="system.init_param: what the guest's "
                         "m5_init_param returns (llama: the segment)")
parser.add_argument("--function-trace-scope", default="",
                    help="with --function-trace: write only from the entry to "
                         "a function whose symbol contains this text until "
                         "the CPU is back in its caller (that line included)")
parser.add_argument("--togsim-trace", default="",
                    help="write a TOGSim-format instruction trace to this "
                         "file in the output directory")
parser.add_argument("--serial", action="store_true",
                    help="Gemmini runs one command at a time (reference)")
parser.add_argument("--bare-metal", action="store_true",
                    help="run a bare-metal ELF (semihosting I/O) instead of "
                         "an SE-mode Linux binary")
parser.add_argument("--calibration-memory-trace", action="store_true",
                    help="record accepted line requests and responses in HTIF calibration")
parser.add_argument("--calibration-htif", action="store_true",
                    help="use the Rocket boot ROM, timed tohost reads and functional console")
parser.add_argument("--calibration-tsi", metavar="RTL_ELF",
                    help="replay the paired RTL ELF load for Rocket BM calibration")
parser.add_argument("--rocket-align", type=lambda text: int(text, 0), nargs=3,
                    metavar=("PC", "BASE", "SIZE"),
                    help="SE/BM comparison only: before the instruction at PC commits, empty the "
                         "L1 caches and the IOCache, write back the L2, reset the Rocket "
                         "predictor and the L1 and L2 victim selectors, and let the L2 hold the "
                         "region at BASE. Other L2 lines are not invalidated, though the fills "
                         "may evict some, and the DRAM keeps its state")
parser.add_argument("--num-cores", type=int, default=1,
                    help="cores; the NPU is attached to core 0 only")
parser.add_argument("--secondary-binary", default="",
                    help="SE mode: program run by cores 1..N-1; without it the "
                         "cores take the one program's threads")
parser.add_argument("--validate-only", action="store_true",
                    help="instantiate, write config.json and exit")
add_npu_profile(parser)
add_gemmini_options(parser)
parser.add_argument("binary")
parser.add_argument("args", nargs=argparse.REMAINDER)
args = parser.parse_args()
if args.calibration_memory_trace and not args.calibration_htif:
    parser.error("--calibration-memory-trace requires --calibration-htif")
if args.calibration_htif and (not args.calibration_tsi or args.calibration_tsi != args.binary):
    parser.error("--calibration-htif requires the executed ELF as --calibration-tsi")
if args.calibration_tsi and not (
        args.rocket and args.bare_metal and args.caches and args.cpu == "minor"
        and args.num_cores == 1 and not args.switch_to and not args.restore):
    parser.error("--calibration-tsi requires a fresh single-core cached Rocket BM run")
if args.rocket_align and not (
        args.rocket and args.caches and args.cpu == "minor" and args.num_cores == 1
        and args.bare_metal == args.calibration_htif and args.instrumentation == "off"
        and not (args.switch_to or args.restore or args.checkpoint_dir)):
    parser.error("--rocket-align requires a fresh single-core cached Rocket run, "
                 "SE or --calibration-htif, without instrumentation")
gemmini_params = gemmini_overrides(args)
args.dio_exit_at, exit_remaining = args.dio_exit_at or (None, 0)
if args.num_cores < 1:
    parser.error("--num-cores must be at least 1")
if args.dio_sample_ns < 0:
    parser.error("--dio-sample-ns must be nonnegative")
instrumentation = args.instrumentation == "on"
first_marker = args.dio_switch_at or args.dio_exit_at
if first_marker is not None and not instrumentation:
    parser.error("--dio-switch-at and --dio-exit-at require --instrumentation on")
if args.dio_units and not (args.dio_switch_at and args.switch_to):
    parser.error("--dio-units requires --dio-switch-at and --switch-to")
if ((args.dio_dump_at_roi_end or args.dio_dump_at_units or args.dio_dump_at_layers is not None)
        and not instrumentation):
    parser.error("--dio-dump-at-* require --instrumentation on")
if args.dio_dump_at_units and not args.dio_units:
    parser.error("--dio-dump-at-units requires --dio-units")
if args.dio_dump_at_layers is not None and not 0 <= args.dio_dump_at_layers <= 0x7ffffffe:
    parser.error("--dio-dump-at-layers must be a step index")

system = System()
system.clk_domain = SrcClockDomain(clock=args.clock,
                                   voltage_domain=VoltageDomain())
system.mem_mode = "atomic" if args.cpu == "atomic" else "timing"
system.mem_ranges = [AddrRange(0x80000000 if args.bare_metal else 0,
                               size=args.mem_size)]

cpu_class = {"atomic": RiscvAtomicSimpleCPU, "minor": RiscvMinorCPU,
             "timing": RiscvTimingSimpleCPU, "o3": RiscvO3CPU}
system.cpu = [cpu_class[args.cpu](cpu_id=i) for i in range(args.num_cores)]
switch_cpus = [cpu_class[args.switch_to](cpu_id=i, switched_out=True)
               for i in range(args.num_cores)] if args.switch_to else []
if switch_cpus:
    system.switch_cpus = switch_cpus
# Unit switching moves only the cores whose thread runs in the checkpoint. A halted core keeps both
# CPUs switched out: an O3 core that never ran a thread cannot drain, an atomic one forbids timing mode.
unit_cores = list(range(args.num_cores))
if args.dio_units and args.restore:
    halted, core = set(), None
    for line in open(Path(args.restore) / "m5.cpt"):
        if line.startswith("["):
            match = re.fullmatch(r"\[system\.cpu(\d+)\.xc\.0\]\n", line)
            core = int(match[1]) if match else None
        elif core is not None and line == "_status=3\n":
            halted.add(core)
    unit_cores = [i for i in unit_cores if i not in halted]
    for i in halted:
        system.cpu[i].switched_out = True
def rocket_fu_pool():
    # ID to WB is three cycles even for ADD. EX forwards two cycles
    # before WB; a load's returnCycle already denotes its bypass stage.
    # Keep the original indices, append the scalar S and D pipes.
    no_ex = [1, 2, 3, 4, 5, 6, 7]
    # RISC-V getEMI keeps the instruction in the low bits. Restrict the
    # byte/half rule to integer loads; AMOs use the same MemRead class.
    def load(name, mask, match, assumed):
        return MinorFUTiming(description=name, mask=mask, match=match,
                             opClasses=minorMakeOpClassSet(["MemRead"]),
                             srcRegsRelativeLats=[2], extraAssumedLat=assumed)

    mem = MinorDefaultMemFU(opLat=1, cantForwardFromFUIndices=no_ex, timings=[
        load("LB/LBU/LH/LHU", 0x207f, 0x03, 2),
        load("LW/LWU/LD", 0x207f, 0x2003, 1),
        load("C.LW/C.LD", 0xc003, 0x4000, 1),
        load("C.LWSP/C.LDSP", 0xc003, 0x4002, 1),
        load("LR/AMO", 0x7f, 0x2f, 1),
        MinorFUTiming(description="FP load", srcRegsRelativeLats=[2],
                      opClasses=minorMakeOpClassSet(["FloatMemRead"]),
                      extraAssumedLat=3),
        MinorFUTiming(description="Mem", srcRegsRelativeLats=[2],
                      extraAssumedLat=2),
    ])
    mem.opClasses = minorMakeOpClassSet([
        *(str(op.opClass) for op in mem.opClasses.opClasses),
        "SimdUnitStrideSegmentedLoad", "SimdUnitStrideSegmentedStore",
        "SimdUnitStrideSegmentedFaultOnlyFirstLoad",
        "SimdStrideSegmentedLoad", "SimdStrideSegmentedStore",
    ])

    alu = MinorDefaultIntFU(opLat=3, issueLat=1, cantForwardFromFUIndices=no_ex, timings=[
        MinorFUTiming(description="JALR", mask=0x707f, match=0x67,
                      srcRegsRelativeLats=[2], extraAssumedLat=1),
        MinorFUTiming(description="C.JALR", mask=0xf07f, match=0x9002,
                      srcRegsRelativeLats=[2], extraAssumedLat=1),
        MinorFUTiming(description="RoCC response", mask=0x707f, match=0x707b,
                      srcRegsRelativeLats=[2], extraAssumedLat=2),
        MinorFUTiming(description="Int", srcRegsRelativeLats=[2]),
    ])
    # Multiplier.scala: ID -> EX request, iterations, then done.
    # MULW starts halfway through; division includes count == XLEN.
    def iterative(name, match, iterations):
        return MinorFUTiming(description=name, mask=0xfe00707f, match=match,
                             srcRegsRelativeLats=[2], extraAssumedLat=iterations + 2 - 3)

    md = MinorFU(opClasses=minorMakeOpClassSet(["IntMult", "IntDiv"]),
                 opLat=3, issueLat=1, cantForwardFromFUIndices=no_ex,
                 timings=[
                     iterative("MUL", 0x02000033, 64 // 8),
                     iterative("MULH", 0x02001033, 64 // 8),
                     iterative("MULHSU", 0x02002033, 64 // 8),
                     iterative("MULHU", 0x02003033, 64 // 8),
                     iterative("MULW", 0x0200003b, 32 // 8),
                     *[iterative(name + suffix, 0x02000000 | (fn << 12) | op, 64 + 1)
                       for suffix, op in (("", 0x33), ("W", 0x3b))
                       for fn, name in enumerate(("DIV", "DIVU", "REM", "REMU"), 4)],
                 ])
    fma = ["FloatAdd", "FloatMult", "FloatMultAcc"]
    scalar = fma + ["FloatCmp", "FloatCvt", "FloatMisc", "FloatDiv", "FloatSqrt"]
    simd = MinorDefaultFloatSimdFU(cantForwardFromFUIndices=[1, 4], timings=[
        MinorFUTiming(description="Scalar S/D", mask=1 << 26, match=0, srcRegsRelativeLats=[],
                      opClasses=minorMakeOpClassSet(scalar), suppress=True),
        MinorFUTiming(description="FloatSimd", srcRegsRelativeLats=[2]),
    ])

    def floating(fmt, depth, precision):
        # FPU.scala: EX starts the pipe one cycle after ID. Only pipes
        # deeper than three stages need the extra scoreboard-clear cycle.
        # All retire at scalar WB; extraAssumedLat describes RAW/WAW.
        def rule(name, ops, interval):
            return MinorFUTiming(description=name, mask=3 << 25, match=fmt << 25,
                                 opClasses=minorMakeOpClassSet(ops),
                                 srcRegsRelativeLats=[2], extraAssumedLat=interval - 3)

        return MinorFU(opClasses=minorMakeOpClassSet(scalar), opLat=3, issueLat=1,
                       cantForwardFromFUIndices=no_ex, timings=[
            rule("FMA", fma, 1 + depth + int(depth > 3)),
            # HardFloat normal iterations: request at MEM, then one
            # bit/cycle, then scoreboard clear. No special-case speedup.
            rule("Divide", ["FloatDiv"], 2 + precision + 2 + 1),
            rule("Square root", ["FloatSqrt"], 2 + precision + 1),
            # Only real FP destinations retain the fourth-cycle hazard.
            rule("Fast", ["FloatCmp", "FloatCvt", "FloatMisc"], 4),
            MinorFUTiming(description="Other format", srcRegsRelativeLats=[], suppress=True),
        ])

    return MinorFUPool(funcUnits=[
        alu, md,
        simd,
        MinorDefaultPredFU(), mem, MinorDefaultMiscFU(),
        floating(0, 3, 24), floating(1, 4, 53),
    ])


detailed_cpus = switch_cpus or system.cpu
if args.rocket and (args.switch_to or args.cpu) != "minor":
    parser.error("--rocket requires --cpu minor or --switch-to minor")
for cpu in detailed_cpus if args.rocket else []:
    # RocketCore.scala:63-66,293,932: two RVC halfwords can be fetched,
    # but IBuf delivers one decoded instruction; EX and WB are scalar.
    # Frontend.scala:84-86 queues five 4-byte fetch responses. Only the
    # physical refill owns a whole cache line; IBuf feeds a scalar ID.
    for width in ("decodeInputWidth", "executeInputWidth",
                  "executeIssueLimit", "executeCommitLimit",
                  "executeMemoryIssueLimit", "executeMemoryCommitLimit"):
        setattr(cpu, width, 1)
    cpu.executeFuncUnits = rocket_fu_pool()
    cpu.mmu.pmp.pmp_entries = system.cpu[int(cpu.cpu_id)].mmu.pmp.pmp_entries = 8  # RocketCore.scala:39
    cpu.branchPred = BranchPredictor(
        rocketPackets=True,
        btb=RocketBTB(numEntries=28, associativity=28),
        ras=ReturnAddrStack(numEntries=6, rocketStack=True),
        conditionalBranchPred=RocketBHT(),
        indirectBranchPred=NULL,
    )
    cpu.executeSetTraceTimeOnIssue = True
    cpu.executeSetTraceTimeOnCommit = False
    # Frontend.scala:86,139-146; ICache.scala:354-378: redirect kills
    # the old fetch stream, not its cache refill. A hit may proceed.
    cpu.fetch1RedirectUnderMiss = True
    # Frontend.scala: the request and response queue count fetch packets,
    # not cache lines. The cache still allocates and refills 64-byte lines.
    cpu.fetch1LineSnapWidth = 4
    cpu.fetch1LineWidth = 4
    cpu.fetch2InputBufferSize = 5
    cpu.executeRocketMemory = args.caches
    cpu.fetch1ToFetch2BackwardDelay = 0  # S1 BTB selects next lookup
system.membus = SystemXBar()
if args.bare_metal:
    # Physical addresses with no device (e.g. 0, reached by a wrong-path
    # load) get an error response, as on a real bus, instead of aborting
    # gem5; a committed access then raises an access fault.
    system.membus.badaddr_responder = BadAddr()
    system.membus.default = system.membus.badaddr_responder.pio
# Warm 16-byte round trip: RTL RDMA and WDMA ID occupancy were
# exactly 12 cycles/transaction (calib_dma_counters, mvin_4/mvout_8).
# DMA.scala:230-250,521-548 pipeline A before the TileLink D response.
# This floor replaces unrealistically early IOCache hits, not memory misses.
# RocketCore.scala:354-358,905: a FENCE waits for io.rocc.busy in ID, so
# after busy falls it still passes EX and MEM before WB (3) and the next
# instruction retires one cycle later (single retirement).
system.gemmini = GemminiRocc(
                             dma_min_response_cycles=12 if args.rocket and args.caches else 0,
                             fence_release_cycles=3 if args.rocket else 0,
                             trace_file=args.trace,
                             trace_dma_requests=args.trace_dma_requests,
                             togsim_trace_file=args.togsim_trace,
                              serial=args.serial,
                              host_context=0,
                              qa_stop_after_post=args.dio_qa_stop_after_post,
                              **gemmini_params)

sdk_version = dio_preflight(args.binary, instrumentation, system.gemmini)
if instrumentation:
    if args.bare_metal:
        print("DIO preflight failed: instrumentation requires SE mode",
              file=sys.stderr)
        sys.exit(2)
    system.dio_events = DioEventRecorder(
        wired_hart=int(system.gemmini.host_context),
        npu=system.gemmini,
        sdk_version=sdk_version,
        record_counters=args.dio_counters == "on",
        record_counter_groups=not args.dio_no_counter_groups,
        record_states=args.dio_states == "on",
        sample_period=f"{args.dio_sample_ns}ns",
        switch_step=(args.dio_switch_at or (-1, -1))[0],
        switch_layer=(args.dio_switch_at or (-1, -1))[1],
        exit_step=(args.dio_exit_at or (-1, -1))[0],
        exit_layer=(args.dio_exit_at or (-1, -1))[1],
        unit_depth=(args.dio_units or (0, []))[0],
        detailed_units=(args.dio_units or (0, []))[1],
        # A restored layer cut can arrive before the next step marker.
        initial_step=(first_marker[0] if args.restore and first_marker
                      and first_marker[1] >= 0 else -1),
        initial_detailed=args.cpu != "atomic",
        dump_units=args.dio_dump_at_units,
        dump_step=-1 if args.dio_dump_at_layers is None else args.dio_dump_at_layers,
        dump_roi_end=args.dio_dump_at_roi_end,
    )

def observed_port(name, downstream):
    """Trace successful transfers, not rejected attempts, without pushing sender state."""
    if not args.calibration_memory_trace:
        return downstream
    monitor = CommMonitor(disable_latency_hists=True)
    setattr(system, "trace_" + name, monitor)
    monitor.mem_side_port = downstream
    for direction in ("Request", "Response"):
        probe = MemTraceProbe(manager=[monitor], probe_name="Pkt" + direction,
                              trace_file=f"{name}-{direction}.trc",
                              trace_compress=False, with_pc=True)
        setattr(monitor, "trace" + direction, probe)
    return monitor.cpu_side_port


if args.caches:
    for cpu in system.cpu:
        # SocmGemminiCalibConfig.dts: 64 sets, 64-byte lines, 16 KiB per L1.
        cpu.icache = Cache(size="16KiB", assoc=4, tag_latency=1,
                           data_latency=1, response_latency=1,
                           mshrs=8, tgts_per_mshr=16)
        if args.rocket:
            # ICache.scala:360-378: one line refill, independent hit lookup.
            cpu.icache.is_read_only = True
            cpu.icache.mshrs = 1
            cpu.icache.demand_mshr_reserve = 0
            cpu.icache.replacement_policy = RocketTsiRP(instruction=True)
            if args.calibration_tsi and not args.calibration_htif:
                # Legacy paired-ELF replay omits the waiting ROM's first
                # refill. Start one LFSR step after reset in that loader only.
                cpu.icache.replacement_policy.initial_state = 2
        dcache_class = RocketDCache if args.rocket else Cache
        cpu.dcache = dcache_class(size="16KiB", assoc=4, tag_latency=1,
                           data_latency=1, response_latency=1,
                           mshrs=8, tgts_per_mshr=16)
        if args.rocket:
            # DCache.scala:311-354,455: lookup in S1, hit/data in S2.
            cpu.dcache.tag_latency = 2
            cpu.dcache.data_latency = 2
            # HellaCache.scala:254 selects the blocking DCache for nMSHRs=0.
            # One allocated miss blocks the classic data port, not the hit
            # pipeline. Minor's outstanding access limit also counts hits.
            cpu.dcache.mshrs = 1
            cpu.dcache.demand_mshr_reserve = 0
            # ReleaseData streams on the same 16-byte link as GrantData.
            cpu.dcache.release_beat_bytes = 16
            cpu.dcache.wait_for_last_grant = True
    # DMA, instruction fetches and the HTIF poll can also probe a lone hart.
    if args.rocket:
        system.l2bus = RocketProbeDomain(width=16, header_latency=0,
                                         caches=[cpu.dcache for cpu in system.cpu])
    else:
        system.l2bus = L2XBar(width=16, header_latency=0)
    # InclusiveCache Scheduler.scala:71-74,182: A can use 10 of 12 slots;
    # BC and C reserve the rest. Only calibration replays TSI traffic.
    l2_class = RocketTsiCache if args.rocket else Cache
    system.l2cache = l2_class(size="512KiB", assoc=8, tag_latency=1,
                              data_latency=2, response_latency=1,
                              mshrs=10 if args.rocket else 32, tgts_per_mshr=16)
    if args.rocket:
        system.l2cache.clean_copies = True
        # Directory.scala:103-111, MSHR.scala:539-541, SourceD.scala:96-110.
        # The selected way is needed before SourceD can read the data banks.
        # Keep the directory and data stages serial, not a parallel lookup.
        system.l2cache.sequential_access = True
    if args.calibration_tsi:
        system.l2cache.tsi_image = args.calibration_tsi
        system.l2cache.boot_rom = args.calibration_htif
    for cpu in system.cpu:
        if switch_cpus:
            # takeOverFrom() moves the table walker ports to the new core.
            cpu.mmu.connectWalkerPorts(system.l2bus.cpu_side_ports,
                                       system.l2bus.cpu_side_ports)
        cpu.icache_port = cpu.icache.cpu_side
        cpu.dcache_port = cpu.dcache.cpu_side
        cpu.icache.mem_side = system.l2bus.cpu_side_ports
        cpu.dcache.mem_side = observed_port("dc", system.l2bus.cpu_side_ports)
    # Partial-line DMA writes must enter coherence through a cache (as
    # gem5's own IOCache does); a bare requestor on the L2 bus trips the
    # classic-cache check on Modified L1 lines.
    system.iocache = Cache(size="1KiB", assoc=8,
                           tag_latency=args.iocache_latency,
                           data_latency=args.iocache_latency,
                           response_latency=args.iocache_latency,
                           mshrs=20, tgts_per_mshr=12)
    system.gemmini.dma = system.iocache.cpu_side
    # StreamReader is a TL Get master without a private data cache
    # (DMA.scala:130-131,206-213). Shared-bus snoops obtain dirty data
    # from L1D or the write proxy. Keep partial stores on the proxy.
    # The split Get path and measured response floor describe the calibrated
    # Rocket system. Generic cached systems use the configured IOCache for
    # both directions, not a zero-floor bypass for reads only.
    if args.rocket:
        system.gemmini.dma_read = system.l2bus.cpu_side_ports
        system.gemmini.dma_put = system.l2bus.cpu_side_ports
        system.gemmini.put_directory = system.l2bus.snoop_filter
    system.iocache.mem_side = system.l2bus.cpu_side_ports
    system.l2bus.mem_side_ports = observed_port("l2", system.l2cache.cpu_side)
    system.l2cache.mem_side = system.membus.cpu_side_ports
else:
    for cpu in system.cpu:
        if switch_cpus:
            cpu.mmu.connectWalkerPorts(system.membus.cpu_side_ports,
                                       system.membus.cpu_side_ports)
        cpu.icache_port = system.membus.cpu_side_ports
        cpu.dcache_port = system.membus.cpu_side_ports
    system.gemmini.dma = system.membus.cpu_side_ports

for cpu in detailed_cpus:
    cpu.function_trace = args.function_trace
    cpu.function_trace_scope = args.function_trace_scope

for cpu in system.cpu + switch_cpus:
    cpu.createInterruptController()

system.mem_ctrl = MemCtrl()
if args.rocket and args.caches:
    # DRAMSim2 schedules a read transaction after the matching write;
    # visibility in the backing store is not a timing shortcut.
    system.mem_ctrl.write_queue_forwarding = False
    # TestChipIP dramsim2_ini/{DDR3_micron_64M_8B_x4_sg15,system}.ini.
    # Scheme 2 on one channel/rank: row, column, bank, burst offset.
    # CommandQueue.cpp:485-528 closes an idle bank even in open_page
    # mode. Native adaptive close approximates that decision at issue.
    system.mem_ctrl.dram = DDR3_1600_8x8(
        range=system.mem_ranges[0], device_size="256MiB",
        device_bus_width=4, device_rowbuffer_size="1KiB",
        devices_per_rank=16, ranks_per_channel=1, banks_per_rank=8,
        burst_length=8, addr_mapping="RoCoRaBaCh",
        read_buffer_size=32, write_buffer_size=32,
        max_accesses_per_row=4, page_policy="close_adaptive",
        enable_dram_powerdown=True, tCK="1.5ns", tBURST="6ns",
        tCL="15ns", tCWL="13.5ns", tRCD="15ns", tRP="15ns",
        tRAS="36ns", tRRD="6ns", tXAW="30ns", activation_limit=4,
        tRFC="160.5ns", tREFI="7.8us", tWR="15ns", tRTP="7.5ns",
        tWTR="7.5ns", tRTW="3ns", tCS="1.5ns",
        # sg15: tCKE and tXP are 4 CK each. DRAMSim2 has no SREF.
        tCKE="6ns", tXP="6ns", tXS="0ns",
        IDD0="100mA", IDD2P1="10mA", IDD2N="70mA", IDD3P0="60mA",
        IDD3P1="60mA", IDD3N="90mA", IDD4W="255mA", IDD4R="230mA",
        IDD5="305mA", IDD6="9mA",
    )
    system.mem_ctrl.dramsim2_axi = True
    system.mem_ctrl.command_window = "1.5ns"
    system.mem_ctrl.static_frontend_latency = "0ns"
    system.mem_ctrl.static_backend_latency = "0ns"
    # SourceA already models the bridge to AR. SinkD sees a pair of
    # 64-bit beats before it can provide a 128-bit bank word.
    system.membus.width = 8
    system.membus.frontend_latency = 0
    system.membus.forward_latency = 0
    system.membus.snoop_filter.lookup_latency = 0
    system.membus.response_latency = 2
else:
    system.mem_ctrl.dram = DDR3_1600_8x8(range=system.mem_ranges[0])
system.membus.mem_side_ports = observed_port("dram", system.mem_ctrl.port)
system.system_port = (system.l2bus if args.calibration_htif else system.membus).cpu_side_ports
dram_ranks = range(int(system.mem_ctrl.dram.ranks_per_channel))
if instrumentation:
    # Counter protocol rows (docs/diollama-sdk.md section 5): stat path -> dio.counter.<name>.
    counters = [("gemmini.macs", "gemmini_macs"),
                ("gemmini.spadReadRows", "gemmini_spad_read_rows"),
                ("gemmini.spadWriteRows", "gemmini_spad_write_rows"),
                ("gemmini.accReadRows", "gemmini_acc_read_rows"),
                ("gemmini.accWriteRows", "gemmini_acc_write_rows")]
    counters += [(f"mem_ctrl.dram.rank{r}.totalEnergy", f"dram_rank{r}_energy_pj") for r in dram_ranks]
    system.dio_events.counter_stats = [stat for stat, _ in counters]
    system.dio_events.counter_names = [name for _, name in counters]

if args.bare_metal:
    system.workload = RiscvBareMetal(bootloader=args.binary,
                                     semihosting=RiscvSemihosting())
else:
    system.workload = SEWorkload.init_compatible(args.binary)
    main = Process(cmd=[args.binary] + args.args, pid=100, env=args.env)
    for i, cpu in enumerate(system.cpu):
        if i and args.secondary_binary:
            cpu.workload = Process(cmd=[args.secondary_binary], pid=100 + i, env=args.env)
        else:
            cpu.workload = main
    for i, cpu in enumerate(switch_cpus):
        cpu.workload = system.cpu[i].workload
for cpu in system.cpu + switch_cpus:
    cpu.createThreads()
    if args.rocket and cpu in detailed_cpus and cpu.branchPred.rocketPackets:
        if any(isa._effective_riscv_type() != "RV64" for isa in cpu.isa):
            parser.error("Rocket packet scanning requires RV64 (no RV32 C.JAL)")
system.exit_on_work_items = True
system.init_param = args.init_param
# A restore leaves zero pages of the checkpointed memory untouched: the host keeps
# only the pages the program used, so more segments fit in memory at once.
system.is_sparse_restore = bool(args.restore)
if args.checkpoint_raw:
    system.checkpoint_mem_raw = True

if args.calibration_htif:
    import rocket_htif
    system.l2cache.tohost = rocket_htif.mailboxes(args.binary)[0]
    system.l2cache.poll_port = system.l2bus.cpu_side_ports
    rocket_htif.configure(system)
root = Root(full_system=args.bare_metal, system=system)
m5.instantiate(args.restore or None)
if args.max_tick is not None:
    if args.max_tick <= m5.curTick():
        parser.error("--max-tick must follow the initial tick")
    m5.setMaxTick(args.max_tick)
if args.validate_only:
    print("DIOLLAMA_VALIDATE_OK")
    sys.exit(0)
aligned = not args.rocket_align


def align() -> None:
    """Give an SE and a bare-metal run the same L1, predictor and victim selectors,
    and an L2 without dirty lines.

    The classic L2 may have dropped a line that an L1 still holds. Rocket's is
    inclusive, so the region it has warmed up must be there on both sides."""
    global aligned
    m5.drain()
    cpu, = system.cpu
    pc, base, size = args.rocket_align
    cpu.restartHistory(pc)
    for cache in (cpu.icache, cpu.dcache, system.iocache):
        cache.memWriteback()
        cache.memInvalidate()
    # The HTIF loader leaves the image dirty in the L2, the SE loader does not.
    # A dirty L2 line also denies the L1 a writable copy.
    system.l2cache.memWriteback()
    for state in (cpu.dcache, cpu.dcache.replacement_policy,
                  cpu.icache.replacement_policy, system.l2bus):
        state.restart()
    lines = [cpu.physical(va) for va in range(base, base + size, 64)]
    if args.calibration_htif:
        lines.append(int(system.l2cache.tohost) & ~63)  # The host keeps polling it.
    missing = [pa for pa in lines if not system.l2cache.hold(pa)]
    for _ in range(100):  # A random victim can be another of these lines.
        if all([system.l2cache.hold(pa) for pa in lines]):
            break
    else:
        raise RuntimeError("the aligned region does not fit the L2")
    system.l2cache.replacement_policy.restart()  # The fills above advanced it.
    aligned = True
    print(f"DIOLLAMA aligned at {pc:#x} with {len(missing)} L2 fills @ tick {m5.curTick()}",
          file=sys.stderr, flush=True)


def check_aligned() -> None:
    if not aligned:
        print("--rocket-align was never reached", file=sys.stderr)
        sys.exit(2)


if not aligned:
    system.cpu[0].exitBefore(args.rocket_align[0])
if args.calibration_htif:
    import rocket_htif
    rocket_htif.serve(system, args.binary, align)
    check_aligned()
    sys.exit(0)
if args.checkpoint_at_start and args.checkpoint_dir:
    m5.checkpoint(f"{args.checkpoint_dir}/cpt.0")
    print(f"DIOLLAMA checkpoint 0 @ tick {m5.curTick()}", flush=True)
    sys.exit(0)


def cut(at: str) -> None:
    """Before the run ends at `at`: mark unfinished NPU commands in the trace at a cut (dio_exit,
    dio_qa_stop) or with --dio-report-queued, which also prints the frontend's queued commands."""
    if args.dio_report_queued or at == "dio_qa_stop":
        ids = [str(i) for i in system.gemmini.queuedCommandIds()]
        print(" ".join(["DIOLLAMA qa queued", str(len(ids)), *ids]), flush=True)
    if args.dio_report_queued or at in ("dio_exit", "dio_qa_stop"):
        system.gemmini.markTraceUnfinished(at)


switched = False
# The wired hart runs a timed CPU (dio.counter.detailed).
cpu_timed = args.cpu != "atomic"
checkpoints = 0
while True:
    event = m5.simulate()
    cause = event.getCause()
    if cause == "dio_exit":
        exit_remaining -= 1
        if exit_remaining:
            # The recorder prioritizes exit over switch when both name this marker.
            if args.dio_exit_at == args.dio_switch_at and not switched:
                cause = "dio_switch"
            else:
                continue
    elif cause == "dio_switch" and switched:
        continue  # Same-valued layer in a later pass, not a second handoff.
    if cause == "dio_exit":
        system.dio_events.stopActivity()
        # Close the cut marker after any same-tick work its in-event snapshot missed.
        system.dio_events.markClose("step" if args.dio_exit_at[1] == -2 else "layer")
        system.dio_events.snapshotCountersNow()
        cut(cause)
        print(f"Exiting @ tick {m5.curTick()} because dio exit (code 0)")
        sys.exit(0)
    if cause == "dio_qa_stop":
        cut(cause)
        print(f"Exiting @ tick {m5.curTick()} because dio qa stop (code 0)")
        sys.exit(0)
    if cause == "dio_dump":
        m5.stats.dump()
        continue
    if cause in ("workbegin", "dio_switch"):
        boundary_tick = m5.curTick()
        m5.stats.dump()
        # A dio_switch cut is a counter handoff; workbegin precedes roi_begin and writes no row.
        handoff = instrumentation and cause == "dio_switch"
        if handoff:
            system.dio_events.markHandoff()
            system.dio_events.markClose("step" if args.dio_switch_at[1] == -2 else "layer")
            system.dio_events.snapshotCountersNow()
        m5.stats.reset()
        if handoff:
            system.dio_events.markEpoch()
            system.dio_events.snapshotCountersNow()
            system.dio_events.rememberCpus()
        if (switch_cpus and not switched
                and (cause == "dio_switch" or args.dio_switch_at is None)):
            restored_roi = bool(args.restore and cause == "dio_switch")
            if instrumentation:
                system.dio_events.stopActivity()
                # The cut owns the drain ticks before switchCpus finishes.
                if restored_roi:
                    system.dio_events.startActivity(True, False)
            m5.switchCpus(system, list(zip(system.cpu, switch_cpus)))
            if instrumentation:
                if restored_roi:
                    system.dio_events.stopActivity()
                system.dio_events.startActivity(restored_roi, True)
            switched = True
            cpu_timed = True
            if instrumentation and cause == "workbegin":
                system.dio_events.setDetailed(True)
            tick = boundary_tick if cause == "dio_switch" else m5.curTick()
            print(f"DIOLLAMA switched to {args.switch_to} @ tick {tick}")
        if handoff:
            system.dio_events.deferHandoffClose(cpu_timed)
        continue
    if cause in ("dio_unit_on", "dio_unit_off"):
        on = cause == "dio_unit_on"
        if set(system.dio_events.busyHarts()) - set(unit_cores):
            print("DIO unit switch: a core halted in the checkpoint is running", file=sys.stderr)
            sys.exit(2)
        pairs = [(system.cpu[i], switch_cpus[i]) for i in unit_cores]
        system.dio_events.stopActivity()
        system.dio_events.markHandoff()
        system.dio_events.snapshotCountersNow()
        system.dio_events.rememberCpus()
        m5.switchCpus(system, pairs if on else [(new, old) for old, new in pairs])
        cpu_timed = on or args.cpu != "atomic"
        system.dio_events.deferHandoffClose(cpu_timed)
        if args.dio_dump_at_units:
            # Baseline of the settle check: after the drain, before resume.
            for r in dram_ranks:
                energy = system.dio_events.readStat(f"mem_ctrl.dram.rank{r}.totalEnergy")
                print(f"DIOLLAMA qa pre-resume rank{r} {energy!r}", flush=True)
        system.dio_events.startActivity(bool(args.restore), True)
        print(f"DIOLLAMA unit switch to {args.switch_to if on else args.cpu} @ tick {m5.curTick()}")
        continue
    if cause == "workend":
        continue
    if cause == "rocket start pc":
        align()
        continue
    if cause == "checkpoint" and args.checkpoint_dir:
        m5.checkpoint(f"{args.checkpoint_dir}/cpt.{checkpoints}")
        print(f"DIOLLAMA checkpoint {checkpoints} @ tick {m5.curTick()}", flush=True)
        checkpoints += 1
        if args.exit_after_checkpoint:
            break
        continue
    break
cut(event.getCause())
check_aligned()
print(f"Exiting @ tick {m5.curTick()} because {event.getCause()} "
      f"(code {event.getCode()})")
sys.exit(event.getCode())
