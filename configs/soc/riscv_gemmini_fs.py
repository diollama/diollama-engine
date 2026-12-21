"""RISC-V Linux (full system) + Gemmini (RoCC) SoC.

    gem5.opt configs/soc/riscv_gemmini_fs.py [--cpu minor|timing|o3]
             [--num-cores N] [--validate-only]
             [--trace trace.json] [--togsim-trace togsim.log] [--serial]
             [--checkpoint-out DIR | --restore DIR]
             <static riscv64 Linux binary> [more binaries...]

Boots Ubuntu 24.04 (gem5 resource riscv-ubuntu-24.04-boot) on an atomic
core, switches to the measured core type once boot finishes, then runs
every binary in order as a user process.

--checkpoint-out DIR saves a checkpoint when boot finishes (before the
first Gemmini command, so the device is empty) and exits. --restore DIR
starts from it on the measured core; the binaries still arrive through
readfile after the restore, so one checkpoint serves every test. Restore
requires a checkpoint booted with perf_user_access=2. The
board options (memory, cores) must match the run that saved it. Binaries travel inside the m5
readfile script (base64), so the disk image is not modified. Around each
binary the script resets and dumps gem5 stats, so stats.txt holds one
block per binary, and prints "DIOLLAMA <name> exit=<code>" on the console.

--num-cores N boots N cores with private L1/L2. Gemmini's RoCC port is
wired to core 0 only, so every binary runs pinned to CPU 0 (taskset);
each core count needs its own boot checkpoint. --validate-only builds
and instantiates the board (writing config.json), prints
DIOLLAMA_VALIDATE_OK and exits.
"""

import argparse
import base64
import os
from pathlib import Path

from gem5.components.boards.riscv_board import RiscvBoard
from gem5.components.cachehierarchies.classic.private_l1_private_l2_walk_cache_hierarchy import (
    PrivateL1PrivateL2WalkCacheHierarchy,
)
from gem5.components.memory import DualChannelDDR4_2400
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_switchable_processor import (
    SimpleSwitchableProcessor,
)
from gem5.isas import ISA
from gem5.resources.resource import obtain_resource
from gem5.simulate.exit_handler import ExitHandler, ExitHypercall
from gem5.simulate.simulator import Simulator
from gem5.utils.override import overrides
from gemmini_options import add_gemmini_options, gemmini_overrides
from m5.objects import GemminiRocc

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", choices=["minor", "timing", "o3"],
                    default="minor")
parser.add_argument("--clock", default="1GHz")
parser.add_argument("--trace", default="")
parser.add_argument("--trace-dma-requests", action="store_true",
                    help="with --trace: one DMA slice per request instead of "
                         "one per command and direction")
parser.add_argument("--togsim-trace", default="")
parser.add_argument("--serial", action="store_true")
parser.add_argument("--num-cores", type=int, default=1)
parser.add_argument("--validate-only", action="store_true")
parser.add_argument("--npu-profile", help="Registered NPU device profile")
add_gemmini_options(parser)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--checkpoint-out", type=Path)
mode.add_argument("--restore", type=Path)
parser.add_argument("binaries", nargs="+", type=Path)
args = parser.parse_args()
gemmini_params = gemmini_overrides(args)


def guest_script(binaries):
    m5 = "M5=$(command -v m5 || command -v gem5-bridge)"
    lines = [
        "#!/bin/bash",
        m5,
        'echo "DIOLLAMA perf_user_access=$(cat /proc/sys/kernel/perf_user_access)"',
        'echo "DIOLLAMA cpus=$(nproc)"',
    ]
    for path in binaries:
        payload = base64.b64encode(path.read_bytes()).decode()
        lines += [
            f"base64 -d > /tmp/{path.name} <<'DIOLLAMA_EOF'",
            payload,
            "DIOLLAMA_EOF",
            f"chmod +x /tmp/{path.name}",
            "$M5 resetstats",
            f"taskset -c 0 /tmp/{path.name}",
            f'echo "DIOLLAMA {path.name} exit=$?"',
            "$M5 dumpstats",
        ]
    lines.append("$M5 exit")
    return "\n".join(lines) + "\n"


cpu = {"minor": CPUTypes.MINOR, "timing": CPUTypes.TIMING,
       "o3": CPUTypes.O3}[args.cpu]
processor = SimpleSwitchableProcessor(
    starting_core_type=cpu if args.restore else CPUTypes.ATOMIC,
    switch_core_type=cpu,
    isa=ISA.RISCV,
    num_cores=args.num_cores,
    clk_freq=args.clock,
)
board = RiscvBoard(
    clk_freq=args.clock,
    processor=processor,
    memory=DualChannelDDR4_2400(size="3GiB"),
    cache_hierarchy=PrivateL1PrivateL2WalkCacheHierarchy(
        l1d_size="32KiB", l1i_size="32KiB", l2_size="512KiB"
    ),
)

# Resolve the workload from the pinned metadata in resources/ unless the
# caller chose a resource source, so a run never depends on reaching the
# gem5 resources server (the files themselves come from GEM5_RESOURCE_DIR).
if not {"GEM5_RESOURCE_JSON", "GEM5_RESOURCE_JSON_APPEND", "GEM5_CONFIG"} & set(os.environ):
    os.environ["GEM5_RESOURCE_JSON"] = str(
        Path(__file__).parent / "resources" / "riscv-ubuntu-24.04-boot.json"
    )
workload = obtain_resource("riscv-ubuntu-24.04-boot", resource_version="2.0.0")
params = dict(workload.get_parameters())
params["readfile_contents"] = guest_script(args.binaries)
if args.restore:
    params["checkpoint"] = args.restore
else:
    # Enable user-mode rdcycle during Linux boot, before AFTER_BOOT saves
    # the checkpoint. A restore inherits the setting without rerunning init.
    params["kernel_args"] = [
        *(params.get("kernel_args") or board.get_default_kernel_args()),
        "sysctl.kernel.perf_user_access=2",
    ]
board.set_kernel_disk_workload(**params)

# DMA joins the board's I/O bus, which the cache hierarchy connects to
# memory through its coherent I/O cache.
board.gemmini = GemminiRocc(
    trace_file=args.trace,
    trace_dma_requests=args.trace_dma_requests,
    togsim_trace_file=args.togsim_trace,
    serial=args.serial,
    host_context=0,
    **gemmini_params,
)
board.gemmini.dma = board.get_io_bus().cpu_side_ports


class SwitchAfterBoot(ExitHandler, hypercall=ExitHypercall.AFTER_BOOT):
    @overrides(ExitHandler)
    def _process(self, simulator):
        if args.checkpoint_out:
            print("DIOLLAMA boot done: saving checkpoint to", args.checkpoint_out)
            simulator.save_checkpoint(args.checkpoint_out)
            return
        print("DIOLLAMA boot done: switching to", args.cpu)
        processor.switch()

    @overrides(ExitHandler)
    def _exit_simulation(self):
        return bool(args.checkpoint_out)


simulator = Simulator(board=board)
if args.validate_only:
    simulator._instantiate()
    print("DIOLLAMA_VALIDATE_OK")
    raise SystemExit(0)
simulator.run()
print("DIOLLAMA simulation ended")
