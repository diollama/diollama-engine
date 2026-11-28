"""RISC-V Linux (full system) + Gemmini (RoCC) SoC.

    gem5.opt configs/soc/riscv_gemmini_fs.py [--cpu minor|timing|o3]
             [--trace trace.json] [--togsim-trace togsim.log] [--serial]
             [--checkpoint-out DIR | --restore DIR]
             <static riscv64 Linux binary> [more binaries...]

Boots Ubuntu 24.04 (gem5 resource riscv-ubuntu-24.04-boot) on an atomic
core, switches to the measured core type once boot finishes, then runs
every binary in order as a user process.

--checkpoint-out DIR saves a checkpoint when boot finishes (before the
first Gemmini command, so the device is empty) and exits. --restore DIR
starts from it on the measured core; the binaries still arrive through
readfile after the restore, so one checkpoint serves every test. The
board options (memory, cores) must match the run that saved it. Binaries travel inside the m5
readfile script (base64), so the disk image is not modified. Around each
binary the script resets and dumps gem5 stats, so stats.txt holds one
block per binary, and prints "SOCM <name> exit=<code>" on the console.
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
from m5.objects import GemminiRocc

from gemmini_options import add_gemmini_options, gemmini_overrides

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", choices=["minor", "timing", "o3"],
                    default="minor")
parser.add_argument("--clock", default="1GHz")
parser.add_argument("--trace", default="")
parser.add_argument("--togsim-trace", default="")
parser.add_argument("--serial", action="store_true")
add_gemmini_options(parser)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--checkpoint-out", type=Path)
mode.add_argument("--restore", type=Path)
parser.add_argument("binaries", nargs="+", type=Path)
args = parser.parse_args()


def guest_script(binaries):
    m5 = "M5=$(command -v m5 || command -v gem5-bridge)"
    # Linux >= 6.6 traps user-mode rdcycle (SIGILL) unless perf_user_access
    # is 2 (legacy direct access); the tests time themselves with rdcycle.
    # The script runs as user gem5, so sudo reads the image's default
    # password (12345) from stdin instead of waiting on the console.
    counters = [
        "echo 2 > /proc/sys/kernel/perf_user_access 2>/dev/null || "
        "echo 12345 | sudo -S -p '' "
        "sh -c 'echo 2 > /proc/sys/kernel/perf_user_access'",
        'echo "SOCM perf_user_access=$(cat /proc/sys/kernel/perf_user_access)"',
    ]
    lines = ["#!/bin/bash", m5] + counters
    for path in binaries:
        payload = base64.b64encode(path.read_bytes()).decode()
        lines += [
            f"base64 -d > /tmp/{path.name} <<'SOCM_EOF'",
            payload,
            "SOCM_EOF",
            f"chmod +x /tmp/{path.name}",
            "$M5 resetstats",
            f"/tmp/{path.name}",
            f'echo "SOCM {path.name} exit=$?"',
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
    num_cores=1,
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
board.set_kernel_disk_workload(**params)

# DMA joins the board's I/O bus, which the cache hierarchy connects to
# memory through its coherent I/O cache.
board.gemmini = GemminiRocc(
    trace_file=args.trace,
    togsim_trace_file=args.togsim_trace,
    serial=args.serial,
    **gemmini_overrides(args),
)
board.gemmini.dma = board.get_io_bus().cpu_side_ports


class SwitchAfterBoot(ExitHandler, hypercall=ExitHypercall.AFTER_BOOT):
    @overrides(ExitHandler)
    def _process(self, simulator):
        if args.checkpoint_out:
            print("SOCM boot done: saving checkpoint to", args.checkpoint_out)
            simulator.save_checkpoint(args.checkpoint_out)
            return
        print("SOCM boot done: switching to", args.cpu)
        processor.switch()

    @overrides(ExitHandler)
    def _exit_simulation(self):
        return bool(args.checkpoint_out)


simulator = Simulator(board=board)
simulator.run()
print("SOCM simulation ended")
