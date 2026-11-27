"""RISC-V core + Gemmini (RoCC) SoC in gem5 SE mode or bare metal.

    gem5.opt configs/soc/riscv_gemmini_se.py [--cpu minor|timing|o3]
             [--caches] [--bare-metal] <binary> [args...]

SE mode runs a static riscv64 Linux binary with emulated syscalls.
--bare-metal runs a bare-metal ELF instead (full system, no OS): it
starts at its entry point in machine mode with physical memory at
0x80000000, and printf / exit go through RISC-V semihosting.

The exit code of the simulated program becomes gem5's exit code; a
Gemmini model fault ends the run with code 1.
"""

import argparse
import sys

import m5
from m5.objects import *

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", choices=["minor", "timing", "o3"], default="minor")
parser.add_argument("--clock", default="1GHz")
parser.add_argument("--caches", action="store_true",
                    help="private L1I/L1D + shared L2; DMA via an IOCache on the "
                         "memory bus")
parser.add_argument("--trace", default="",
                    help="write a Chrome/Perfetto trace JSON to this file "
                         "in the output directory")
parser.add_argument("--togsim-trace", default="",
                    help="write a TOGSim-format instruction trace to this "
                         "file in the output directory")
parser.add_argument("--serial", action="store_true",
                    help="Gemmini runs one command at a time (reference)")
parser.add_argument("--bare-metal", action="store_true",
                    help="run a bare-metal ELF (semihosting I/O) instead of "
                         "an SE-mode Linux binary")
parser.add_argument("binary")
parser.add_argument("args", nargs=argparse.REMAINDER)
args = parser.parse_args()

system = System()
system.clk_domain = SrcClockDomain(clock=args.clock,
                                   voltage_domain=VoltageDomain())
system.mem_mode = "timing"
system.mem_ranges = [AddrRange(0x80000000 if args.bare_metal else 0,
                               size="2GiB")]

cpu_class = {"minor": RiscvMinorCPU, "timing": RiscvTimingSimpleCPU,
             "o3": RiscvO3CPU}
system.cpu = cpu_class[args.cpu]()
system.membus = SystemXBar()
if args.bare_metal:
    # Physical addresses with no device (e.g. 0, reached by a wrong-path
    # load) get an error response, as on a real bus, instead of aborting
    # gem5; a committed access then raises an access fault.
    system.membus.badaddr_responder = BadAddr()
    system.membus.default = system.membus.badaddr_responder.pio
system.gemmini = GemminiRocc(trace_file=args.trace,
                             togsim_trace_file=args.togsim_trace,
                             serial=args.serial)

if args.caches:
    system.cpu.icache = Cache(size="32KiB", assoc=8, tag_latency=1,
                              data_latency=1, response_latency=1,
                              mshrs=8, tgts_per_mshr=16)
    system.cpu.dcache = Cache(size="32KiB", assoc=8, tag_latency=1,
                              data_latency=1, response_latency=1,
                              mshrs=8, tgts_per_mshr=16)
    system.l2bus = L2XBar()
    system.l2cache = Cache(size="512KiB", assoc=8, tag_latency=10,
                           data_latency=10, response_latency=10,
                           mshrs=32, tgts_per_mshr=16)
    system.cpu.icache_port = system.cpu.icache.cpu_side
    system.cpu.dcache_port = system.cpu.dcache.cpu_side
    system.cpu.icache.mem_side = system.l2bus.cpu_side_ports
    system.cpu.dcache.mem_side = system.l2bus.cpu_side_ports
    # Partial-line DMA writes must enter coherence through a cache (as
    # gem5's own IOCache does); a bare requestor on the L2 bus trips the
    # classic-cache check on Modified L1 lines.
    system.iocache = Cache(size="1KiB", assoc=8, tag_latency=50,
                           data_latency=50, response_latency=50,
                           mshrs=20, tgts_per_mshr=12)
    system.gemmini.dma = system.iocache.cpu_side
    system.iocache.mem_side = system.membus.cpu_side_ports
    system.l2cache.cpu_side = system.l2bus.mem_side_ports
    system.l2cache.mem_side = system.membus.cpu_side_ports
else:
    system.cpu.icache_port = system.membus.cpu_side_ports
    system.cpu.dcache_port = system.membus.cpu_side_ports
    system.gemmini.dma = system.membus.cpu_side_ports

system.cpu.createInterruptController()

system.mem_ctrl = MemCtrl()
system.mem_ctrl.dram = DDR3_1600_8x8(range=system.mem_ranges[0])
system.mem_ctrl.port = system.membus.mem_side_ports
system.system_port = system.membus.cpu_side_ports

if args.bare_metal:
    system.workload = RiscvBareMetal(bootloader=args.binary,
                                     semihosting=RiscvSemihosting())
else:
    system.workload = SEWorkload.init_compatible(args.binary)
    system.cpu.workload = Process(cmd=[args.binary] + args.args)
system.cpu.createThreads()

root = Root(full_system=args.bare_metal, system=system)
m5.instantiate()
event = m5.simulate()
print(f"Exiting @ tick {m5.curTick()} because {event.getCause()} "
      f"(code {event.getCode()})")
sys.exit(event.getCode())
