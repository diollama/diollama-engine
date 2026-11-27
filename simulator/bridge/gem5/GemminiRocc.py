from m5.objects.ClockedObject import ClockedObject
from m5.params import *
from m5.proxy import *


class GemminiRocc(ClockedObject):
    """Gemmini (socmulator_npu GemminiDevice) attached as a RoCC
    accelerator to the RISC-V cores of one System, in SE mode."""

    type = "GemminiRocc"
    cxx_header = "bridge/gem5/gemmini_rocc.hh"
    cxx_class = "gem5::GemminiRocc"

    system = Param.System(Parent.any, "System whose cores issue commands")
    dma = RequestPort("DMA port into the memory system")
    dma_read = RequestPort("Optional coherent non-allocating Get path")
    dma_put = RequestPort("Optional non-allocating Put to the shared cache")
    put_directory = Param.SnoopFilter(NULL, "Directory of the dma_put crossbar")
    dma_min_response_cycles = Param.Unsigned(
        0, "Minimum coherent DMA transaction round trip in device cycles"
    )

    rs_entries_load = Param.Unsigned(8, "RS entries, load queue (RTL 8)")
    rs_entries_execute = Param.Unsigned(16, "RS entries, execute queue (RTL 16)")
    rs_entries_store = Param.Unsigned(4, "RS entries, store queue (RTL 4)")
    serial = Param.Bool(
        False, "Run one command at a time (reference order)"
    )
    dma_requests_in_flight = Param.Unsigned(32, "Host port slots (16 reader + 16 writer IDs)")
    config_cycles = Param.Unsigned(1, "CONFIG_* latency")
    load_commands_in_flight = Param.Unsigned(
        2, "MVINs waiting for DMA at once (RTL nCmds on D16)"
    )
    store_commands_in_flight = Param.Unsigned(
        2, "MVOUTs waiting for DMA at once (RTL nCmds on D16)"
    )
    ex_in_flight = Param.Unsigned(5, "Overlapping mesh operations (RTL >= 5)")
    ex_min_rows = Param.Unsigned(4, "Mesh rows per COMPUTE floor (RTL 4)")
    ex_latency_cycles = Param.Unsigned(
        37,
        "D16 last input edge to tagged EX completion: 38 clocks measured "
        "on RTL (calib-t2c/micro-tap.log). Pass duration already includes "
        "the last input clock, so append 37.",
    )
    trace_file = Param.String(
        "", "Chrome/Perfetto trace JSON in the output dir ('' = off)"
    )
    togsim_trace_file = Param.String(
        "", "TOGSim-format instruction trace in the output dir ('' = off)"
    )
    stop_on_fault = Param.Bool(
        True, "End the simulation on a model fault (run is invalid)"
    )
