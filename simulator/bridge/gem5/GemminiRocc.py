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

    rs_entries_load = Param.Unsigned(8, "RS entries, load queue (RTL 8)")
    rs_entries_execute = Param.Unsigned(16, "RS entries, execute queue (RTL 16)")
    rs_entries_store = Param.Unsigned(4, "RS entries, store queue (RTL 4)")
    serial = Param.Bool(
        False, "Run one command at a time (reference order)"
    )
    dma_requests_in_flight = Param.Unsigned(16, "Outstanding DMA requests")
    config_cycles = Param.Unsigned(1, "CONFIG_* latency")
    preload_cycles_per_row = Param.Unsigned(1, "PRELOAD cycles per row")
    compute_fixed_cycles = Param.Unsigned(4, "COMPUTE fill/drain cycles")
    compute_cycles_per_row = Param.Unsigned(1, "COMPUTE cycles per A row")
    trace_file = Param.String(
        "", "Chrome/Perfetto trace JSON in the output dir ('' = off)"
    )
    togsim_trace_file = Param.String(
        "", "TOGSim-format instruction trace in the output dir ('' = off)"
    )
    stop_on_fault = Param.Bool(
        True, "End the simulation on a model fault (run is invalid)"
    )
