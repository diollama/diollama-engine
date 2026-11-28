from m5.objects.NpuBridge import NpuBridge
from m5.params import *


class GemminiRocc(NpuBridge):
    """RISC-V RoCC frontend for the Gemmini device."""

    type = "GemminiRocc"
    cxx_header = "bridge/gem5/rocc_frontend.hh"
    cxx_class = "gem5::RoccFrontend"

    host_context = Param.Int(
        0,
        "Context id of the one core whose RoCC port drives this "
        "accelerator; RoCC instructions on any other core are illegal",
    )
