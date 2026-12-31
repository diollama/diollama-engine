# SPDX-License-Identifier: BSD-3-Clause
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
    fence_release_cycles = Param.Cycles(
        0,
        "Cycles a FENCE that waited for the accelerator still needs after "
        "busy falls: the host core's distance from its interlock stage to "
        "retirement (0: retire at once). The CPU owns the retirement slot.",
    )
