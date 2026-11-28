from m5.objects.NpuBridge import NpuBridge


class GemminiRocc(NpuBridge):
    """RISC-V RoCC frontend for the Gemmini device."""

    type = "GemminiRocc"
    cxx_header = "bridge/gem5/rocc_frontend.hh"
    cxx_class = "gem5::RoccFrontend"
