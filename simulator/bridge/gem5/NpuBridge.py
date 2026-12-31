# SPDX-License-Identifier: BSD-3-Clause
from m5.objects.ClockedObject import ClockedObject
from m5.params import *
from m5.proxy import *
from m5.SimObject import PyBindMethod


class NpuBridge(ClockedObject):
    """Device timing, DMA ports and tracing shared by NPU frontends."""

    type = "NpuBridge"
    abstract = True
    cxx_header = "bridge/gem5/npu_bridge.hh"
    cxx_class = "gem5::NpuBridge"
    cxx_exports = [PyBindMethod("markTraceUnfinished"), PyBindMethod("queuedCommandIds")]

    system = Param.System(Parent.any, "System whose cores issue commands")
    npu_profile = Param.String("gemmini", "Registered NPU device profile")
    dma = RequestPort("DMA port into the memory system")
    dma_read = RequestPort("Optional coherent non-allocating Get path")
    dma_put = RequestPort("Optional non-allocating Put to the shared cache")
    put_directory = Param.SnoopFilter(NULL, "Directory of the dma_put crossbar")
    dma_min_response_cycles = Param.Unsigned(
        0, "Minimum coherent DMA transaction round trip in device cycles"
    )

    # Gemmini baselineInferenceConfig (RTL 185293e, gemmini_params.h).
    dim = Param.Unsigned(16, "Systolic array rows and columns")
    precision = Param.String("int8", "Element types: int8 (integers of the widths below), or fp32, fp16, bf16 or fp<exponent>_<significand> "
        "for the inputs, the array's results and the accumulator, a colon between them")
    input_bits = Param.Unsigned(8, "Scratchpad element width (int8; fixed by precision otherwise)")
    array_output_bits = Param.Unsigned(20, "Array result width (int8; fixed by precision otherwise)")
    accumulator_bits = Param.Unsigned(32, "Accumulator element width (int8; fixed by precision otherwise)")
    spad_banks = Param.Unsigned(4, "Scratchpad banks")
    spad_bank_rows = Param.Unsigned(4096, "Rows per scratchpad bank")
    acc_banks = Param.Unsigned(2, "Accumulator banks")
    acc_rows = Param.Unsigned(1024, "Total accumulator rows")
    dma_max_bytes = Param.Unsigned(64, "Largest DMA packet, in bytes")
    dma_bus_bits = Param.Unsigned(128, "DMA bus beat width, in bits")
    dataflow = Param.String(
        "both",
        "Array dataflow: both (CONFIG_EX selects), ws or os (fixed; the "
        "CONFIG_EX bit is ignored as in ExecuteController.scala:77,559)",
    )

    rs_entries_load = Param.Unsigned(8, "RS entries, load queue (RTL 8)")
    rs_entries_execute = Param.Unsigned(16, "RS entries, execute queue (RTL 16)")
    rs_entries_store = Param.Unsigned(4, "RS entries, store queue (RTL 4)")
    serial = Param.Bool(
        False, "Run one command at a time (reference order)"
    )
    dma_requests_in_flight = Param.Unsigned(32, "Host port slots (16 reader + 16 writer IDs)")
    xacts_per_stream = Param.Unsigned(16, "DMA source IDs per reader/writer stream")
    sp_read_delay = Param.Unsigned(4, "Scratchpad read pipeline delay")
    acc_scale_latency = Param.Unsigned(8, "Accumulator scale pipeline latency")
    acc_scale_units = Param.Unsigned(
        0, "Scalers on accumulator reads for MVOUT (0 = one per lane)"
    )
    config_cycles = Param.Unsigned(1, "CONFIG_* latency")
    load_commands_in_flight = Param.Unsigned(
        0, "MVIN tracker slots (0 = xacts_per_stream / dim + 1)"
    )
    store_commands_in_flight = Param.Unsigned(
        0, "MVOUT tracker slots (0 = xacts_per_stream / dim + 1)"
    )
    ex_in_flight = Param.Unsigned(5, "Overlapping mesh operations (RTL >= 5)")
    ex_min_rows = Param.Unsigned(4, "Mesh rows per COMPUTE floor (RTL 4)")
    mesh_hop_cycles = Param.Unsigned(0, "Cycles per PE hop (0 = 1 for int8, 3 for fp)")
    mesh_output_delay = Param.Int(-1, "Mesh output delay stages (-1 = 1 for int8, 0 for fp)")
    ex_latency_cycles = Param.Unsigned(
        37,
        "D16 last input edge to tagged EX completion: 38 clocks measured "
        "on RTL (calib-t2c/micro-tap.log). Pass duration already includes "
        "the last input clock, so append 37. Override for other geometries.",
    )
    trace_file = Param.String(
        "", "Chrome/Perfetto trace JSON in the output dir ('' = off)"
    )
    trace_dma_requests = Param.Bool(
        False,
        "Trace every DMA request; default is one DMA slice per command and "
        "direction with its bytes, request count and latencies",
    )
    togsim_trace_file = Param.String(
        "", "TOGSim-format instruction trace in the output dir ('' = off)"
    )
    stop_on_fault = Param.Bool(
        True, "End the simulation on a model fault (run is invalid)"
    )
    qa_stop_after_post = Param.String(
        "",
        "QA only: exit with cause dio_qa_stop right after the frontend "
        "queues a post of this command (e.g. LOOP_WS; '' = off)",
    )
