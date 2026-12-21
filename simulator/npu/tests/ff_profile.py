"""Exercise the real config.json reader and ctypes ABI without a guest."""

import ctypes
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    machine = runpy.run_path(str(root / "workloads/llama/fastforward.py"))["Machine"]
    host = machine.__new__(machine)
    host.phys = bytearray(4096)
    host._phys_ptr = ctypes.c_uint8.from_buffer(host.phys)
    host.ptable = {}
    os.environ["DIOLLAMA_FFG_LIBRARY"] = sys.argv[1]
    config = {
        "npu_profile": "toy",
        "input_bits": 8, "array_output_bits": 20, "accumulator_bits": 32,
        "dim": 16, "spad_banks": 4, "spad_bank_rows": 4096, "acc_banks": 2,
        "acc_rows": 1024, "dma_max_bytes": 64, "dma_bus_bits": 128, "dataflow": "both",
        "rs_entries_load": 8, "rs_entries_execute": 16, "rs_entries_store": 4,
        "serial": False, "dma_requests_in_flight": 32, "xacts_per_stream": 16,
        "sp_read_delay": 4, "acc_scale_latency": 8, "config_cycles": 1,
        "load_commands_in_flight": 0, "store_commands_in_flight": 0,
        "ex_in_flight": 5, "ex_min_rows": 4, "ex_latency_cycles": 37,
    }
    system = {"gemmini": config, "clk_domain": {"clock": [1000]},
              "cpu": {"workload": {"cwd": "/", "cmd": ["guest"]}}}
    with tempfile.TemporaryDirectory() as directory:
        host.config = Path(directory) / "config.json"
        host.config.write_text(json.dumps({"system": system}), encoding="utf-8")
        host._make_gemmini()

    lib = host.lib
    lib.ffg_destroy.argtypes = [ctypes.c_void_p]
    lib.ffg_destroy.restype = None
    try:
        rd = ctypes.c_uint64()
        answered = lib.ffg_issue(host.gemmini, 0x40FB, 0, 0, 0, ctypes.byref(rd))
        if answered != 1 or rd.value != 7 or lib.ffg_faults(host.gemmini):
            raise AssertionError(f"expected retirement at tick 7, got {answered=}, rd={rd.value}")
        print("fastforward.py: ffg_create_profile(toy) retired at tick 7")
    finally:
        lib.ffg_destroy(host.gemmini)


if __name__ == "__main__":
    main()
