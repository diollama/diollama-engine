"""Check actual config.json from the product and calibration entry points."""

import ast
import json
import math
import sys
from pathlib import Path


def test_rocket_refresh_current() -> None:
    # DDR3_micron_64M_8B_x4_sg15.ini:44. Omitting IDD5 silently selects
    # DDR3_1600_8x8's 235 mA, with no change to any timing measurement.
    config = Path(__file__).resolve().parents[4] / "configs/soc/riscv_gemmini_se.py"
    profile, = (node for node in ast.walk(ast.parse(config.read_text()))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "DDR3_1600_8x8"
                and any(k.arg == "IDD0" for k in node.keywords))
    currents = {k.arg: ast.literal_eval(k.value) for k in profile.keywords
                if k.arg and k.arg.startswith("IDD")}
    assert currents.get("IDD5") == "305mA"


def check(path: Path) -> None:
    system = json.loads(path.read_text())["system"]
    dram = system["mem_ctrl"]["dram"]
    assert math.isclose(dram["IDD5"], 0.305), path
    assert math.isclose(dram["IDD3P0"], 0.06) and math.isclose(dram["IDD3P1"], 0.06), path
    # On a CPU switch the detailed cores own the PMP, not the caches.
    detailed_cpus = system.get("switch_cpus", system["cpu"])
    harts = list(range(len(system["l2bus"]["caches"])))
    for cpus in (system["cpu"], detailed_cpus):
        assert harts and [cpu["cpu_id"] for cpu in cpus] == harts, path
    for core in detailed_cpus:
        assert core["mmu"]["pmp"]["pmp_entries"] == 8, path
    for core in system["cpu"]:
        icache = core["icache"]
        dcache = core["dcache"]
        assert icache["type"] == "Cache"
        assert icache["replacement_policy"]["type"] == "RocketTsiRP", path
        assert icache["replacement_policy"]["instruction"] is True
        assert dcache["type"] == "RocketDCache"
        assert dcache["replacement_policy"]["type"] == "RocketDCacheRP"
    l2 = system["l2cache"]
    assert l2["type"] == "RocketTsiCache"
    assert l2["replacement_policy"]["type"] == "RocketTsiRP"
    assert l2["replacement_policy"]["instruction"] is False
    assert l2["clean_copies"] and l2["sequential_access"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("expected one or more Rocket config.json paths")
    for arg in sys.argv[1:]:
        check(Path(arg))
