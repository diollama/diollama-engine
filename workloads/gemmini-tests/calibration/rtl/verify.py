"""Verify the physical clock connections, generated structure and checkout pins."""

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

HERE = Path(__file__).resolve().parent
NAME = "chipyard.harness.TestHarness.SocmGemminiCalib1GHzConfig"
SIM = "simulator-chipyard.harness-SocmGemminiCalib1GHzConfig"
BUSES = ("sbus_0", "sbus_1", "mbus_0", "pbus_0", "cbus_0", "fbus_0")
UNCORE = "member_allClocks_uncore_clock"
COMBINER_IN = f"auto_clock_group_combiner_in_{UNCORE}"
AXI_CLOCK = "_chiptop0_axi4_mem_0_clock"


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(label)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, timeout=30
    ).strip()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkout(dest: Path) -> str:
    """Read gitlinks from their parents as well as the actual child HEADs."""
    chip = dest / "chipyard"
    links: list[str] = []
    for line in (HERE / "sources.lock").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        kind, sha, path, *rest = line.split()
        if kind in {"link", "nested", "original"}:
            parent, child = (chip / path, rest[0]) if rest else (chip, path)
            actual = git(parent, "rev-parse", "HEAD:" + child)
            links.append(f"{parent.relative_to(chip)}/{child} {actual} {sha}")
            if kind != "original":
                require(git(parent / child, "rev-parse", "HEAD") == sha, path)
        if kind in {"root", "mirror"}:
            root = chip if kind == "root" else dest / "rocc"
            require(git(root, "rev-parse", "HEAD") == sha, kind)
        if kind in {"input", "header"}:
            root = chip if kind == "input" else dest / "tests"
            require(digest(root / path) == sha, path)
        if kind == "historical":
            require(git(chip, "hash-object", str(dest / "tests" / path)) == sha, path)
    inputs = [
        HERE / "sources.lock",
        HERE / "SocmCalibConfigs.scala",
        *sorted((HERE / "patches").iterdir()),
    ]
    expected = "".join(f"{digest(p)}  {p.relative_to(HERE)}\n" for p in inputs)
    require((dest / "inputs.sha256").read_text() == expected, "build inputs")
    config = chip / "generators/chipyard/src/main/scala/config/SocmCalibConfigs.scala"
    require(digest(config) == digest(HERE / config.name), "Scala config")
    for root, patch in (
        (chip, "targetutils.diff"),
        (chip / "toolchains/riscv-tools/riscv-isa-sim", "fesvr.diff"),
    ):
        _ = git(root, "apply", "--reverse", "--check", str(HERE / "patches" / patch))
    return "\n".join(links)


def load(dest: Path) -> dict[str, str]:
    sims = dest / "chipyard/sims/verilator"
    gen = sims / "generated-src" / NAME
    for suffix in ("", "-debug"):
        binary = sims / (SIM + suffix)
        require(
            binary.stat().st_size > 0 and bool(binary.stat().st_mode & 0o111),
            binary.name,
        )
    data = {
        ext: (gen / f"{NAME}.{ext}").read_text()
        for ext in ("dts", "l2.json", "chisel.log")
    }
    for module in (
        "TestHarness",
        "ChipTop",
        "DigitalTop",
        "TilePRCIDomain",
        "ClockSinkDomain_3",
        "TileResetSetter",
        "TileClockGater",
        "ClockGroupResetSynchronizer",
        "ClockGroupCombiner",
        "ClockGroupParameterModifier_1",
        "ClockGroupAggregator_6",
        "ClockGroupParameterModifier",
        "SystemBus",
        "PeripheryBus",
        "PeripheryBus_1",
        "MemoryBus",
        "FixedClockBroadcast",
        "FixedClockBroadcast_1",
        "FixedClockBroadcast_3",
        "RocketTile",
        "Gemmini",
    ):
        data[module] = (gen / "gen-collateral" / f"{module}.sv").read_text()
    headers = dest / "chipyard/generators/gemmini/software/gemmini-rocc-tests/include"
    data["params"] = (headers / "gemmini_params.h").read_text()
    data["links"] = checkout(dest)
    return data


def single(pattern: str, text: str, label: str) -> str:
    hits = [match[1] for match in re.finditer(pattern, text)]
    require(len(hits) == 1, label)
    return hits[0]


def validate_l2(text: str) -> None:
    match cast("object", json.loads(text)):
        case {
            "banks": [
                {
                    "ways": 8,
                    "blockBytes": 64,
                    "setBits": [6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                }
            ]
        }:
            return
        case _:
            raise ValueError("L2")


def validate_clocks(data: Mapping[str, str], hz: str) -> None:
    """Follow named ports and direct assignments in the pinned, split RTL."""
    rtl = {
        name: re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", text)
        for name, text in data.items()
    }

    def pin(parent: str, cell: str, port: str, label: str) -> str:
        # Only a bare net on this instance counts. Comments, empty connections
        # and a matching port on another instance must not satisfy the check.
        module, instance = cell.split()
        pattern = rf"\b{module}\s+(?:#\s*\([^;]*?\)\s*)?{instance}\s*\(([^;]*)\);"
        body = single(pattern, rtl[parent], label)
        net = single(rf"\.{port}\s*\(([^()]*)\)", body, label).strip()
        require(bool(re.fullmatch(r"\w+", net)), label)
        return net

    def connected(parent: str, cell: str, port: str, net: str, label: str) -> None:
        require(pin(parent, cell, port, label) == net, label)

    def forward(
        parent: str, cell: str, src: str, dst: str, net: str, label: str
    ) -> str:
        """Require the internal pass-through as well as both parent pins."""
        connected(parent, cell, src, net, label)
        module = cell.split()[0]
        driver = single(rf"\bassign\s+{dst}\s*=\s*([^;]+);", rtl[module], label)
        require(driver.strip() == src, label)
        return pin(parent, cell, dst, label)

    harness = rtl["TestHarness"]
    clock = single(
        r"SimDRAM #\([^;]*?\.CLOCK_HZ\((\d+)\)[^;]*?\) simdram \(",
        harness,
        "DRAM clock",
    )
    require(clock == hz, "DRAM clock")
    source = single(
        r"ClockSourceAtFreqMHz #\(\s*\.PERIOD\(([\d.e+-]+)\)\s*\) source \(",
        harness,
        "uncore source",
    )
    require(float(source) == 1.0, "uncore")
    enabled = r"\) source \(\s*\.power\s*\(1'h1\),\s*\.gate\s*\(1'h0\),"
    require(bool(re.search(enabled, harness)), "uncore enabled")
    src = "ClockSourceAtFreqMHz source"
    chip = "ChipTop chiptop0"
    system = "DigitalTop system"
    top = "DigitalTop"
    connected("TestHarness", src, "clk", "_source_clk", "uncore source")
    connected("TestHarness", chip, "clock_uncore_clock", "_source_clk", "harness link")
    domain = "ClockSinkDomain_3"
    prci = f"{domain} prci_ctrl_domain"
    inlet = f"auto_reset_setter_clock_in_{UNCORE}"
    outlet = f"auto_resetSynchronizer_out_{UNCORE}"
    port = f"auto_prci_ctrl_domain_reset_setter_clock_in_{UNCORE}"
    connected("ChipTop", system, port, "clock_uncore_clock", "uncore input")
    connected(top, prci, inlet, port, "PRCI")
    net = inlet
    for cell, incoming, outgoing in (
        ("TileResetSetter reset_setter", "clock_in", "clock_out"),
        ("TileClockGater clock_gater", "clock_gater_in_0", "clock_gater_out"),
        ("ClockGroupResetSynchronizer resetSynchronizer", "in", "out"),
    ):
        src_port = f"auto_{incoming}_{UNCORE}"
        dst_port = f"auto_{outgoing}_{UNCORE}"
        net = forward(domain, cell, src_port, dst_port, net, "PRCI")
    require(net == outlet, "PRCI")
    uncore = pin(top, prci, outlet, "PRCI output")
    combiner = "ClockGroupCombiner clockGroupCombiner"
    connected(top, combiner, COMBINER_IN, uncore, "uncore link")

    # Each row ends at the named bus input, not just the combiner output.
    for bus in BUSES:
        kind = bus.split("_")[0]
        index = ("sbus", "pbus", "fbus", "mbus", "cbus").index(kind)
        sink = f"member_subsystem_{bus}_clock"
        group = f"member_allClocks_subsystem_{bus}_clock"
        branch = f"{index}_member_subsystem_{kind}_subsystem_{bus}_clock"
        net = uncore
        for cell, incoming, outgoing in (
            (combiner, COMBINER_IN, f"auto_clock_group_combiner_out_{group}"),
            (
                "ClockGroupParameterModifier_1 frequencySpecifier",
                f"auto_frequency_specifier_in_{group}",
                f"auto_frequency_specifier_out_{group}",
            ),
            (
                "ClockGroupAggregator_6 aggregator",
                f"auto_in_{group}",
                f"auto_out_{branch}",
            ),
            (
                "ClockGroupParameterModifier clockNamePrefixer",
                f"auto_clock_name_prefixer_in_{branch}",
                f"auto_clock_name_prefixer_out_{index}_{sink}",
            ),
        ):
            net = forward(top, cell, incoming, outgoing, net, bus)
        if kind == "fbus":
            connected(top, "TLBuffer_2 subsystem_fbus_buffer", "clock", net, bus)
            continue
        if kind != "cbus":
            mhz = single(
                rf"Clock subsystem_{bus}: using diplomatically specified frequency of ([\d.]+)\.",
                data["chisel.log"],
                bus,
            )
            require(float(mhz) == 1000, bus)
        module, suffix, consumer = {
            "sbus": ("SystemBus", "", "TLXbar system_bus_xbar"),
            "pbus": ("PeripheryBus", "_1", "TLXbar_2 out_xbar"),
            "cbus": ("PeripheryBus_1", "_3", "TLXbar_5 out_xbar"),
            "mbus": ("MemoryBus", "_1", "ProbePicker picker"),
        }[kind]
        cell = f"{module} subsystem_{kind}"
        incoming = f"auto_subsystem_{kind}_clock_groups_in_{sink}"
        if bus == "sbus_1":
            out = "auto_subsystem_sbus_clock_groups_out_member_subsystem_l2_0_clock"
            l2 = forward(top, cell, incoming, out, net, bus)
            l2_in = "auto_subsystem_l2_clock_groups_in_member_subsystem_l2_0_clock"
            l2_cell = "CoherenceManagerWrapper subsystem_l2_wrapper"
            connected(top, l2_cell, l2_in, l2, bus)
            continue
        connected(top, cell, incoming, net, bus)
        fixed = f"FixedClockBroadcast{suffix} fixedClockNode"
        local = forward(
            module, fixed, "auto_in_clock", "auto_out_0_clock", incoming, bus
        )
        connected(module, consumer, "clock", local, bus)
        if kind == "cbus":
            continue

        # The tile and exported AXI clock use separate broadcast outputs.
        output = "auto_out_2_clock" if kind == "sbus" else "auto_out_1_clock"
        out = forward(module, fixed, "auto_in_clock", output, incoming, bus)
        index_suffix = "_1" if kind == "sbus" else ""
        require(out == f"auto_fixedClockNode_out{index_suffix}_clock", bus)
        net = pin(top, cell, out, bus)
        if kind == "sbus":
            tile = "TilePRCIDomain tile_prci_domain"
            connected(top, tile, "auto_tap_clock_in_clock", net, "tile link")
        if kind == "mbus":
            axi = "auto_subsystem_mbus_fixedClockNode_out_clock"
            require(net == axi, "AXI source")
            connected("ChipTop", system, axi, "axi4_mem_0_clock", "AXI output")
        if kind == "pbus":
            uart = "ClockSinkDomain_2 uartClockDomainWrapper"
            connected(top, uart, "auto_clock_in_clock", net, bus)

    rocket = "RocketTile tile_reset_domain_tile"
    connected("TilePRCIDomain", rocket, "clock", "auto_tap_clock_in_clock", "tile tap")
    connected("RocketTile", "Rocket core", "clock", "clock", "core")
    connected("TestHarness", chip, "axi4_mem_0_clock", AXI_CLOCK, "AXI link")
    connected("TestHarness", "SimDRAM simdram", "clock", AXI_CLOCK, "DRAM link")


def validate(data: Mapping[str, str]) -> None:
    for line in data["links"].splitlines():
        path, actual, expected = line.split()
        require(actual == expected, "gitlink " + path)
    dts = data["dts"]
    require(re.findall(r"\bcpu@(\w+)\s*\{", dts) == ["0"], "single hart")
    cpu = single(r"cpu@0\s*\{([^{}]+)", dts, "cpu@0")
    hz = single(r"\bclock-frequency = <(\d+)>;", cpu, "tile")
    require(hz == "1000000000", "tile")
    require(
        '"sifive,rocket0"' in cpu and 'riscv,isa = "rv64imafdc' in cpu,
        "RV64GC Rocket",
    )
    for cache in "id":
        for key, value in (("sets", 64), ("size", 16384), ("block-size", 64)):
            require(f"{cache}-cache-{key} = <{value}>;" in cpu, cache + key)
    tile = data["RocketTile"]
    require(
        re.findall(r"^\s*(\w+) dcache \(", tile, re.MULTILINE) == ["DCache"],
        "blocking DCache",
    )
    require("Gemmini gemmini (" in tile and "Rocket core (" in tile, "RocketTile")
    validate_l2(data["l2.json"])
    require(
        "cache-size = <524288>;" in dts and "sifive,mshr-count = <12>;" in dts,
        "inclusive L2",
    )
    params = data["params"]
    require("typedef int8_t elem_t;" in params and "#define DIM 16\n" in params, "INT8")
    for channel in "ad":
        port = rf"\[127:0\]\s+auto_spad_id_out_{channel}_bits_data\b"
        require(bool(re.search(port, data["Gemmini"])), "DMA")

    validate_clocks(data, hz)


def self_test(data: Mapping[str, str]) -> None:
    """Mutate copies of the generated evidence, never the accepted build."""
    cases = [
        (
            "tile",
            "dts",
            "clock-frequency = <1000000000>",
            "clock-frequency = <500000000>",
        ),
        ("uncore", "TestHarness", ".PERIOD(1.000000e+00)", ".PERIOD(2.000000e+00)"),
        ("DRAM clock", "TestHarness", ".CLOCK_HZ(1000000000)", ".CLOCK_HZ(500000000)"),
        ("tile link", "DigitalTop", ".auto_tap_clock_in_clock", ".missing"),
        ("gitlink", "links", data["links"].split()[1], "0" * 40),
    ]
    for bus in BUSES:
        pin = f"subsystem_{bus}_clock = auto_clock_group_combiner_in_member_allClocks_uncore_clock;"
        cases.append(
            (bus, "ClockGroupCombiner", pin, f"subsystem_{bus}_clock = clock_500MHz;")
        )
        if bus.startswith(("sbus", "mbus", "pbus")):
            prefix = (
                f"Clock subsystem_{bus}: using diplomatically specified frequency of "
            )
            cases.append((bus, "chisel.log", prefix + "1000.0", prefix + "500.0"))
    prci = f"_prci_ctrl_domain_auto_resetSynchronizer_out_{UNCORE}"
    for label, module, port, wire in (
        ("uncore link", "DigitalTop", COMBINER_IN, prci),
        ("DRAM link", "TestHarness", "clock", AXI_CLOCK),
    ):
        connection = single(rf"(\.{port}\s*\({wire}\))", data[module], label)
        cases.append((label, module, connection, f".{port}()"))
    for label, key, before, after in cases:
        clone = dict(data)
        require(before in clone[key], "missing control: " + label)
        clone[key] = clone[key].replace(before, after, 1)
        try:
            validate(clone)
        except ValueError as error:
            require(
                str(error).startswith(label), f"{label}: unexpected rejection {error}"
            )
            print("rejected", label, key)
        else:
            raise ValueError("accepted control: " + label)
    validate(data)


def main(args: list[str]) -> int:
    if len(args) not in (1, 2) or args[1:] not in ([], ["--self-test"]):
        print("usage: verify.py DEST [--self-test]", file=sys.stderr)
        return 2
    try:
        data = load(Path(args[0]).resolve())
        validate(data)
        if args[1:]:
            self_test(data)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        print("Invalid RTL:", error, file=sys.stderr)
        return 2
    print("Rocket RV64GC x1, tile/sbus/mbus/pbus/cbus/fbus/uncore/DRAM 1 GHz")
    print("Blocking D$, L1 I/D 16 KiB each, L2 512 KiB, Gemmini INT8 DMA 128 bits")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
