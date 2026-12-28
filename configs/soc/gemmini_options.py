"""Shared Gemmini hardware arguments for the SE and FS runners."""

import re
from argparse import ArgumentParser, ArgumentTypeError, Namespace


_FIELDS = (
    "dim", "input_bits", "array_output_bits", "accumulator_bits",
    "spad_banks", "spad_bank_rows", "acc_banks", "acc_rows",
    "dma_max_bytes", "dma_bus_bits",
    # GemminiArrayConfig's queues and pipelines.
    "rs_entries_load", "rs_entries_execute", "rs_entries_store",
    "sp_read_delay", "acc_scale_latency", "xacts_per_stream",
)


_USUAL = {"fp32": (8, 24), "fp16": (5, 11), "bf16": (8, 8)}


def _types(name: str) -> tuple[tuple[int, int], ...]:
    """Exponent and significand bits, as Chisel's Float has them, of the inputs, the results and the accumulator."""
    found = []
    for part in name.split(":"):
        match = re.fullmatch(r"fp([2-8])\.([1-9][0-9]?)", part)
        kind = _USUAL.get(part) or (match and (int(match[1]), int(match[2])))
        if not kind or not 2 <= kind[1] <= 24:
            raise ArgumentTypeError(f"{part!r} is not fp32, fp16, bf16 or fp<2 to 8>.<2 to 24>")
        found.append(kind)
    if len(found) > 3:
        raise ArgumentTypeError("there are three types: inputs, results, accumulator")
    return (*found, *(found[0], _USUAL["fp32"])[len(found) - 1:])


def element_types(name: str) -> str:
    if name != "int8":
        _types(name)
    return name


def float_widths(name: str) -> tuple[int, ...]:
    return tuple(exponent + significand for exponent, significand in _types(name))


def add_npu_profile(parser: ArgumentParser) -> None:
    """Keep profile selection separate from the geometry Studio discovers."""
    parser.add_argument("--npu-profile", help="Registered NPU device profile")


def add_gemmini_options(parser: ArgumentParser) -> None:
    """Register geometry overrides without duplicating SimObject defaults."""
    geometry = parser.add_argument_group("Gemmini geometry")
    geometry.add_argument(
        "--gemmini-precision", dest="precision",
        type=element_types, default=None, metavar="TYPES",
        help="int8 for integers of any width, or the types of the inputs, the array's results and the "
             "accumulator, a colon between them: fp32, fp16, bf16 or fp<exponent>.<significand bits>. "
             "Left out, the results are as the inputs and the accumulator is fp32",
    )
    for field in _FIELDS:
        geometry.add_argument(
            "--gemmini-" + field.replace("_", "-"),
            dest=field, type=int, default=None,
        )
    geometry.add_argument(
        "--gemmini-dataflow", dest="dataflow", choices=["both", "ws", "os"],
        default=None,
        help="both: CONFIG_EX selects WS or OS; ws/os: fixed array dataflow",
    )


def gemmini_overrides(args: Namespace) -> dict[str, int | str]:
    """Pass explicit options and any widths fixed by floating-point precision."""
    overrides = {
        field: value for field in (*_FIELDS, "dataflow", "precision")
        if (value := getattr(args, field)) is not None
    }
    if (profile := getattr(args, "npu_profile", None)) is not None:
        overrides["npu_profile"] = profile
    if args.precision in (None, "int8"):
        return overrides
    widths = float_widths(args.precision)
    if args.dataflow != "ws" and len(set(_types(args.precision))) > 1:
        raise SystemExit("FP16 and BF16 need the WS dataflow (--gemmini-dataflow ws)")
    for field, width in zip(("input_bits", "array_output_bits", "accumulator_bits"), widths):
        if overrides.setdefault(field, width) != width:
            flag = "--gemmini-" + field.replace("_", "-")
            raise SystemExit(f"{flag} {overrides[field]} conflicts with "
                             f"{args.precision}: expected {width}")
    return overrides
