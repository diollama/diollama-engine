"""Shared Gemmini hardware arguments for the SE and FS runners."""

from argparse import ArgumentParser, Namespace


_FIELDS = (
    "dim", "input_bits", "array_output_bits", "accumulator_bits",
    "spad_banks", "spad_bank_rows", "acc_banks", "acc_rows",
    "dma_max_bytes", "dma_bus_bits",
    # GemminiArrayConfig's queues and pipelines.
    "rs_entries_load", "rs_entries_execute", "rs_entries_store",
    "sp_read_delay", "acc_scale_latency", "xacts_per_stream",
)


def add_npu_profile(parser: ArgumentParser) -> None:
    """Keep profile selection separate from the geometry Studio discovers."""
    parser.add_argument("--npu-profile", help="Registered NPU device profile")


def add_gemmini_options(parser: ArgumentParser) -> None:
    """Register geometry overrides without duplicating SimObject defaults."""
    geometry = parser.add_argument_group("Gemmini geometry")
    geometry.add_argument(
        "--gemmini-precision", dest="precision",
        choices=["int8", "fp32", "fp16", "bf16"], default=None,
        help="Input/array output/accumulator bits: fp32 fixes 32/32/32; "
             "fp16 and bf16 fix 16/16/32 and require --gemmini-dataflow ws",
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
    if args.precision in ("fp16", "bf16") and args.dataflow != "ws":
        raise SystemExit("FP16 and BF16 need the WS dataflow (--gemmini-dataflow ws)")
    bits = 32 if args.precision == "fp32" else 16
    for field, width in (("input_bits", bits), ("array_output_bits", bits),
                         ("accumulator_bits", 32)):
        if overrides.setdefault(field, width) != width:
            flag = "--gemmini-" + field.replace("_", "-")
            raise SystemExit(f"{flag} {overrides[field]} conflicts with "
                             f"{args.precision}: expected {width}")
    return overrides
