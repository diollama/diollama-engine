"""Shared Gemmini hardware arguments for the SE and FS runners."""

from argparse import ArgumentParser, Namespace


_FIELDS = (
    "dim", "input_bits", "array_output_bits", "accumulator_bits",
    "spad_banks", "spad_bank_rows", "acc_banks", "acc_rows",
    "dma_max_bytes", "dma_bus_bits",
)


def add_gemmini_options(parser: ArgumentParser) -> None:
    """Register geometry overrides without duplicating SimObject defaults."""
    geometry = parser.add_argument_group("Gemmini geometry")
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
    """Pass only explicitly selected hardware options to the SimObject."""
    return {
        field: value for field in (*_FIELDS, "dataflow")
        if (value := getattr(args, field)) is not None
    }
