"""Byte framing for the pinned Chipyard/Verilator console, not a line filter."""

import re

UART = b"[UART] UART0 is here (stdin/stdout).\n"
REPORT = re.compile(
    rb"- /[^\r\n]*/TestDriver\.v:\d+: Verilog \$finish\n"
    + rb"- S i m u l a t i o n   R e p o r t: Verilator 5\.046 [0-9-]+\n"
    + rb"- Verilator: \$finish at [^\r\n;]+; walltime [0-9.]+ s; speed [^\r\n]+\n"
    + rb"- Verilator: cpu [0-9.]+ s on 1 threads; allocated [0-9.]+ MB\n"
)


class ConsoleError(ValueError):
    """Raw output does not have the locked simulator's success framing."""


def split_console(raw: bytes) -> tuple[bytes, bytes]:
    """Keep every byte between startup and the final report, even without LF."""
    body, marker, report = raw.rpartition(b"- /")
    if not body.startswith(UART) or not REPORT.fullmatch(marker + report):
        raise ConsoleError("invalid RTL console framing")
    return body[len(UART):], UART + marker + report
