"""Reader, checks, intervals and shard merge of the simulator event file (docs/diollama-sdk.md section 5).

    dio_events.py FILE      parse and validate FILE, print its diagnostics

`diollama-events.tsv` has the header `tick hart kind name value` (tab separated) and one row per event.
parse() rejects what the format forbids; validate() reports what a well-formed file may still get wrong
(span nesting, step/layer order, events outside the ROI); intervals() pairs spans per hart; merge() joins
the shards of a segmented run, each moved to follow the previous one's end.
"""

import re
import sys
from collections import namedtuple
from pathlib import Path

HEADER = "tick\thart\tkind\tname\tvalue"
KINDS = {"version", "roi_begin", "roi_end", "span_begin", "span_end", "step", "layer", "metric", "mark", "counter"}
NAME = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*")
UNSIGNED = re.compile(r"[0-9]+")
SIGNED = re.compile(r"-?[0-9]+")

Row = namedtuple("Row", "tick hart kind name value line")
Span = namedtuple("Span", "name hart begin end step layer")
Window = namedtuple("Window", "step layer begin end")


class FormatError(ValueError):
    pass


def parse(path):
    """The rows of an event file; FormatError (with the line number) for anything the format forbids."""
    lines = Path(path).read_bytes().decode("utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()
    if not lines or lines[0] != HEADER:
        raise FormatError(f"{path}: line 1 is not the header {HEADER!r}")
    rows, last = [], 0
    for n, text in enumerate(lines[1:], 2):
        def bad(why, n=n):
            return FormatError(f"{path}:{n}: {why}")

        fields = text.split("\t")
        if len(fields) != 5:
            raise bad(f"{len(fields)} fields, not 5")
        tick, hart, kind, name, value = fields
        if not UNSIGNED.fullmatch(tick) or int(tick) >= 1 << 64:
            raise bad(f"tick {tick!r} is not an unsigned 64-bit decimal")
        if not UNSIGNED.fullmatch(hart) or int(hart) >= 1 << 32:
            raise bad(f"hart {hart!r} is not an unsigned 32-bit decimal")
        if kind not in KINDS:
            raise bad(f"unknown kind {kind!r}")
        if not NAME.fullmatch(name) or not 1 <= len(name.encode()) <= 63:
            raise bad(f"bad name {name!r}")
        if not (SIGNED if kind == "metric" else UNSIGNED).fullmatch(value):
            raise bad(f"value {value!r} is not a decimal integer")
        if int(tick) < last:
            raise bad(f"tick {tick} goes back from {last}")
        last = int(tick)
        rows.append(Row(last, int(hart), kind, name, int(value), n))
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write(HEADER + "\n")
        out.writelines(f"{r.tick}\t{r.hart}\t{r.kind}\t{r.name}\t{r.value}\n" for r in rows)


def validate(rows):
    """Diagnostics (strings, each with its line) of a parsed file; an empty list means it is consistent."""
    found, stacks, in_roi = [], {}, False
    step = layer = None
    for r in rows:
        def say(why, r=r):
            found.append(f"line {r.line}: {why}")

        if r.kind == "roi_begin":
            in_roi = True
        elif r.kind != "version" and not in_roi:
            say(f"{r.kind} {r.name} outside the ROI")
        if r.kind == "span_begin":
            stacks.setdefault(r.hart, []).append(r)
        elif r.kind == "span_end":
            stack = stacks.get(r.hart)
            if not stack:
                say(f"span_end {r.name} on hart {r.hart} with no open span")
            elif stack[-1].name != r.name:
                say(f"span_end {r.name} on hart {r.hart} does not match open {stack[-1].name} (line {stack[-1].line})")
            else:
                stack.pop()
        elif r.kind == "step":
            if step is not None and r.value <= step:
                say(f"step {r.value} does not exceed {step}")
            step, layer = r.value, None
        elif r.kind == "layer":
            if step is None:
                say(f"layer {r.value} before any step")
            if layer is not None and r.value <= layer:
                say(f"layer {r.value} does not exceed {layer}")
            layer = r.value
        elif r.kind == "roi_end":
            for hart, stack in sorted(stacks.items()):
                found.extend(f"line {s.line}: span {s.name} on hart {hart} unclosed at roi_end" for s in stack)
            stacks = {}
            in_roi = False
    return found


def intervals(rows):
    """(spans, steps, layers): the closed spans (end order) with the step and layer current at their begin,
    and the windows of each step and layer (to the next step or layer, else the ROI end or the last row).
    A span_end that matches nothing and a span never closed give no span (validate() names them)."""
    spans, stacks = [], {}
    steps, layers = [], []
    step = layer = None
    step_at = layer_at = None
    end = rows[-1].tick if rows else 0

    def close_layer(tick):
        if layer is not None:
            layers.append(Window(step, layer, layer_at, tick))

    def close_step(tick):
        if step is not None:
            steps.append(Window(step, None, step_at, tick))

    for r in rows:
        if r.kind == "span_begin":
            stacks.setdefault(r.hart, []).append((r, step, layer))
        elif r.kind == "span_end":
            stack = stacks.get(r.hart)
            if stack and stack[-1][0].name == r.name:
                b, s, l = stack.pop()
                spans.append(Span(r.name, r.hart, b.tick, r.tick, s, l))
        elif r.kind == "step":
            close_layer(r.tick)
            close_step(r.tick)
            step, step_at, layer = r.value, r.tick, None
        elif r.kind == "layer":
            close_layer(r.tick)
            layer, layer_at = r.value, r.tick
        elif r.kind == "roi_end":
            close_layer(r.tick)
            close_step(r.tick)
            step = layer = None
    close_layer(end)
    close_step(end)
    return spans, steps, layers


def merge(shards):
    """Rows of one run from shards [(path, a, b)] in logical order: each shard's rows with a <= tick <= b,
    ticks moved by t -> base + (t - a), the first base being a and each next base advancing by b - a.
    The boundary marker belongs to the right shard: the left shard's last row at tick b is dropped when it
    is the same marker as the right shard's first row."""
    rows, base, left = [], None, 0
    for path, a, b in shards:
        if b < a:
            raise FormatError(f"{path}: exit tick {b} is before entry tick {a}")
        if base is None:
            base = a
        kept = []
        for r in parse(path):
            if a <= r.tick <= b:
                if base + r.tick - a >= 1 << 64:
                    raise FormatError(f"{path}:{r.line}: shifted tick overflows 64 bits")
                kept.append(r._replace(tick=base + r.tick - a))
        if kept and kept[0].tick == base:
            same = kept[0][1:5]
            for i in range(len(rows) - 1, left - 1, -1):
                if rows[i].tick != base:
                    break
                if rows[i][1:5] == same:
                    del rows[i]
                    break
        left = len(rows)
        rows.extend(kept)
        base += b - a
    return rows


def main(argv):
    if len(argv) != 1:
        raise SystemExit(__doc__)
    problems = validate(parse(argv[0]))
    print("\n".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
