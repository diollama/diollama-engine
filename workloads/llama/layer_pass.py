"""Single libriscv pass. Keep the preceding layer's COW snapshot until its window closes."""

import json
import os
import sys
import traceback
from pathlib import Path

from fastforward import EVENT_KINDS, Machine


class Unsupported(RuntimeError):
    """This ROI cannot be cut by the gem5 layer recorder."""


class Observer(Machine):
    count_retired = True
    payload: list[tuple[int, str, str, int]]
    coordinator = None

    def event(self, word, rs2):
        super().event(word, rs2)
        if rs2 >> 60 >= len(EVENT_KINDS):
            raise Unsupported("reserved SDK event")
        kind = EVENT_KINDS[rs2 >> 60]
        if kind == "roi_begin":
            if self.coordinator is not None or self.cur != 0:
                raise Unsupported("the layer recorder requires one ROI coordinated by hart 0")
            self.coordinator = self.cur
        if self.coordinator is None:
            return False
        value = rs2 & ((1 << 60) - 1)
        if kind == "metric" and value >= 1 << 59:
            value -= 1 << 60
        name = self.cstr(self.engine.x((word >> 15) & 31))
        self.payload.append((self.cur, kind, name, value))
        return self.cur == self.coordinator and kind in ("roi_begin", "roi_end", "step", "layer")


def snapshot(machine, home, directory, ordinal):
    reader, writer = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(writer)
            if os.read(reader, 1) == b"+":
                machine.export(str(home), str(directory), tick_advance=10**12 * (ordinal + 1), raw=True)
            os._exit(0)
        except BaseException:  # child must never unwind into the parent's run loop
            traceback.print_exc()
            os._exit(1)
    os.close(reader)
    return pid, writer


def release(child, export):
    pid, writer = child
    try:
        os.write(writer, b"+" if export else b"-")
    finally:
        os.close(writer)
        if os.waitpid(pid, 0)[1]:
            raise RuntimeError("checkpoint export failed")


def equivalent(a, b):
    return a["rocc"] == b["rocc"] and all(200 * abs(x - y) <= y for x, y in
                                          zip(a["instructions"], b["instructions"], strict=True))


def produce(home, bench, config, directory, layout_only=False):
    m = Observer(home, {}, 0, bench, config)
    m.payload = []
    step = layer = warm = last_layer = start = baseline = None
    before, commands = [], 0
    forks, reps = {}, []
    ordinal = 0
    layer_pass = 0
    try:
        while True:
            stop = m.run()
            if stop["why"] != "checkpoint":
                raise Unsupported(f"functional pass stopped before ROI end: {stop['why']}")
            if not m.payload:
                raise Unsupported("unexpected checkpoint in the measured run")
            boundary = m.payload[-1]
            _, kind, _, value = boundary
            first = kind == "roi_begin"
            final = kind == "roi_end"
            new_step = kind == "step" and step is not None
            new_layer = kind == "layer" and layer is not None
            if kind == "step" and step is not None and value <= step:
                raise Unsupported("non-increasing coordinator markers")
            if first or new_step or new_layer or final:
                if not first:
                    if step is None or layer is None:
                        raise Unsupported("no coordinator step/layer markers")
                    key = last_layer
                    end = None if final else str(value) if new_step else f"{step}.{value}"
                    row: dict[str, object] = dict(
                        key=key, step=step, layer=layer, cut=start, end=end, warm=warm,
                        instructions=[v - u for u, v in zip(before, m.retired, strict=True)], rocc=m.rocc - commands)
                    # From the preceding warm layer both occurrences are still ahead.
                    if new_layer and value == layer:
                        row["end"] = f"{end}@2"
                    if start is None:
                        # The first window counts from roi_begin; the report takes the part before step 0 out.
                        row["step0_baseline"] = baseline
                    # A step boundary includes work before its first layer, and the last
                    # layer includes the step's tail. Do not borrow an interior window for it.
                    shape = (start is None, start is not None and "." not in start, new_step, final)
                    if not layout_only:
                        donor = next((r for s, r in reps if s == shape and equivalent(row, r)), None)
                        row["source"] = donor["key"] if donor else key
                        if not donor:
                            reps.append((shape, row))
                        if warm is not None:
                            release(forks.pop(warm), donor is None)
                        payload = m.payload if final else m.payload[:-1]
                        (directory / f"{key}.events").write_text(json.dumps(payload, separators=(",", ":")))
                    # Publish only after both checkpoint and target payload are complete.
                    with (directory / "windows.jsonl").open("a") as stream:
                        print(json.dumps(row), file=stream)
                    start = end
                before, commands, warm = m.retired.copy(), m.rocc, last_layer
                m.payload = [boundary]
            if kind == "step":
                if step is None:
                    baseline = dict(instructions=[v - u for u, v in zip(before, m.retired, strict=True)],
                                    rocc=m.rocc - commands)
                step, layer, layer_pass = value, None, 0
            if kind == "layer":
                if step is None:
                    raise Unsupported("layer outside a step")
                if layer is not None and value <= layer:
                    layer_pass += 1
                layer = value
                last_layer = f"{step}.{layer}" + (f"~{layer_pass}" if layer_pass else "")
                if not layout_only:
                    forks[last_layer] = snapshot(m, home, directory / last_layer, ordinal)
                ordinal += 1
            if final:
                # The final detailed shard runs through process exit. Let it alone
                # perform post-ROI effects (e.g. writing the guest's report).
                if m.lib.ffg_faults(m.gemmini):
                    reason = m.lib.ffg_last_fault(m.gemmini).decode()
                    raise Unsupported(f"functional device fault: {reason}")
                break
    finally:
        for child in forks.values():
            release(child, False)


if __name__ == "__main__":
    try:
        produce(sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), "--layout-only" in sys.argv[5:])
    except Unsupported as exc:
        print(f"Cannot sample this run: {exc}", file=sys.stderr)
        sys.exit(4)
