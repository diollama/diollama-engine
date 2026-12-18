"""Ordered NPU channels. Only one transformed row per window is live during a merge."""

import json
from array import array
from heapq import merge
from itertools import islice


def union_sorted(rows):
    pending = None
    for start, end in rows:
        if pending and start <= pending[1]:
            pending[1] = max(pending[1], end)
        else:
            if pending:
                yield pending
            pending = [start, end]
    if pending:
        yield pending


def write_array(stream, rows):
    """Use the same compact JSON encoder as the single-shot writer, in bounded batches."""
    stream.write("[")
    it = iter(rows)
    sep = ""
    while batch := list(islice(it, 8192)):
        stream.write(sep)
        stream.write(json.dumps(batch, separators=(",", ":"))[1:-1])
        sep = ","
    stream.write("]")


class Columns:
    """Dense numeric channels, indexed by row without retaining decoded Python rows."""

    def __init__(self, types, rows):
        self.columns = [array(t) for t in types]
        for row in rows:
            for col, value in zip(self.columns, row, strict=True):
                col.append(value)

    def __len__(self):
        return len(self.columns[0])

    def __iter__(self):
        return zip(*self.columns)

    def __getitem__(self, index):
        return tuple(col[index] for col in self.columns)


def donor(path):
    with path.open() as src:
        data = json.load(src)
    for key, types in (("busy", "ddd"), ("waits", "ddd"), ("waits_by_hart", "ddd"), ("dma", "ddQQ")):
        for name, rows in data.get(key, {}).items():
            data[key][name] = Columns(types, rows)
    for name, times in data["starts"].items():
        data["starts"][name] = array("d", times)
    return data


class Window:
    def __init__(self, shift_ticks, model):
        self.shift = shift_ticks / 1e6
        self.origin, self.scale = (model[0] / 1e6, model[1]) if model else (0.0, 1)

    def at(self, t):
        return self.origin + (t - self.origin) * self.scale + self.shift

    def channel(self, key, rows):
        # Unit-scale channels never round-trip through the origin. Records always do.
        shift = self.shift
        if key == "starts":
            return (s + shift for s in rows) if self.scale == 1 else map(self.at, rows)
        if key == "dma":
            if self.scale == 1:
                return ((a + shift, b + shift, size, n) for a, b, size, n in rows)
            return ((self.at(a), self.at(b), size, n) for a, b, size, n in rows)
        if self.scale == 1:
            return ((a + shift, (ts + shift) + d) for a, ts, d in rows)
        return ((self.at(a), self.at(ts) + d * self.scale) for a, ts, d in rows)

    def records(self, key, rows):
        at = self.at
        for original in rows:
            row = original.copy()
            if key == "placeholders":
                row["ts"] = at(row["ts"])
                if row["posted"] is not None:
                    row["posted"] = at(row["posted"])
            else:
                row[0] = at(row[0])
                if key != "posts":
                    row[1] = at(row[1])
                    if row[3] is not None:
                        row[3] = at(row[3])
                if key == "kernels":
                    row[8] = [[at(a), at(b)] for a, b in row[8]]
            yield row


def write_channels(stream, channels):
    for key, lanes in channels.items():
        stream.write(json.dumps(key) + ":{")
        for i, (name, sources) in enumerate(lanes.items()):
            stream.write(("," if i else "") + json.dumps(name) + ":")
            ordered = merge(*sources)
            write_array(stream, ordered if key in ("starts", "dma") else union_sorted(ordered))
        stream.write("},")
