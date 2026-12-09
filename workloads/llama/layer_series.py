"""Interpolate only between measured anchors of a monotone series; never extrapolate."""

from collections import defaultdict
from itertools import pairwise


def candidates(rows):
    by_layer = defaultdict(list)
    for r in rows:
        if r["step"] != rows[0]["step"] and r["end"] is not None:
            by_layer[r["layer"]].append(r)
    for series in by_layer.values():
        if len(series) < 4 or any(w["source"] != w["key"] for w in series):
            continue
        if any(b["step"] != a["step"] + 1 for a, b in pairwise(series)):
            continue
        work = [sum(w["instructions"]) for w in series]
        if len({w["rocc"] for w in series}) == 1 and (
            work == sorted(work) or work == sorted(work, reverse=True)
        ):
            yield series


def refine(series, lo, hi, ticks, request):
    """Request missing anchors. Once measured, either fill interiors or test both halves."""
    if hi - lo < 2:
        return
    mid = (lo + hi) // 2
    keys = [series[i]["key"] for i in (lo, mid, hi)]
    request.update(k for k in keys if k not in ticks)
    if not all(k in ticks for k in keys):
        return
    a, m, b = (ticks[k] for k in keys)
    if abs(a + (b - a) * (mid - lo) / (hi - lo) - m) > 0.01 * m:
        refine(series, lo, mid, ticks, request)
        refine(series, mid, hi, ticks, request)
        return
    for left, right in ((lo, mid), (mid, hi)):
        start, end = series[left]["key"], series[right]["key"]
        for i in range(left + 1, right):
            series[i]["anchors"] = [start, end]
            series[i]["duration"] = round(ticks[start] + (ticks[end] - ticks[start]) * (i - left) / (right - left))
