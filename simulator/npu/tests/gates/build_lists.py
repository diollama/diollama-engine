# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
# How to run: python3 simulator/npu/tests/gates/build_lists.py
"""Check the three NPU source lists and print the engine inputs for a host link."""

from __future__ import annotations

import re
from pathlib import Path


def section(path: Path, start: str, end: str) -> str:
    """Fail closed if a build changes how it declares its sources."""
    text = re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8"))
    _, found, rest = text.partition(start)
    body, closed, _ = rest.partition(end)
    if not found or not closed:
        raise SystemExit(f"{path}: cannot locate {start} ... {end}")
    return body


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    npu = root / "simulator/npu"
    cmake = section(npu / "CMakeLists.txt", "add_library(diollama_npu STATIC", ")")
    scons = section(npu / "SConscript", "for src in [", "]")
    engine = section(root / "docker/engine.Dockerfile", "&& g++ ", " -o ")

    # Only standalone builds use StandaloneHost; both simulator builds
    # include the trace writers that the fast-forward library omits.
    traces = {"ChromeTrace.cc", "TogsimTrace.cc"}
    model = set(re.findall(r"\bsrc/([\w./-]+\.cc)\b", cmake)) - traces - {"StandaloneHost.cc"}
    gem5 = set(re.findall(r"""['"]([\w./-]+\.cc)['"]""", scons)) - traces
    inputs = re.findall(r"[\w./-]+\.cc\b", engine)
    fast = {p.removeprefix("simulator/npu/src/") for p in inputs if p.startswith("simulator/npu/src/")}
    if not model or model != gem5 or model != fast:
        raise SystemExit(
            f"NPU sources differ from CMake: SConscript {sorted(model ^ gem5)}, "
            f"engine.Dockerfile {sorted(model ^ fast)}"
        )
    if "workloads/llama/ffgemmini.cc" not in inputs:
        raise SystemExit("engine.Dockerfile: missing ffgemmini.cc")
    print(*inputs)


if __name__ == "__main__":
    main()
