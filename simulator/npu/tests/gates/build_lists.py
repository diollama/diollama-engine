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
    engine = section(root / "tools/build-model.sh", "fast_sources=(", ")")

    # Standalone engine checkouts have no Studio runtime. In the superproject,
    # require the shared recipe and reject any second, inline source list.
    dockerfile = root.parent / "docker/engine.Dockerfile"
    if dockerfile.is_file():
        recipe = re.sub(r"#[^\n]*", "", dockerfile.read_text(encoding="utf-8"))
        if "bash tools/build-model.sh --ff-only" not in recipe or re.search(r"\bsimulator/npu/src/|\b\w+\.c\b", recipe):
            raise SystemExit(f"{dockerfile}: use build-model.sh --ff-only, not a separate source list")

    # gem5 links its own SoftFloat library; compare only the NPU subset.
    required = set(section(npu / "CMakeLists.txt", "set(softfloat_sources", ")").split())
    simulator = set(section(npu / "SConscript", 'softfloat_sources = """', '"""').split())
    forward = set(section(root / "tools/build-model.sh", "softfloat=(", ")").split())
    if not required or required != simulator or required != forward:
        raise SystemExit(
            f"SoftFloat sources differ from CMake: SConscript {sorted(required ^ simulator)}, "
            + f"build-model.sh {sorted(required ^ forward)}"
        )

    # Only standalone builds use StandaloneHost; both simulator builds
    # include the trace writers that the fast-forward library omits.
    traces = {"ChromeTrace.cc", "TogsimTrace.cc"}
    model = set(re.findall(r"\bsrc/([\w./-]+\.cc)\b", cmake)) - traces - {"StandaloneHost.cc"}
    gem5 = set(re.findall(r"""['"]([\w./-]+\.cc)['"]""", scons)) - traces
    inputs: list[str] = re.findall(r"[\w./-]+\.cc\b", engine)
    fast = {p.removeprefix("simulator/npu/src/") for p in inputs if p.startswith("simulator/npu/src/")}
    if not model or model != gem5 or model != fast:
        raise SystemExit(
            f"NPU sources differ from CMake: SConscript {sorted(model ^ gem5)}, "
            + f"build-model.sh {sorted(model ^ fast)}"
        )
    if "workloads/llama/ffgemmini.cc" not in inputs:
        raise SystemExit("build-model.sh: missing ffgemmini.cc")
    # A design's generated profile is the same one extra translation unit in every build.
    for path in (npu / "CMakeLists.txt", root / "simulator/bridge/gem5/SConscript", root / "tools/build-model.sh"):
        if "DIOLLAMA_PROFILE_CC" not in path.read_text(encoding="utf-8"):
            raise SystemExit(f"{path}: no DIOLLAMA_PROFILE_CC hook for a generated profile")
    print(*inputs)


if __name__ == "__main__":
    main()
