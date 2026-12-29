"""Build one SDK profile or generated design, using this checkout's gem5 and model sources."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from model_builder import CACHE, ROOT, compiler, gates


def binding(profile: str, hardware: dict) -> str:
    """Native hosts pass geometry, not SDK-only PE selectors. Link them into every consumer."""
    if profile != "pe-round":
        return ""
    values = {}

    def visit(data, prefix=""):
        for name, value in data.items():
            key = prefix + name
            if isinstance(value, dict):
                visit(value, key + ".")
            else:
                key = key.removeprefix("npu.").removeprefix("geometry.")
                if key == "roundBits" or key.startswith("pe."):
                    values[key] = value

    visit(hardware)
    if not values:
        return ""
    values.setdefault("roundBits", 0)
    literal = json.dumps(json.dumps(values, sort_keys=True))
    return ('#include "diollama/hw/Gemmini.h"\n'
            'namespace { const bool bound = (diollama::hw::bind_pe_parameters('
            f'diollama::hw::Hardware::parse({literal})), true); }}\n')


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generated", type=Path, help="Studio's read-only input directory")
    args = parser.parse_args()
    profile, out, generated = args.profile, args.out.resolve(), args.generated
    design = re.fullmatch(r"gemmini@[0-9a-f]{64}", profile)
    if not design and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", profile):
        parser.error("invalid profile ID")
    if design and not generated:
        parser.error("a generated design requires profile.cc")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("use an empty output directory")
    hardware = json.loads(args.hardware.read_text())
    inputs = json.loads((generated / "inputs.json").read_text()) if generated else {}
    abi = f"{compiler('-dumpmachine')} gcc-{compiler('-dumpfullversion')} c++20"
    if os.environ.get("COMPILER_ABI", abi) != abi:
        parser.error("unexpected compiler ABI")
    CACHE.mkdir(exist_ok=True)
    source = CACHE / "profile.cc"
    if design:
        shutil.copyfile(generated / "profile.cc", source)
    else:
        source.write_text(binding(profile, hardware))
    env = dict(os.environ, MODEL_VARIANT="RISCV_OPT", DIOLLAMA_PROFILE_CC=str(source),
               CCFLAGS_EXTRA="", LINKFLAGS_EXTRA="", DIOLLAMA_DESCRIBE="1")
    subprocess.run([ROOT / "tools/build-model.sh"], env=env, check=True)
    graph = out / "architecture.json"
    with graph.open("w") as target:
        subprocess.run([CACHE / "ff/dio-describe", "--profile", "gemmini" if design else profile,
                        "--hardware", args.hardware], stdout=target, check=True)
    description = json.loads(graph.read_text())
    if design:
        # A generated profile extends the native base, not the SDK registry.
        description.update(baseProfile="gemmini", profile=profile, designDigest=profile.split("@")[1])
        graph.write_text(json.dumps(description, indent=2) + "\n")
    with (out / "replay.log").open("wb") as log:
        checked = gates(profile, log)
    for path in (ROOT / "gem5/build/RISCV_OPT/gem5.fast", CACHE / "ff/libffgemmini.so",
                 CACHE / "ff/npu_trace_replay"):
        shutil.copy2(path, out / path.name)
    for directory in ("configs/soc", "workloads/llama", "profiler"):
        for path in (ROOT / directory).glob("*.py"):
            dest = out / directory / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    if generated:
        for path in generated.glob("*.h"):
            shutil.copyfile(path, out / path.name)
    if profile == "shift-command":
        shutil.copyfile(ROOT / "simulator/npu/examples/hw/dio_shift.h", out / "dio_shift.h")
    artifacts = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
                 if p.is_file() and p != out / "replay.log"}
    manifest = {
        "schemaVersion": 2, "inputs": inputs, "profile": profile, "compilerAbi": abi,
        "builderImageId": os.environ.get("BUILDER_IMAGE_ID"), "variant": env["MODEL_VARIANT"],
        "sdkVersion": description["sdkVersion"], "hardwareDigest": description["hardwareDigest"],
        "profileDigest": sha(source) if design else hashlib.sha256(profile.encode()).hexdigest(),
        "artifacts": artifacts, "gates": checked, "exitCode": 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
