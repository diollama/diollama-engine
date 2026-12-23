"""One offline builder invocation. Only the compiler's generated profile.cc crosses this boundary.

A profile.cc names the gemmini@<digest> it registers (--profile-name). Its base regression
gate replays the vendored command streams on that profile against the unchanged baselines;
the manifest records the result, which does not decide the build: a unit on the datapath
changes them on purpose. npu_trace_replay, linked from the library's objects, also runs the
design's StandaloneHost quick checks.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".model"
PROFILE = re.compile(r"gemmini@[0-9a-f]{64}")
TESTS = ROOT / "simulator/npu/tests"


def compiler(*options: str) -> str:
    return subprocess.check_output(["g++", *options], text=True).strip()


def gates(profile: str, log: BinaryIO) -> list[dict[str, object]]:
    """Both replay baselines, all streams required (as ctest's SKIPPED rule)."""
    streams = sorted(str(path) for path in (TESTS / "golden").glob("*.golden"))
    results: list[dict[str, object]] = []
    for name, order in (("replay", ()), ("replay-order", ("--order",))):
        baseline = TESTS / "replay" / f"baseline{'-order' if order else ''}.sha256"
        argv = [str(CACHE / "ff/npu_trace_replay"), "--profile", profile, *order, "--check-base", str(baseline),
                *streams]
        done = subprocess.run(argv, capture_output=True, text=True)
        said = (done.stdout + done.stderr).strip()
        _ = log.write(f"$ {' '.join(argv)}\n{said}\nexit={done.returncode}\n".encode())
        last = said.splitlines()[-1] if said else ""
        results.append({"name": name, "passed": done.returncode == 0 and last.endswith(" SKIPPED 0"),
                        "result": last})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile-name", default="", help="the gemmini@<digest> that profile.cc registers")
    args = parser.parse_args()
    profile: Path = args.profile_dir
    out: Path = args.out
    name: str = args.profile_name
    source = profile / "profile.cc"
    if not profile.is_dir() or any(p != source or p.is_symlink() or not p.is_file() for p in profile.iterdir()):
        parser.error("expected a generated profile.cc or an empty directory")
    if source.exists() != bool(name) or (name and not PROFILE.fullmatch(name)):
        parser.error("name the gemmini@<digest> that profile.cc registers, and only for a profile.cc")
    if out.exists() and any(out.iterdir()):
        parser.error("use a fresh output directory")
    variant = os.environ["MODEL_VARIANT"]
    if variant not in ("RISCV_LTO", "RISCV_OPT"):
        parser.error("unknown builder variant")
    abi = f"{compiler('-dumpmachine')} gcc-{compiler('-dumpfullversion')} c++20"
    # The image label is what build keys name before any build; it must be this compiler.
    if os.environ.get("COMPILER_ABI", abi) != abi:
        parser.error(f"the image declares compiler {os.environ['COMPILER_ABI']!r}, not {abi!r}")
    payload = source.read_bytes() if source.exists() else b""
    manifest = {
        "engineCommit": os.environ["ENGINE_COMMIT"],
        "gem5Commit": os.environ["GEM5_COMMIT"],
        "builderImageId": os.environ["BUILDER_IMAGE_ID"],
        "profile": name or None,
        "profileDigest": hashlib.sha256(payload).hexdigest(),
        "compilerAbi": abi,
        "variant": variant,
        "comparisonBase": "empty profile from the same builder image and variant",
        "log": "build.log",
    }
    CACHE.mkdir(exist_ok=True)
    generated = CACHE / "profile.cc"
    if not generated.exists() or generated.read_bytes() != payload:
        _ = generated.write_bytes(payload)
    env = dict(os.environ, DIOLLAMA_PROFILE_CC=str(generated), CCFLAGS_EXTRA="", LINKFLAGS_EXTRA="")
    out.mkdir(parents=True, exist_ok=True)
    checked: list[dict[str, object]] = []
    with (out / "build.log").open("wb") as log:
        result = subprocess.run(
            [ROOT / "tools/build-model.sh"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        if name and not result.returncode:
            checked = gates(name, log)
    if result.returncode:
        print((out / "build.log").read_text(errors="replace")[-4096:], file=sys.stderr)
    else:
        # The caller publishes only a complete staging directory with a successful manifest.
        with TemporaryDirectory(dir=out) as tmp:
            for artifact in (ROOT / "gem5/build" / variant / "gem5.fast", CACHE / "ff/libffgemmini.so",
                             CACHE / "ff/npu_trace_replay"):
                _ = shutil.copy2(artifact, tmp)
            for item in Path(tmp).iterdir():
                _ = item.rename(out / item.name)
    record = {**manifest, "gates": checked, "exitCode": result.returncode}
    _ = (out / "manifest.json").write_text(json.dumps(record, indent=2))
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
