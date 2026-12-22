"""One offline builder invocation. Only the compiler's generated profile.cc crosses this boundary."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".model"


def compiler(*options: str) -> str:
    return subprocess.check_output(["g++", *options], text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    profile: Path = args.profile_dir
    out: Path = args.out
    source = profile / "profile.cc"
    if not profile.is_dir() or any(p != source or p.is_symlink() or not p.is_file() for p in profile.iterdir()):
        parser.error("expected a generated profile.cc or an empty directory")
    if out.exists() and any(out.iterdir()):
        parser.error("use a fresh output directory")
    variant = os.environ["MODEL_VARIANT"]
    if variant not in ("RISCV_LTO", "RISCV_OPT"):
        parser.error("unknown builder variant")
    payload = source.read_bytes() if source.exists() else b""
    manifest = {
        "engineCommit": os.environ["ENGINE_COMMIT"],
        "gem5Commit": os.environ["GEM5_COMMIT"],
        "builderImageId": os.environ["BUILDER_IMAGE_ID"],
        "profileDigest": hashlib.sha256(payload).hexdigest(),
        "compilerAbi": f"{compiler('-dumpmachine')} gcc-{compiler('-dumpfullversion')} c++20",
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
    with (out / "build.log").open("wb") as log:
        result = subprocess.run(
            [ROOT / "tools/build-model.sh"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    if result.returncode:
        print((out / "build.log").read_text(errors="replace")[-4096:], file=sys.stderr)
    else:
        # The caller publishes only a complete staging directory with a successful manifest.
        with TemporaryDirectory(dir=out) as tmp:
            for artifact in (ROOT / "gem5/build" / variant / "gem5.fast", CACHE / "ff/libffgemmini.so"):
                _ = shutil.copy2(artifact, tmp)
            for item in Path(tmp).iterdir():
                _ = item.rename(out / item.name)
    _ = (out / "manifest.json").write_text(json.dumps({**manifest, "exitCode": result.returncode}, indent=2))
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
