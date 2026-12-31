"""Reconstruct the calibration boundary from Git, not the submitted model."""

import hashlib
import json
import re
import subprocess
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = "7fecc4ea53f2629a5df31449352a51ee70bfdd61"  # e3d88b8f of SoCmulator, before the calibration
IMAGE = "sha256:434ea50d3f462fe44c851e19b558c1608945f8495187699af66fb189b6e931a1"
SCOPES = ("gem5", "llama.cpp", "sdk", "simulator", "configs", "docker", "workloads",
          "CMakeLists.txt", "run.py", ".gitmodules")


def git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["/usr/bin/git", "-C", str(ROOT), *args], text=True, timeout=60,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}).rstrip("\n")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"cannot verify model sources: {exc}") from exc


def relevant(name: str) -> bool:
    if name.endswith((".md", ".rst")) or name.startswith("workloads/gemmini-tests/calibration/paper/"):
        return False
    if name == "workloads/gemmini-tests/calibration/rocket-v2.json":
        return False  # output of seal, not a model input
    return name.partition("/")[0] in SCOPES


def content_id(files: Mapping[str, str], inputs: Mapping[str, str]) -> str:
    selected = {name: value for name, value in files.items() if relevant(name)}
    payload = json.dumps([selected, dict(inputs)], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=4)
def sources(commit: str) -> dict[str, str]:
    """Bind files, modes and submodule identities without the enclosing commit ID."""
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("invalid measurement commit")
    files: dict[str, str] = {}
    for row in git("ls-tree", "-rz", commit, "--", *SCOPES).split("\0"):
        if not row:
            continue
        info, name = row.split("\t", 1)
        if not relevant(name):
            continue
        mode, kind, oid = info.split()
        if kind == "commit":
            if git("-C", name, "rev-parse", "HEAD") != oid or git("-C", name, "status", "--porcelain"):
                raise ValueError(f"changed submodule {name}")
        files[name] = f"{mode}:{oid}"
    return files


def working_changes(commit: str) -> dict[str, str]:
    changed = git("diff", "--name-only", "-z", commit, "--", *SCOPES)
    extra = git("ls-files", "--others", "--exclude-standard", "-z", "--", *SCOPES)
    result: dict[str, str] = {}
    for name in (changed + extra).split("\0"):
        if name and relevant(name):
            path = ROOT / name
            result[name] = f"{path.lstat().st_mode}:{sha(path)}" if path.is_file() else "removed"
    return result


def guest_inventory(root: Path) -> tuple[Path, dict[str, str]]:
    receipt = root / "task-26-rocket-cpu-calibration.json"
    node = json.loads((root / "nodes/26.json").read_bytes())
    if sha(receipt) != node["sha256"]:
        raise ValueError("unverified ELF receipt")
    inventory = json.loads(receipt.read_bytes())
    elf_index = Path(inventory["elf_root"]) / "inventory.json"
    if sha(elf_index) != inventory["inventory_sha256"]:
        raise ValueError("changed guest inventory")
    index = json.loads(elf_index.read_bytes())
    if index["image"] != IMAGE:
        raise ValueError("guest build image")
    return elf_index.parent, index["files"]


def external_sources(folder: Path) -> dict[str, str]:
    """Include even untracked make includes and symlink targets in the mounted tree."""
    if not folder.is_dir() or folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("missing or redirected stock sources")
    folder = folder.resolve(strict=True)
    records: dict[str, str] = {}
    for path in folder.rglob("*"):
        name = str(path.relative_to(folder))
        if path.is_symlink():
            if not path.resolve(strict=True).is_relative_to(folder):
                raise ValueError(f"external stock link {name}")
            records[name] = "link:" + str(path.readlink())
        elif path.is_file():
            records[name] = f"{path.stat().st_mode}:{sha(path)}"
        elif not path.is_dir():
            raise ValueError(f"invalid stock input {name}")
    if not records:
        raise ValueError("empty stock sources")
    return records


def model_id(root: Path, commit: str) -> str:
    # Cache immutable Git objects, never a measurement of the working tree.
    elf, _ = guest_inventory(root)
    inputs = {"image": IMAGE, "toolchain": sha(ROOT / "docker/gem5-dev.Dockerfile"),
              "inventory": sha(elf / "inventory.json"), "inputs": sha(root / "inputs/frozen.sha256"),
              **{"stock/" + k: v for k, v in external_sources(root / "inputs/tests").items()},
              "contract": sha(root / "inputs/contract-v1.json")}
    recorded = content_id(sources(commit), inputs)
    current = git("rev-parse", "HEAD")
    if recorded != content_id(sources(current), inputs):
        raise ValueError("model content differs from measurement commit")
    return content_id(sources(current) | working_changes(current), inputs)


def source_hunks() -> list[str]:
    """One stable locator per text hunk, including removed and added files."""
    link = git("rev-parse", "HEAD:gem5")
    if git("-C", "gem5", "rev-parse", "HEAD") != link or git("-C", "gem5", "status", "--porcelain"):
        raise ValueError("gem5 checkout differs from gitlink")
    hunks: list[str] = []
    trees: list[tuple[str, tuple[str, ...], str, str, tuple[str, ...]]] = [("", (), BASE, "HEAD", SCOPES)]
    for name, value in sources(git("rev-parse", "HEAD")).items():
        if value.startswith("160000:"):
            trees.append((name + "/", ("-C", name), git("rev-parse", BASE + ":" + name),
                          value.split(":")[1], (".",)))
    for prefix, args, base, head, scope in trees:
        diff = git(*args, "diff", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames",
                   "--diff-algorithm=myers", "--unified=3", "--src-prefix=a/", "--dst-prefix=b/",
                   base, head, "--", *scope)
        path = ""
        for line in diff.splitlines():
            if line.startswith("diff --git "):
                match = re.fullmatch(r"diff --git a/(.+) b/\1", line)
                if not match:
                    raise ValueError(f"ambiguous source path: {line}")
                path = prefix + match[1]
            elif not relevant(path):
                continue
            elif line.startswith("@@ "):
                hunks.append(f"{path} {line.replace(chr(9), ' ')}")
            elif line.startswith("Binary files "):
                raise ValueError(f"non-text model change: {path}")
    return sorted(hunks)


if __name__ == "__main__":
    for locator in source_hunks():
        print(locator)
