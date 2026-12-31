# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -m calibration.cpu.predictor_version ROOT ROOT/retries/14/UUID/pred-init-v2
"""Bind diagnostic predictor initialization to the original, untimed probe bodies."""
import argparse
import re
import struct
from pathlib import Path

from .. import rocket_gate as gate
from .. import run_cpu as runner
from . import region_check, test_probes

VERSION = "pred-init-v2"
STEP = gate.integer(gate.VERSIONS[VERSION]["step"])


def roi(path: Path) -> tuple[int, bytes]:
    """Resolve the actual section address rather than assuming a linker default."""
    data = path.read_bytes()
    sections = test_probes.sections(data)
    offset, = struct.unpack_from("<Q", data, 40)
    stride, = struct.unpack_from("<H", data, 58)
    address, = struct.unpack_from("<Q", data, offset + stride * list(sections).index(".roi") + 16)
    return address, sections[".roi"][1]


def inspect_image(previous: bytes, current: bytes) -> gate.Row:
    """Check pre-counter call sites and retain the original machine-code contract."""
    start = bytes.fromhex("732700c0")
    openings = [m.start() for m in re.finditer(start, previous)]
    gate.require(openings and openings == [m.start() for m in re.finditer(start, current)],
                 "shifted opening counter")
    gate.require(test_probes.bodies(previous) == test_probes.bodies(current), "changed timed body")
    sweep = bytes.fromhex("6314000013000000") * 1024
    offset = current.index(sweep)
    gate.require(offset % 16384 == 0 and current.count(sweep) == 1, "predictor sweep alignment")
    calls = []
    for limit in openings:
        site = previous.rindex(bytes.fromhex("130e0000"), 0, limit)
        word = int.from_bytes(current[site:site+4], "little")
        gate.require(word & 0xfff == 0x76f and test_probes.jal_target(site, word) == offset,
                     "missing call to common predictor initialization")
        fence = current.rindex(bytes.fromhex("0f00f00f"), site, limit)
        jump = fence + 4
        target = limit - 60
        word = int.from_bytes(current[jump:jump+4], "little")
        gate.require(word & 0xfff == 0x06f and test_probes.jal_target(jump, word) == target
                     and current[target:limit] == bytes.fromhex("13000000") * 15,
                     "counter line not traversed")
        calls.append(site)
    gate.require(len(set(calls)) == len(openings), "shared call site")
    end = current.index(bytes.fromhex("67000700"), offset) + 4
    return {"openings": openings, "calls": calls, "offset": offset, "length": end-offset,
            "init_sha256": region_check.sha(current[offset:end])}


def manifest(root: Path, version: Path) -> gate.Row:
    gate.require(version.name == VERSION and version.is_relative_to(root/f"retries/{STEP}"),
                 "invalid predictor reference directory")
    parent = runner.receipt(root, 26)
    base = Path(gate.string(parent["elf_root"]))
    gate.require(runner.digest(base/"inventory.json") == parent["inventory_sha256"], "base inventory")
    inventory = gate.obj(runner.load(base/"inventory.json")["files"])
    judge = gate.Judge(root)
    judge.manifests_cpu()
    names = {t for t, spec in judge.probes.items() if spec["group"] in ("pred", "front")}
    dest = version/"elf"
    for mode in runner.MODES:
        gate.require({p.name for p in (dest/mode).iterdir()} == names, "branch overlay coverage")
    rows: gate.Row = {}
    initializers = set()
    for name in sorted(names):
        images = []
        files: gate.Row = {}
        for mode in runner.MODES:
            key = f"{mode}/{name}"
            path = dest/key
            digest = runner.digest(path)
            gate.require(runner.digest(base/key) == inventory[key] != digest, "unchanged or stale ELF")
            files[mode] = {"sha256": digest, "base_sha256": inventory[key]}
            image = roi(path)
            gate.require(image[0] == roi(base/key)[0], "moved ROI")
            images.append(image)
        original = test_probes.sections((base/"rtl"/name).read_bytes())[".roi"][1]
        check = inspect_image(original, images[0][1])
        initializers.add(check["init_sha256"])
        rows[name] = dict(check, images=files, roi_sha256=region_check.same(images))
    gate.require(len(initializers) == 1, "different predictor initialization bytes")
    return dict(version=VERSION, parent=parent["inventory_sha256"], probes=rows,
                sources={f: runner.digest(Path(__file__).parent/f)
                         for f in ("predictor_init.inc", "predictor.mk", "probes.S", "roi.ld")})


def publish(root: Path, version: Path) -> gate.Row:
    """Bind the diagnostic captures without changing the adopted timing inventory."""
    source = version/"manifest.json"
    stored = runner.load(source)
    gate.require(stored == manifest(root, version), "stale version manifest")
    document = dict(stored, elf_root=str(version/"elf"),
                    source={"path": str(source), "sha256": runner.digest(source)})
    target = root/"measure"/VERSION/"manifest.json"
    if target.exists():
        gate.require(runner.load(target) == document, "conflicting version manifest")
    else:
        runner.save(target, document)
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("version", type=Path)
    args = parser.parse_args()
    root, version = (p.resolve(strict=True) for p in (args.root, args.version))
    runner.save(version/"manifest.json", manifest(root, version))
