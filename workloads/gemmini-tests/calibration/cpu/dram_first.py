"""First-touch v1: a separate HTIF image set, never part of the old ELF inventory."""

import hashlib
import re
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

from .. import rocket_gate as gate
from . import region_check

VERSION = "dram-first-v1"
REFERENCE_SHA256 = "de26aec952a03381774939c3b46c8ddae4bcd78c3a01df57466edb97caf4137b"
CPU = Path(__file__).resolve().parent
MANIFEST = f"cpu/probes-{VERSION}.tsv"
NAMES = ("dram_first_ld", "dram_first_sd")
LINES = tuple(0x84410000 + group * 0x20400 + line * 64
              for group in range(8) for line in range(16))
CHECK = hashlib.sha256(bytes(16)).hexdigest()
DECISION = ("새 탐침으로 판정 (권장): TSI loading and polling affect initial L2 residency; "
            "report the original error and gate the first-touch probe instead.")
BOUNDARIES = ("dc-Request", "l2-Request", "dram-Request",
              "dram-Response", "l2-Response", "dc-Response")


def prepare(out: Path) -> list[str]:
    """Use the original image rules with a private source overlay and fresh objects."""
    overlay = out / "calibration" / "cpu"
    overlay.mkdir(parents=True)
    (out / "rtl").mkdir()
    for name in ("Makefile", "roi.ld", "roi.h"):
        shutil.copyfile(CPU / name, overlay / name)
    shutil.copyfile(CPU.parent / MANIFEST, overlay / "probes.tsv")
    shutil.copyfile(CPU.parent / "kernels/manifest.tsv", out / "manifest.tsv")
    (overlay / "probes.S").write_bytes(
        (CPU / "probes.S").read_bytes() + b"\n" + (CPU / "dram_first.S").read_bytes())
    (out / "entry.S").write_text(region_check.ENTRY)
    for name in NAMES:
        (out / f"{name}.body.c").write_text(f"#define PROBE {name}\n" + region_check.PROBE)
    return ["make", "-f", str(overlay / "Makefile"), f"C={overlay.parent}",
            f"W={CPU.parents[3]}", f"T={CPU.parents[1]}"]


def _varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for index in range(10):
        if offset + index >= len(data):
            break
        byte = data[offset + index]
        value |= (byte & 127) << (index * 7)
        if byte < 128:
            return value, offset + index + 1
    raise ValueError("truncated or oversized packet varint")


def packets(data: bytes) -> Iterator[tuple[int, int, int, int]]:
    """gem5 src/proto/packet.proto: length-prefixed header, then varint-only packets."""
    if not data.startswith(b"gem5"):
        raise ValueError("packet trace magic")
    size, pos = _varint(data, 4)
    pos += size
    if not size or pos > len(data):
        raise ValueError("missing packet header")
    while pos < len(data):
        size, pos = _varint(data, pos)
        end = pos + size
        fields: dict[int, int] = {}
        while pos < end:
            tag, pos = _varint(data, pos)
            if tag & 7 or not 1 <= tag >> 3 <= 7 or tag >> 3 in fields:
                raise ValueError("invalid packet field")
            fields[tag >> 3], pos = _varint(data, pos)
        if pos != end or not {1, 2, 3, 4} <= fields.keys():
            raise ValueError("incomplete packet")
        yield fields[1], fields[2], fields[3], fields[4]


def validate(name: str, start: int, stop: int, traces: dict[str, bytes], stats: str) -> None:
    """Prove cold, ordered misses; never infer the ROI from whole-run statistics."""
    if name not in NAMES or not 0 < start < stop:
        raise ValueError("invalid first-touch interval")
    first = start * 1000
    last = stop * 1000
    targets = set(LINES)
    # MemCmd in src/mem/packet.hh: ReadReq, ReadExReq, ReadCleanReq, ReadSharedReq.
    reads = {1, 26, 28, 29}
    replies = {2, 3, 27}
    previous = [first] * len(LINES)
    for boundary in BOUNDARIES:
        commands = reads if boundary.endswith("Request") else replies
        addresses: list[int] = []
        times: list[int] = []
        for tick, cmd, addr, size in packets(traces[boundary]):
            line = addr & ~63
            if tick > last:
                continue
            if line not in targets:
                if first <= tick and boundary == "dc-Request" and cmd in reads:
                    raise ValueError("unexpected data line")
                continue
            if tick < first:
                raise ValueError("prior first-touch access")
            if cmd not in commands:
                # A write queue must not have supplied the first read.
                if boundary == "dram-Request" and line not in addresses:
                    raise ValueError("write before DRAM read")
                continue
            if size != 64 or (boundary == "dc-Request" and cmd != (29 if name == NAMES[0] else 26)):
                raise ValueError("unexpected line size or command")
            addresses.append(addr)
            times.append(tick)
        if tuple(addresses) != LINES:
            raise ValueError(f"missing, repeated or reordered lines: {boundary}")
        if any(t < p or (boundary == "dram-Response" and t == p)
               for p, t in zip(previous, times, strict=True)):
            raise ValueError(f"packet order: {boundary}")
        previous = times

    def count(field: str) -> int:
        value, = re.findall(r"^system\.mem_ctrl\." + re.escape(field) + r"\s+(\d+)", stats, re.M)
        return int(value)

    actual = count("dram.readBursts")
    if actual < len(LINES) or count("servicedByWrQ") != 0 or count("readBursts") != actual:
        raise ValueError("inconsistent DRAM read accounting")


def collect(root: Path, dest: Path, fast: Path, config: Path, batch: gate.Revisit, commit: str) -> None:
    """Keep the original inventory immutable; rebuild only the two HTIF companions."""
    from .. import run_cpu as q

    reference = CPU.parent / f"reference-{VERSION}.json"
    gate.require(q.digest(reference) == REFERENCE_SHA256, "changed first-touch reference")
    frozen = q.load(reference)
    chain = gate.Revisit(batch.parent, batch.base)
    chain.previous = batch.previous
    images = dest / "images"
    args = prepare(images)
    source = root / "inputs/tests"
    q.run_command([*q.container(root, images, [source]), *args, f"TESTSRC={source}",
                   *(f"rtl/{name}" for name in NAMES)], images / "build.log")
    for name in NAMES:
        out = dest / name
        elf = images / "rtl" / name
        ref = gate.obj(frozen[name])
        gate.require(q.digest(elf) == ref["elf_sha256"], "first-touch ELF mismatch")
        start = time.time_ns()
        gate.require(start > gate.integer(frozen["frozen_ns"]), "unfrozen RTL")
        argv = [str(fast), "-re", f"--outdir={out}", str(config), "--cpu", "minor",
                "--num-cores", "1", "--caches", "--clock", "1GHz", "--mem-size", "2GiB",
                "--iocache-latency", "1", "--rocket", "--bare-metal", "--calibration-htif",
                "--calibration-memory-trace", "--calibration-tsi", str(elf), str(elf)]
        identity: gate.Row = dict(started_ns=start, parent=batch.parent, fast_sha256=q.digest(fast),
                                  P_sha256=q.digest(config), elf_sha256=q.digest(elf), commit=commit,
                                  mode="htif", tsi_sha256=q.digest(elf), poll_ticks=290000,
                                  rom_sha256=gate.digest(bytes.fromhex(config.with_name("rocket_bootrom.hex").read_text())),
                                  htif_sha256=q.digest(config.with_name("rocket_htif.py")))
        if batch.base == gate.CANDIDATE:
            from ..model_contract import model_id
            identity["model_content_id"] = model_id(root, commit)
        argv.insert(3, "--dump-config=" + chain.dump(name, start, identity))
        q.simulate(root, out, argv)
        gate.require(q.digest(fast) == identity["fast_sha256"] and
                     q.digest(config) == identity["P_sha256"] and q.digest(elf) == ref["elf_sha256"],
                     "first-touch inputs changed")
        guest = q.guest(out, "htif", 0)
        (out / "stdout.txt").write_bytes(guest)
        counters = q.counters(guest.decode(), name, CHECK, False)
        validate(name, counters["counter_start"], counters["counter_stop"],
                 {k: (out / f"{k}.trc").read_bytes() for k in BOUNDARIES},
                 (out / "stats.txt").read_text())
        files = {p.name: q.digest(p) for p in out.iterdir() if p.is_file()}
        q.save(out / "run.json", {**identity, **counters, "files": files, "argv": argv})
        chain.append(name, start, files)
    q.save(dest / "manifest.json", chain.manifest())


def compare(judge: gate.Judge, base: str, original: gate.Row, split: str) -> list[gate.Row]:
    """Re-evaluate raw transactions in the judge, independent of the collector."""
    from .. import run_cpu as q

    reference = f"@/reference-{VERSION}.json"
    frozen = gate.decode(judge.read(reference, REFERENCE_SHA256))
    manifest = gate.table(judge.read("@/" + MANIFEST), gate.strings(judge.contract["probes"]))
    gate.require([r["id"] for r in manifest] == list(NAMES) and
                 all((r["N"], r["gate"], r["metric"]) == ("128", "1", "aggregate")
                     for r in manifest), "first-touch manifest")
    gate.require(frozen["manifest_sha256"] == judge.inputs["@/" + MANIFEST] and
                 frozen["source_sha256"] == gate.digest(judge.read("@/cpu/dram_first.S").encode()),
                 "stale first-touch source")
    parent, completed = (judge.issuer or judge).batch_parent(base)
    chain = gate.Revisit(parent, base)
    chain.previous = gate.string(judge.obj(base + ".json")["head"])
    last_start = max(judge.last_start, completed, gate.integer(frozen["frozen_ns"]))
    result: list[gate.Row] = []
    folder = base.rsplit("/", 1)[0] + "/" + VERSION
    for name in NAMES:
        ref = gate.obj(frozen[name])
        gate.require((ref["d_misses"], ref["dram_reads"], ref["l2_hits"]) == (128, 128, 0),
                     "invalid RTL first-touch evidence")
        path = f"{folder}/{name}"
        run = judge.obj(path + "/run.json")
        if base == gate.CANDIDATE:
            from .. import launch
            _ = launch.verify(judge, path, run, judge.obj(path + "/config.json"))
            gate.require(run["model_content_id"] == original["model_content_id"], "first-touch model")
        start = gate.integer(run["started_ns"])
        gate.require(start > last_start and run["parent"] == parent and
                     all(run[k] == original[k] for k in ("fast_sha256", "P_sha256", "commit", "mode",
                                                         "rom_sha256", "htif_sha256", "poll_ticks")),
                     "mixed first-touch run")
        last_start = start
        elf = f"{folder}/images/rtl/{name}"
        argv = gate.strings(run["argv"])
        cmd = judge.obj(path + "/runner.command.json")
        original_args = gate.strings(original["argv"])
        dump = chain.dump(name, start, run)
        # QA copies verify local bytes, but must retain the original launch.
        output = judge.path(path) if judge.candidate_dir else judge.origin / path
        image = judge.path(elf) if judge.candidate_dir else judge.origin / elf
        expected = [*original_args[:2], f"--outdir={output}", f"--dump-config={dump}", *original_args[4:-3],
                    "--calibration-memory-trace", "--calibration-tsi", str(image), str(image)]
        gate.require(argv == expected and cmd["exit"] == 0 and gate.strings(cmd["argv"])[-len(argv):] == argv,
                     "first-touch launch mismatch")

        def read_bytes(file: str) -> bytes:
            data = judge.path(file).read_bytes()
            judge.inputs[file] = gate.digest(data)
            return data

        gate.require(gate.digest(read_bytes(elf)) == run["elf_sha256"] == run["tsi_sha256"] == ref["elf_sha256"],
                     "first-touch ELF mismatch")
        files = gate.obj(run["files"])
        required = {*gate.REVISIT_OUTPUTS, *gate.HTIF_OUTPUTS, dump} - {"run.json"}
        gate.require(required | {k + ".trc" for k in BOUNDARIES} <= files.keys(), "missing first-touch file")
        for file, digest in files.items():
            gate.require(Path(file).name == file and judge.hash(judge.path(f"{path}/{file}")) == digest,
                         "stale first-touch output")
            judge.inputs[f"{path}/{file}"] = gate.string(digest)
        chain.append(name, start, {file: gate.string(digest) for file, digest in files.items()})
        gate.require(judge.read(f"{path}/{dump}").strip(), "empty first-touch dump")
        system = gate.obj(judge.obj(path + "/config.json")["system"])
        l2 = gate.obj(system["l2cache"])
        gate.require(gate.obj(system["clk_domain"])["clock"] == [1000] and
                     gate.obj(system["workload"])["bootloader"] == l2["tsi_image"] == argv[-1] and
                     l2["boot_rom"] is True and gate.single_cpu(system)["executeRocketMemory"] is True,
                     "wrong first-touch configuration")
        counters = q.counters(q.guest(judge.path(path), "htif", 0).decode(), name, CHECK, False)
        gate.require(all(run[k] == val for k, val in counters.items()), "stale first-touch counters")
        judge.manifests[name] = judge.inputs["@/" + MANIFEST]
        judge.revisit_output(path, run, [dict(test=name, metric="aggregate", **counters)])
        validate(name, counters["counter_start"], counters["counter_stop"],
                 {k: read_bytes(f"{path}/{k}.trc") for k in BOUNDARIES}, judge.read(path + "/stats.txt"))
        row = gate.ratio((name, "aggregate", 0), ref["cycles"], counters["cycles"], True)
        row.update(split=split, record_ref=path + "/run.json", rtl_ref=reference,
                   output_sha256=CHECK, dram_reads=len(LINES), l2_hits=0)
        result.append(row)
    gate.require(judge.obj(folder + "/manifest.json") == chain.manifest(), "first-touch inventory mismatch")
    judge.last_start = last_start
    return result


def substitute(rows: list[gate.Row], replacements: list[gate.Row]) -> None:
    """Apply the decision only to this report, after both new runs validate."""
    cold = [r for r in rows if gate.key(r) in gate.COLD]
    gate.require(len(cold) == 2 and {gate.key(r) for r in cold} == gate.COLD, "cold row coverage")
    gate.require([gate.key(r) for r in replacements] == [(name, "aggregate", 0) for name in NAMES]
                 and all(r["gate"] is True for r in replacements), "replacement row coverage")
    for row in cold:
        row.update(gate=False, reason=DECISION)
    rows.extend(replacements)
