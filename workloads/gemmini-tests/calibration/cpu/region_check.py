"""Build input preparation and independent checks of linked RV64 images."""

import csv
import hashlib
import re
import struct
from array import array
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from .. import rocket_gate as gate
from ..kernels import extract, test_kernels
from . import test_probes

C = Path(__file__).resolve().parents[1]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def prepare(out: Path) -> None:
    """Reuse the independent host test's unmodified C interfaces, not its libm."""
    extract.extract(test_kernels.SRC, out)
    version = (test_kernels.SRC / "ggml/src/ggml-version.h.in").read_text()
    for key in ("MAJOR", "MINOR", "PATCH"):
        version = version.replace(f"@GGML_VERSION_{key}@", "1")
    _ = (out / "ggml-version.h").write_text(
        version.replace("@GGML_VERSION@", "1.1.1").replace("@GGML_BUILD_COMMIT@", extract.PIN)
    )
    _ = (out / "oracle.c").write_text(test_kernels.ORACLE)
    _ = (out / "runner.c").write_text(test_kernels.RUNNER)


def verify_vectors(out: Path) -> dict[str, dict[str, str]]:
    results: dict[str, dict[str, str]] = {}
    directories: set[str] = set()
    for index, spec in enumerate(rows(out / "manifest.tsv")):
        name, n, op = spec["id"], int(spec["length"]), index // 2
        run = out / "qemu" / name
        for variant in ("original", "extracted"):
            cwd = (run / variant / "cwd").read_text().strip()
            if not Path(cwd).is_absolute() or cwd in directories or Path(cwd).is_relative_to(out):
                raise ValueError(f"{name}: invalid or reused guest cwd")
            directories.add(cwd)
        raw = (run / "original/stdout").read_bytes()
        q = n // 32 * 34
        start = {1: 2*q, 4: q+4*n, 8: 6*n}.get(op, 8*n)
        size = {0: q, 1: 4, 2: 4*n+8, 9: 2*n}.get(op, 4*n)
        if len(raw) != start + size or raw != (run / "extracted/stdout").read_bytes():
            raise ValueError(f"{name}: RV64 original/extracted byte mismatch")
        if sha(raw[:start]) != spec["inputs_sha256"]:
            raise ValueError(f"{name}: RV64 input mismatch")
        results[name] = {"input_sha256": sha(raw[:start]), "output_sha256": sha(raw[start:]),
                         "host_sha256": spec["expected_sha256"]}
    return results


ENTRY = r"""
.section .text.entry,"ax"
.global roi_entry
roi_entry:
    mv t0,sp
    la sp,roi_stack
    addi sp,sp,-32
    sd t0,0(sp)
    sd ra,8(sp)
    sd a0,16(sp)
    fscsr zero
    li a0,0
    call body
    ld a1,16(sp)
    ld ra,8(sp)
    ld sp,0(sp)
#ifdef COPY_OBS
    ld a1,16(a1)
    .irp off,0,8,16,24,32,40,48,56
    ld t0,\off(a0)
    sd t0,\off(a1)
    .endr
#endif
    ret
"""

PROBE = """
#include "roi.h"
extern void PROBE(void *);
static _Alignas(64) uint64_t hot[8];
static _Alignas(65536) uint64_t virgin[512] = { [511] = 1 };
static _Alignas(65536) uint64_t scratch[8192];
static _Alignas(64) struct observation result[2];
void *body(void) {
    _Alignas(64) struct roi_ctx ctx;
    ctx.x = hot;
    ctx.y = virgin;
    ctx.out = result;
    ctx.scratch = scratch;
    ctx.length = 64;
    hot[0] = (uint64_t)-128;
    hot[1] = (uintptr_t)hot;
    hot[3] = 3;
    hot[4] = 0x40800000;
    hot[5] = 0x4010000000000000;
    PROBE(&ctx);
    return result;
}
"""

KERNEL = r"""
#include "driver.c"
uint64_t observation[3];
void body(void) {
    void *p = kernel_prepare(LENGTH);
    if (!p) return;
    uint64_t start, stop;
    __asm__ volatile ("fence; rdcycle %0" : "=r"(start) :: "memory");
    kernel(p);
    __asm__ volatile ("rdcycle %0" : "=r"(stop) :: "memory");
    observation[0] = start;
    observation[1] = stop;
    observation[2] = (uintptr_t)p;
}
"""

REPORT = r"""
#include <stdio.h>
#include <stdint.h>
extern uint64_t observation[3];
extern void roi_entry(void);
extern const unsigned char original[];
__asm__(".pushsection .rodata\noriginal: .incbin \"qemu/" ID "/original/stdout\"\n.popsection");
static int equal(const void *data, unsigned offset, unsigned size) {
    const unsigned char *p = data;
    for (unsigned i=0; i<size; ++i)
        if (p[i] != original[offset+i]) return 0;
    return 1;
}
int main(void) {
    roi_entry();
    unsigned long long a = observation[0], b = observation[1];
    void **ctx = (void **)observation[2];
    if (!ctx || b <= a || !equal(ctx[0],0,X) || !equal(ctx[1],X,Y)
        || !equal(ctx[2],X+Y,Z) || !equal(ctx[3],X+Y+Z,S)) return 2;
    printf("COUNTERS %s %llu %llu\nCALIB %s %llu\nCHECK %s %s\n",
           ID,a,b,ID,b-a,ID,DIGEST);
    return 0;
}
"""


def generate(out: Path) -> None:
    vectors = verify_vectors(out)
    _ = (out / "entry.S").write_text(ENTRY)
    for spec in rows(C / "cpu/probes.tsv"):
        name = spec["id"]
        _ = (out / f"{name}.body.c").write_text(f"#define PROBE {name}\n" + PROBE)
    for i, spec in enumerate(rows(out / "manifest.tsv")):
        name, n, op = spec["id"], int(spec["length"]), i // 2
        q = n // 32 * 34
        _ = (out / f"{name}.body.c").write_text(f"#define CAL_KERNEL {op}\n#define LENGTH {n}\n" + KERNEL)
        defines = {"ID": f'"{name}"', "DIGEST": f'"{vectors[name]["output_sha256"]}"',
                   "X": {1: q, 4: q, 8: 2*n}.get(op, 4*n), "Y": q if op == 1 else 4*n,
                   "Z": {0: q, 1: 4, 9: 2*n}.get(op, 4*n), "S": 8 if op == 2 else 0}
        _ = (out / f"{name}.report.c").write_text(
            "".join(f"#define {k} {v}\n" for k, v in defines.items()) + REPORT)
    for mode in ("bm", "rtl", "se"):
        (out / mode).mkdir()


# Run binutils in the development image. objcopy needs an explicit output:
# without one it tries to replace the sealed input executable.
DUMP = r"""
set -eu
for mode in rtl bm se; do
    mkdir "$mode"
    for id in "${@:2}"; do
        elf="$1/$mode/$id"
        dst="$mode/$id"
        riscv64-unknown-elf-readelf -lWs "$elf" > "$dst.headers"
        if test -f "$1/$id.payload"; then
            riscv64-unknown-elf-objdump -dr -j .roi "$elf" > "$dst.dis"
            riscv64-unknown-elf-objcopy --dump-section .roi="$dst.bin" "$elf" /tmp/copy
            if test "$mode" = rtl; then
                riscv64-unknown-elf-readelf -WrS "$1/$id.payload" > "$id.rel"
            fi
        else
            riscv64-unknown-elf-objdump -dr "$elf" > "$dst.dis"
        fi
    done
done
"""


def same(images: list[tuple[int, bytes]]) -> str:
    if len(images) != 3 or not images[0][1]:
        raise ValueError("missing ROI")
    data = images[0][1]
    for addr, raw in images:
        if addr % 65536:
            raise ValueError("branch alignment")
        if raw != data:
            raise ValueError("closure bytes")
    return sha(data)


def layout(headers: Path) -> str:
    """Load at VA, as after crt0's data copy. No guest code is patched."""
    lines: list[str] = []
    for line in headers.read_text().splitlines():
        parts = line.split()
        if parts and parts[0] == "LOAD":
            lines.append("LOAD " + " ".join(parts[i] for i in (1, 2, 4, 5)))
        if len(parts) == 8 and parts[7] in {
            "main", "__global_pointer$", "exit", "_exit", "abort", "printf", "__printf_chk",
            "puts", "putchar", "mlockall",
        }:
            lines.append(f"{parts[7]} {parts[1]}")
    return "\n".join(lines) + "\n"


def windows(name: str, markers: list[int], total: int) -> dict[str, tuple[int, int]]:
    """Half-open zero-based instruction slices, excluding the boundary reads."""
    metrics = [r["metric"] for r in rows(C / "gemmini-gates.tsv")
               if r["test"] == name and r["metric"] not in ("ideal", "cpu_conv+pool")]
    if not metrics:
        gate.require(not markers, f"{name}: unexpected counter")
        return {"untimed-main": (0, total)}
    pairs: dict[str, tuple[int, int]] = {}
    pos = 0
    for key in metrics:
        if name == "calib_micro":
            pairs[key + ":warm"] = pos, pos+1
            pos += 2
        if name.startswith("tiled_matmul") and key == "gemmini_cycles":
            pairs[key + ":inner"] = pos+1, pos+2
            pairs[key] = pos, pos+3
            pos += 4
        else:
            pairs[key] = pos, pos+1
            pos += 2
    gate.require(pos == len(markers), f"{name}: incomplete counter coverage")
    return {key: (markers[a], markers[b]-1) for key, (a, b) in pairs.items()}


type Objects = list[tuple[int, int, str]]
type Command = tuple[int, int | str, int | str]


def operand(value: int, objects: Objects) -> int | str:
    if not value:
        return 0
    if 0x6f800000 <= value < 0x70000000:
        return f"entry-sp{value - (0x70000000 - 64):+d}"
    matches = [f"{name}+{value-base}" for base, size, name in objects if base <= value < base + size]
    if len(matches) != 1:
        raise ValueError(f"unresolved or ambiguous DMA operand {value:#x}")
    return matches[0]


def command(word: int, a: int, b: int, objects: Objects) -> Command:
    """Only DRAM fields may relocate. Preserve local addresses, strides and config bits."""
    fn = word >> 25
    both = fn in (10, 11, 20, 21)
    return (fn, operand(a, objects) if both or fn in (1, 2, 3, 14) else a,
            operand(b, objects) if both else b)


@dataclass(frozen=True)
class Window:
    start: int
    count: int
    stream: str
    commands: list[Command]
    offsets: list[int]
    opcodes: str
    first_pc: int


def contrast(left: Window, right: Window) -> gate.Row:
    """Preserve differences instead of promoting partial equivalence to a pass."""
    first = next((i for i, (a, b) in enumerate(zip(left.commands, right.commands, strict=False))
                  if a != b), min(len(left.commands), len(right.commands)))
    equal = left.commands == right.commands
    return {
        "instruction_words_in_order": left.count == right.count and left.stream == right.stream,
        "opcodes_in_order": left.opcodes == right.opcodes,
        "pc_relocation": right.first_pc - left.first_pc,
        "command_order": [a[0] for a in left.commands] == [a[0] for a in right.commands],
        "rocc_arguments": [a for a in left.commands if a[0] >= 0] == [a for a in right.commands if a[0] >= 0],
        "fences": [(i, a) for i, a in enumerate(left.commands) if a[0] < 0] ==
                  [(i, a) for i, a in enumerate(right.commands) if a[0] < 0],
        "instruction_offsets": left.offsets == right.offsets,
        "first_command_difference": None if equal else [first, left.commands[first:first+1], right.commands[first:first+1]],
        "equivalence": "reject" if not equal or left.stream != right.stream or left.offsets != right.offsets
                       or left.count != right.count
                       else "match",
    }


def trace_mode(folder: Path, name: str, elf: Path) -> tuple[gate.Row, dict[str, Window]]:
    """Reconstruct ordered words directly from dynamic PCs and the bound executable."""
    mode = elf.parent.name
    path = folder / "runs" / mode / name
    headers = folder / mode / f"{name}.headers"
    objects: Objects = []
    code: dict[int, int] = {}
    opcodes: dict[int, int] = {}
    data = elf.read_bytes()
    for line in headers.read_text().splitlines():
        fields = line.split()
        if len(fields) == 8 and fields[3] == "OBJECT":
            objects.append((int(fields[1], 16), int(fields[2], 0), fields[7]))
        if fields and fields[0] == "LOAD" and "E" in "".join(fields[6:]):
            offset, base, size = (int(fields[i], 16) for i in (1, 2, 4))
            for j in range(0, size, 2):
                word = int.from_bytes(data[offset+j:offset+j+4], "little")
                code[base+j] = word if word & 3 == 3 else word & 65535
                # Compare major opcodes independently from relocation immediates.
                # C uses quadrant + funct3, custom3 additionally carries funct7.
                opcodes[base+j] = ((word & 3) | (word & 0xe000) if word & 3 != 3 else
                                   word & 127 | (word & 0xfe000000 if word & 127 == 123 else 0))
    pcs = array("I")
    with (path / "pcs").open("rb") as source:
        pcs.frombytes(source.read())
    events = (path / "stdout").read_text().splitlines()
    gate.require(events and events[-1] == f"exit {len(pcs)} 0" and len(pcs), f"{mode}/{name}: guest exit")
    markers: list[int] = []
    ordered: list[tuple[int, Command]] = []
    moves: dict[str, int] = {}
    services: list[int] = []
    previous = 0
    for event in events[:-1]:
        kind, *parts = event.split()
        i, pc, *args = map(int, parts)
        gate.require(previous < i <= len(pcs) and pcs[i-1] == pc, "event order/PC")
        previous = i
        word = code[pc]
        if kind == "counter":
            gate.require(word & 0xfffff07f == 0xc0002073 and not args, "counter opcode")
            markers.append(i)
        elif kind == "fence":
            gate.require(word & 127 == 15 and args == [word], "fence opcode")
            ordered.append((i, (-1, word, 0)))
        elif kind == "rocc":
            gate.require(word & 127 == 123 and args[0] == word, "RoCC opcode")
            _, a, b = args
            cmd = command(word, a, b, objects)
            for raw, ref in zip((a, b), cmd[1:], strict=True):
                if isinstance(ref, str):
                    gate.require(moves.setdefault(ref, raw) == raw, "ambiguous relocation")
            ordered.append((i, cmd))
        else:
            gate.require(kind == "service", "unknown trace event")
            services.append(i)
    gate.require(any(c[0] >= 0 for _, c in ordered), "missing dynamic commands")
    slices: dict[str, Window] = {}
    for key, (start, stop) in windows(name, markers, len(pcs)).items():
        gate.require(stop > start, "empty instruction trace")
        if markers:
            gate.require(not any(start < i <= stop for i in services), "runtime service inside ROI")
        digest = hashlib.sha256()
        opcode_digest = hashlib.sha256()
        issues = 0
        for pos in range(start, stop, 65536):
            chunk = pcs[pos:min(pos+65536, stop)]
            words = array("I", map(code.__getitem__, chunk))
            digest.update(words.tobytes())
            ops = array("I", map(opcodes.__getitem__, chunk)).tobytes()
            opcode_digest.update(ops)
            low = ops[::4]
            issues += low.count(123) + low.count(15)
        segment = [(i, cmd) for i, cmd in ordered if start < i <= stop]
        gate.require(len(segment) == issues, "incomplete command/fence evidence")
        slices[key] = Window(start, stop-start, digest.hexdigest(), [cmd for _, cmd in segment],
                             [i-start-1 for i, _ in segment], opcode_digest.hexdigest(), pcs[start])
    return {"elf_sha256": sha(data), "pcs_sha256": sha(pcs.tobytes()),
            "events_sha256": sha((path / "stdout").read_bytes()), "instruction_count": len(pcs),
            "counter_ordinals": markers, "relocations": moves, "cwd": (path / "cwd").read_text().strip(),
            "windows": {k: vars(v) for k, v in slices.items()}}, slices


def legacy(folder: Path, name: str, out: Path) -> gate.Row:
    reports: gate.Row = {}
    streams: dict[str, dict[str, Window]] = {}
    for mode in ("rtl", "bm", "se"):
        reports[mode], streams[mode] = trace_mode(folder, name, out / mode / name)
    pairs = {f"{a}-{b}": {k: contrast(row, streams[b][k]) for k, row in streams[a].items()}
             for a, b in combinations(streams, 2)}
    return {"modes": reports, "comparisons": pairs,
            "scope": "untimed main ABI" if "untimed-main" in streams["rtl"] else "rdcycle windows"}


# Like the kernel harness, compile this adapter only in the evidence directory.
# The same unmodified scalar ISA and NPU implementations execute all three ELFs.
LEGACY_RUNNER = r"""
#include <unicorn/unicorn.h>
#include <unicorn/riscv.h>
#include "npu/gemmini/GemminiDevice.h"
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;
using U = uint64_t;
static uc_engine *cpu;
static void check(uc_err e) {
    if (e != UC_ERR_OK) throw std::runtime_error(uc_strerror(e));
}
static U reg(unsigned i) {
    U value;
    check(uc_reg_read(cpu, UC_RISCV_REG_X0 + i, &value));
    return value;
}
static void put(unsigned i, U value) {
    if (i) check(uc_reg_write(cpu, UC_RISCV_REG_X0 + i, &value));
}

// Standalone event loop with DMA into the very same memory as the guest.
// No gem5, no target clock measurement. Keep commands in flight until a
// fence or response, including for tests of the architectural counters.
struct Host : DeviceHost {
    GemminiDevice *dev = nullptr;
    U now = 0, response = 0, value = 0;
    std::multimap<U, IssuedMemoryRequest> transfers;
    void schedule_wakeup(Tick) override {}
    void command_unstalled(Tick) override {}
    void memory_requests_pending(Tick at) override {
        while (auto r = dev->memory_port().take_request())
            transfers.emplace(at + 100, std::move(*r));
    }
    void response_ready(Tick, U id, U v) override { response = id; value = v; }
    void model_fault(Tick, U, const char *why) override { throw std::runtime_error(why); }
    void advance() {
        auto event = dev->next_event_tick();
        if (event && (transfers.empty() || *event <= transfers.begin()->first)) {
            now = *event;
            dev->run_until(now);
            return;
        }
        if (transfers.empty()) throw std::runtime_error("NPU deadlock");
        auto t = transfers.extract(transfers.begin());
        now = t.key();
        auto &r = t.mapped().request;
        MemoryResponse reply{t.mapped().id, MemoryStatus::Ok, {}};
        if (r.op == MemoryOp::Read) {
            reply.data.resize(r.size);
            check(uc_mem_read(cpu, r.address, reply.data.data(), r.size));
        } else {
            check(uc_mem_write(cpu, r.address, r.data.data(), r.size));
        }
        dev->memory_port().complete(std::move(reply));
        dev->on_memory_response(now);
    }
    void drain() { while (!dev->quiescent()) advance(); }
    void issue(RawCommand c) {
        while (dev->try_accept(c, now) == Accept::Stall) advance();
        if (c.xd()) {
            while (response != c.command_id) advance();
            put(c.rd(), value);
        }
    }
};

static U base, pc, ordinal;
static std::vector<uint8_t> image(32 << 20);
static std::set<U> services;
static std::ofstream pcs;
static uint32_t word;
static bool stopped;
static void step(uc_engine *engine, U address, uint32_t, void *) {
    pc = address;
    if (pc < base || pc + 4 > base + image.size()) {
        uc_emu_stop(engine);
        return;
    }
    std::memcpy(&word, &image[pc-base], 4);
    if ((word & 3) != 3) word &= 0xffff;
    const uint32_t ip = pc;
    pcs.write(reinterpret_cast<const char *>(&ip), sizeof(ip));
    ++ordinal;
    if ((word & 127) == 0x7b || (word & 0xfffff07f) == 0xc0002073 ||
        (word & 127) == 15 || services.count(pc)) {
        stopped = true;
        uc_emu_stop(engine);
    }
}

int main(int argc, char **argv) try {
    if (argc != 4) return 2;
    std::ifstream elf(argv[1], std::ios::binary), layout(argv[2]);
    pcs.exceptions(std::ios::failbit | std::ios::badbit);
    pcs.open(argv[3], std::ios::binary);
    std::map<std::string, U> sym;
    std::string key;
    check(uc_open(UC_ARCH_RISCV, UC_MODE_RISCV64, &cpu));
    while (layout >> key) {
        U a, b, size, memory;
        layout >> std::hex >> a;
        if (key == "LOAD") {
            layout >> b >> size >> memory;
            if (!base) base = b & ~U(4095);
            if (b < base || memory > image.size() || b-base > image.size()-memory || size > memory)
                throw std::runtime_error("invalid LOAD");
            if (!elf.seekg(a).read(reinterpret_cast<char *>(&image[b-base]), size)) return 2;
        } else {
            sym[key] = a;
            if (key != "main" && key != "__global_pointer$") services.insert(a);
        }
    }
    check(uc_mem_map(cpu, base, image.size(), UC_PROT_ALL));
    check(uc_mem_write(cpu, base, image.data(), image.size()));
    constexpr U top = 0x70000000;
    check(uc_mem_map(cpu, top-(8<<20), 8<<20, UC_PROT_READ | UC_PROT_WRITE));
    // The return sentinel must be fetchable before the emulator checks 'until'.
    check(uc_mem_map(cpu, top, 4096, UC_PROT_READ | UC_PROT_EXEC));
    U status = 0x6000;
    check(uc_reg_write(cpu, UC_RISCV_REG_MSTATUS, &status));
    put(1, top); put(2, top-64); put(3, sym.at("__global_pointer$")); put(10, 1);
    Host host;
    NpuConfig config{IsaRevision::GemminiAisaV1,8,20,32,16,4,4096,2,1024,64,128,
                     Dataflow::Both,Precision::Int8,std::nullopt};
    GemminiTiming timing;
    timing.clock = Clock{1000};
    timing.rs_entries_load = 8; timing.rs_entries_execute = 16; timing.rs_entries_store = 4;
    timing.dma_requests_in_flight = 32; timing.config_cycles = 1;
    timing.ex_in_flight = 5; timing.ex_min_rows = 4; timing.ex_latency_cycles = 37;
    GemminiDevice device(host, config, timing);
    host.dev = &device;
    uc_hook hook;
    check(uc_hook_add(cpu, &hook, UC_HOOK_CODE, reinterpret_cast<void *>(step), nullptr, 1, 0));
    U next = sym.at("main"), id = 0, markers = 0;
    while (next != top) {
        stopped = false;
        check(uc_emu_start(cpu, next, top, 0, 0));
        if (!stopped) {
            U end;
            check(uc_reg_read(cpu, UC_RISCV_REG_PC, &end));
            if (end != top) throw std::runtime_error("unexpected stop");
            break;
        }
        if (pc == sym["exit"] || pc == sym["_exit"]) break;
        if (pc == sym["abort"]) throw std::runtime_error("abort");
        if (services.count(pc)) {
            // Only output and mlockall are provided at the main ABI boundary.
            std::cout << "service " << ordinal << ' ' << pc << '\n';
            put(10, 0);
            next = reg(1);
            continue;
        }
        if ((word & 127) == 0x7b) {
            RawCommand c{++id, 0, word, reg((word>>15)&31), reg((word>>20)&31)};
            std::cout << "rocc " << ordinal << ' ' << pc << ' ' << word << ' '
                      << c.rs1 << ' ' << c.rs2 << '\n';
            host.issue(c);
        } else if ((word & 127) == 15) {
            std::cout << "fence " << ordinal << ' ' << pc << ' ' << word << '\n';
            host.drain();
        } else {
            std::cout << "counter " << ordinal << ' ' << pc << '\n';
            put((word>>7)&31, ++markers); // delimiter token, never reported as timing
        }
        next = pc + 4;
    }
    host.drain();
    pcs.close();
    int result = static_cast<int>(reg(10));
    std::cout << "exit " << ordinal << ' ' << result << std::endl;
    check(uc_close(cpu));
    return result == 0 ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << " pc=" << std::hex << pc << " word=" << word << '\n';
    return 2;
}
"""


def image(prefix: Path, name: str) -> tuple[int, bytes]:
    headers = (prefix / f"{name}.headers").read_text()
    data = (prefix / f"{name}.bin").read_bytes()
    symbols = {m[2]: int(m[1], 16) for m in re.finditer(
        r"(?m)^\s*\d+:\s+([0-9a-f]+)\s+\d+\s+\w+\s+\w+\s+\w+\s+\d+\s+(\S+)$", headers)}
    pc = symbols["roi_entry"]
    if symbols["roi_stack"] != pc + len(data) or not any(
        int(parts[2], 16) == int(parts[3], 16) <= pc and
        int(parts[2], 16) + int(parts[4], 16) == pc + len(data)
        for line in headers.splitlines() if (parts := line.split()) and parts[0] == "LOAD"
    ):
        raise ValueError(f"{name}: missing load segment")
    dis = (prefix / f"{name}.dis").read_text()
    stop = max(
        int(m[1], 16) + int(m[2]) for m in re.finditer(
            r"(?m)^\s*\d+:\s+([0-9a-f]+)\s+(\d+)\s+FUNC", headers)
        if pc <= int(m[1], 16) < pc + len(data))
    counts: list[int] = []
    for line in dis.splitlines():
        match = re.match(r"\s*([0-9a-f]+):\s+[0-9a-f]+\s+(.+)", line)
        if not match or int(match[1], 16) >= stop:
            continue
        if re.search(r"\b(gp|tp)\b|@plt", match[2]):
            raise ValueError(f"{name}: external operand {line}")
        if match[2].startswith("rdcycle"):
            counts.append(int(match[1], 16) - pc)
    if len(counts) not in (2, 4):
        raise ValueError(f"{name}: counter boundaries {counts}")
    for begin, end in zip(counts[::2], counts[1::2], strict=True):
        if end < begin + 4 or (end == begin + 4) != (name == "empty"):
            raise ValueError(f"{name}: empty body")
    return pc, data


def static(out: Path, proof: Path) -> dict[str, dict[str, str | int]]:
    probes = test_probes.sections((out / "probes.o").read_bytes())
    test_probes.verify_image(probes)
    vectors = verify_vectors(out)
    result: dict[str, dict[str, str | int]] = {}
    for row in rows(C / "cpu/probes.tsv") + rows(out / "manifest.tsv"):
        name = row["id"]
        rel = (proof / f"{name}.rel").read_text()
        for line in rel.splitlines():
            if "R_RISCV_" in line and not re.search(
                r"R_RISCV_(?:PCREL_(?:HI20|LO12_[IS])|(?:RVC_)?(?:JUMP|BRANCH)|JAL|CALL_PLT|RELAX)\s", line):
                raise ValueError(f"{name}: unclosed relocation {line}")
            if re.search(r"\]\s+\S+\s+(?:PROGBITS|NOBITS)\s+.*\s+[A-Z]*A[A-Z]*\s+", line) and ".roi " not in line:
                raise ValueError(f"{name}: external section {line}")
        images = [image(proof / mode, name) for mode in ("rtl", "bm", "se")]
        for mode, (_, raw) in zip(("rtl", "bm", "se"), images, strict=True):
            alignment, linked = test_probes.sections((out / mode / name).read_bytes())[".roi"]
            if alignment != 65536 or linked != raw:
                raise ValueError(f"{name}: stale section dump")
        closure = same(images)
        if name in vectors:
            inputs, outputs = vectors[name]["input_sha256"], vectors[name]["output_sha256"]
        else:
            a, b, flags, single = struct.unpack("<4Q", probes[".rodata.check." + name][1])
            outputs = sha(struct.pack("<QQ", a, flags) + (b"" if single else struct.pack("<QQ", b, flags)))
            inputs = sha((out / f"{name}.body.c").read_bytes() + probes[".text.roi." + name][1])
        result[name] = {"roi_sha256": closure, "length": len(images[0][1]), "input_sha256": inputs,
                        "output_sha256": outputs, "bm": images[1][0], "se": images[2][0], "rtl": images[0][0]}
    return result


def runtime(trace: Path, base: int, length: int, mode: str) -> dict[str, object]:
    """Read a diagnostic Exec/MMU replay. Never use its timing for a record."""
    translations: dict[int, int] = {}
    touched: set[int] = set()
    stream = hashlib.sha256()
    branches = hashlib.sha256()
    count = counters = history = 0
    with trace.open() as lines:
        for line in lines:
            mapping = re.search(r"Translating: (0x[\da-f]+)->(0x[\da-f]+|0)\b", line)
            if mapping:
                va, pa = int(mapping[1], 16), int(mapping[2], 16)
                if base <= va < base + length and (
                    va % 4096 != pa % 4096 or translations.setdefault(va >> 12, pa >> 12) != pa >> 12
                ):
                    raise ValueError("inconsistent translation")
                continue
            inst = re.search(r"(0x[0-9a-f]+)\s+(?:@[^:]+)?\s*:\s*(\S+)", line)
            if not inst or "cpu" not in line:
                continue
            pc = int(inst[1], 16)
            if not base <= pc < base + length:
                if counters == 1:
                    raise ValueError("runtime closure escape")
                continue
            touched.add(pc >> 12)
            for address in re.finditer(r"\bA=(0x[\da-f]+)", line):
                addr = int(address[1], 16)
                if base <= addr < base + length:
                    touched.add(addr >> 12)
                elif counters == 1:
                    raise ValueError("external data")
            if re.search(r"\b(rdcycle|cycle)\b", line):
                counters += 1
            elif counters == 1:
                stream.update(struct.pack("<Q", pc-base))
                count += 1
            if inst[2].startswith(("b", "c.b")):
                hi = pc >> 2
                fold = (hi & 511) ^ ((hi >> 9) & 3)
                branches.update(struct.pack("<HH", pc % 65536, fold))
                history += 1
    if counters != 2 or not count or not history:
        raise ValueError("incomplete diagnostic execution")
    pages = [[page << 12, (page if mode == "bm" else translations[page]) << 12]
             for page in sorted(touched)]
    return {"seed": 1, "warmup": 1, "instruction_count": count, "pages": pages,
            "dynamic_pc_sha256": stream.hexdigest(), "branch_indices": branches.hexdigest()}


def first_counter(elf: Path, base: int, length: int) -> int:
    """Address of the counter read that opens the kernel ROI, after the warm-up."""
    data = elf.read_bytes()
    table, = struct.unpack_from("<Q", data, 32)
    size, count = struct.unpack_from("<HH", data, 54)
    for i in range(count):
        kind, _, offset, va, _, stored = struct.unpack_from("<IIQQQQ", data, table + i * size)
        if kind != 1 or not va <= base < va + stored:
            continue
        pc = base
        while pc + 4 <= min(base + length, va + stored):
            word, = struct.unpack_from("<I", data, offset + pc - va)
            if word & 0xfffff07f == 0xc0002073:  # rdcycle rd
                return pc
            pc += 4 if word & 3 == 3 else 2
    raise ValueError(f"no ROI counter in {elf}")


def traced_counter(trace: Path, base: int, length: int) -> int:
    """The same address, from the first counter read that actually retired."""
    with trace.open() as lines:
        for line in lines:
            inst = re.search(r"cpu\S*.* (0x[0-9a-f]+)\s+(?:@[^:]+)?\s*:.*\b(?:rdcycle|cycle)\b", line)
            if inst and base <= int(inst[1], 16) < base + length:
                return int(inst[1], 16)
    raise ValueError("no ROI counter in the execution log")


def pair(left: gate.Row, right: gate.Row) -> None:
    for field in ("instruction_count", "seed", "warmup", "dynamic_pc_sha256", "branch_indices"):
        if not left[field] or left[field] != right[field]:
            raise ValueError(f"runtime {field}")
    bm, se = gate.array(left["pages"]), gate.array(right["pages"])
    if not bm or len(bm) != len(se):
        raise ValueError("page coverage")
    for first, second in zip(bm, se, strict=True):
        va, pa = map(gate.integer, gate.array(first))
        other_va, other_pa = map(gate.integer, gate.array(second))
        if va != pa or va % 65536 != other_va % 65536 or pa % 65536 != other_pa % 65536:
            raise ValueError("page color")
