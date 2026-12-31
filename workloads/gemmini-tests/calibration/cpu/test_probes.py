"""Check the machine code (not assembly spelling) and drive the real C reporter.

Use the dev cross compiler, or LLVM via a locally cached Zig tool on macOS.
No simulator or measured reference is needed to establish these invariants.
"""

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from collections import Counter
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, TypedDict, cast, override

CPU = Path(__file__).resolve().parent
TSV = (CPU / "probes.tsv").read_text(encoding="utf-8")
FIELDS = ["id", "group", "C-row", "operands", "N", "metric", "gate", "rtl_locator"]
GROUPS = {"int": 15, "mem": 10, "cache": 6, "md": 26, "fp": 30, "pred": 10, "front": 10, "mixed": 3}
# mul rs1=2**48 reaches count 7 (early-out inhibited). For 1/2 the
# complemented six-bit MSB difference is zero, not a 63-bit skip.
REPORT = {"l2_hit", "l2_miss", "mul0", "mul255", "mul256", "swap0", "swap255", "swap256",
          "swap48", "swapneg", "div_pos", "div_neg", "div_two", "divu_pos", "divu_two"}

# Probe identity, not the supplied line number, selects the required signal.
# L2 rows observe the Rocket-side cached Acquire, not an L2 hit oracle.
ROCKET = "47f7b7144727f0340d511d35b9f6c7a91b2a276f"
SIGNALS = {
    "empty": "CSRs.cycle -> reg_cycle",
    "add_ind": "aluFn.FN_ADD",
    "add_dep": "ex_waddr, mem_reg_wdata",
    "l(wu?|d)_add": "if (fastLoadWord)",
    "l[bh]u?_add": "ex_reg_mem_size < 2.U",
    "ld_addr": "id_load_use :=",
    "lw_waw": "id_waddr  =/= 0.U",
    "csr_add": "mem_ctrl.csr",
    "jalr_add": "ex_ctrl.jalr",
    "rocc_add": "mem_ctrl.rocc",
    "warm_ld": "val s2_valid_hit =",
    "dirty_sd": "s2_valid_hit && s2_write",
    "cold_[ls]d|branch_refill": "!io.dmem.perf.grant",
    "overlap[012]": "s1Depends(pstore1_addr, pstore1_mask)",
    "disjoint[012]": "=== s1_vaddr(idxMSB, wordOffBits)",
    "ic(8|16|32)": "s1_tag_hit",
    "redirect_refill": "icache.io.s1_kill := s2_redirect",
    "l2_(hit|miss)": "acquire(s2_vaddr, s2_req.addr",
    "(mul|swap)(0|255|256|48|neg)": "val eOutMask",
    "mulh(u|su)?_hi": "!isHi && (mplier",
    "mulw_full": "if (fastMulW)",
    "divu?_(pos|neg|half|two)": "dividendMSB - divisorMSB",
    "divu?_zero": "val divby0",
    "shared_md": "id_ctrl.div && (!(div.io.req.ready",
    "wb_overlap": "div.io.resp.ready := !wb_wxd",
    "f(add|mul|madd)_s_(ind|dep)": "Pipe(sfma, sfma.latency",
    "f(add|mul|madd)_d_(ind|dep)": "cfg.dfmaLatency",
    "fl[wd]_use": "recode(load_wb_data",
    "to_[sd]": "c.fromint",
    "from_[sd]": "fpiu.io.out.bits.toint",
    "s_to_d": "FCVT_D_S",
    "d_to_s": "FCVT_S_D",
    "cmp_[sd]": "fpiu.io.in.valid := req_valid && (ex_ctrl.toint",
    "(min|max)_[sd]": "fpmu.io.lt",
    "div_[sd]": "divSqrt.io.inValid",
    "sqrt_[sd]": "divSqrt.io.sqrtOp",
    "btb(16|28|32|64)": "nEntries: Int = 28",
    "ras[468]": "count < nras.U",
    "pc_alias": "hi >> log2Ceil(params.nEntries)",
    "history_alias": "i.U * hist",
    "squash": "bht.updateHistory",
    "taken": "val mem_cfi_taken",
    "alternate": "val mem_direction_misprediction",
    "mispredict": "if (usingBTB) mem_wrong_npc",
    "jump": "val predictJump",
    "indirect": "Mux(mem_ctrl.jalr",
    "return_link": "target := ras.peek",
    "aligned32": "val s1_base_pc",
    "straddle|line_half": "scanInsns(0, s2_partial_insn_valid",
    "fallthrough": "mem_npc =/= ex_reg_pc",
    "fp_md": "val write_port_busy",
    "rocc_fence": "id_rocc_busy && id_ctrl.fence",
}


class Contract(TypedDict):
    probes: list[str]
    repeated_probe: dict[str, list[str] | str]


class InvalidProbe(ValueError):
    """The artifact cannot participate in the frozen probe set."""


def manifest(text: str) -> dict[str, list[str]]:
    header, *lines = text.splitlines()
    if header.split("\t") != FIELDS:
        raise InvalidProbe("header")
    result: dict[str, list[str]] = {}
    for line in lines:
        fields = line.split("\t")
        if len(fields) != len(FIELDS) or not all(fields):
            raise InvalidProbe("columns")
        name, group, row, _, n, metric, gate, locator = fields
        if name in result:
            raise InvalidProbe("duplicate id")
        if not (re.fullmatch("[a-z][a-z0-9_]*", name) and group in GROUPS
                and re.fullmatch(r"C([2-9]|1[0-467])", row)
                and re.fullmatch(r"(rocket|tile)/\w+\.scala:[1-9]\d*", locator)
                and n in ("1", "32", "64", "2048", "4096", "8192")
                and metric == ("repeated" if n == "64" else "aggregate")
                and gate == str(int(name not in REPORT))):
            raise InvalidProbe(f"invalid field: {name}")
        result[name] = fields
    if Counter(r[1] for r in result.values()) != GROUPS:
        raise InvalidProbe("coverage")
    return result


def assemble() -> bytes:
    cc = shutil.which("riscv64-unknown-elf-gcc")
    command = [cc, "-march=rv64gc"] if cc else [
        "uvx", "--offline", "--from", "ziglang==0.17.1", "python-zig", "cc",
        "-target", "riscv64-freestanding", "-mcpu=baseline_rv64+d+f+m+a+c+zicsr+zicntr", "-Wa,-L",
    ]
    with tempfile.TemporaryDirectory() as work:
        obj = Path(work) / "probes.o"
        _ = subprocess.run([*command, "-mabi=lp64d", "-c", CPU / "probes.S", "-o", obj],
                           check=True, timeout=60)
        return obj.read_bytes()


def sections(elf: bytes) -> dict[str, tuple[int, bytes]]:
    """ELF64 LE section table, including the assembler's alignment contract."""
    if elf[:6] != b"\x7fELF\x02\x01" or elf[18:20] != b"\xf3\0":
        raise InvalidProbe("not RV64")
    offset, = struct.unpack_from("<Q", elf, 40)
    size, count, strings = struct.unpack_from("<HHH", elf, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", elf, offset + i*size) for i in range(count)]
    base = headers[strings][4]
    result: dict[str, tuple[int, bytes]] = {}
    for h in headers:
        start = base + h[0]
        name = elf[start:elf.index(b"\0", start)].decode()
        if name in result:
            raise InvalidProbe(f"duplicate ELF section {name}")
        result[name] = h[8], elf[h[4]:h[4]+h[5]]
    return result


def symbols(table: dict[str, tuple[int, bytes]]) -> set[str]:
    names = table[".strtab"][1]
    result: set[str] = set()
    for start, info, _, _, value, _ in struct.iter_unpack("<IBBHQQ", table[".symtab"][1]):
        if info >> 4 == 1:
            name = names[start:names.index(b"\0", start)].decode()
            if value or name in result:
                raise InvalidProbe("symbol offset or duplicate")
            result.add(name)
    return result


# The lock is evidence from the reviewed objects, never generated by a test.
# span is the assembler label suffix (64 also denotes the sole aggregate
# span). A dash in llvm_warm_sha256 means byte-identical to GNU. LLVM uses
# ADDI instead of ADDIW for four immediate setups and omits GNU tail padding.
@lru_cache(maxsize=1)
def machine_lock() -> dict[str, dict[str, str]]:
    data = (CPU / "probes.sha256.tsv").read_bytes()
    if hashlib.sha256(data).hexdigest() != "38810a4de61fe7da83b69dfc6811ce2579665e7b553115b199008c8d4c313c2c":
        raise InvalidProbe("unreviewed machine manifest")
    header, *lines = data.decode().splitlines()
    fields = header.split("\t")
    pins: dict[str, dict[str, str]] = {}
    for line in lines:
        row = dict(zip(fields, line.split("\t"), strict=True))
        key = row["id"] + ":" + row["span"]
        if key in pins:
            raise InvalidProbe(f"duplicate byte lock: {key}")
        pins[key] = row
    return pins


def check_bytes(label: str, data: bytes | bytearray, expected: str) -> None:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise InvalidProbe(f"{label}: SHA-256 {actual} != {expected}")


def roi_symbols(table: dict[str, tuple[int, bytes]]) -> dict[str, dict[str, tuple[int, int]]]:
    """Resolve local labels inside their actual ELF section, not by byte search."""
    sections_by_index = list(table)
    strings = table[".strtab"][1]
    result: dict[str, dict[str, tuple[int, int]]] = {}
    for index, info, _, section, value, size in struct.iter_unpack("<IBBHQQ", table[".symtab"][1]):
        if not index or not 0 < section < len(sections_by_index):
            continue
        path = sections_by_index[section]
        if not path.startswith(".text.roi."):
            continue
        probe = path.removeprefix(".text.roi.")
        name = strings[index:strings.index(b"\0", index)].decode()
        if name == probe:
            if info != 0x12 or value or not size or size > len(table[path][1]):
                raise InvalidProbe(f"{name}: function bounds")
        elif match := re.fullmatch(r"\.Lwarm\d+_(64|128)", name):
            name = "warm_" + match[1]
        elif not name.startswith((probe+"_begin_", probe+"_end_")):
            continue
        labels = result.setdefault(probe, {})
        if name in labels:
            raise InvalidProbe(f"{probe}: duplicate {name}")
        labels[name] = value, size
    return result


def verify_image(table: dict[str, tuple[int, bytes]]) -> None:
    pins = machine_lock()
    labels = roi_symbols(table)
    rows = manifest(TSV)
    if labels.keys() != rows.keys():
        raise InvalidProbe("ROI symbol coverage")
    identical: dict[bytes, set[str]] = {}
    seen: set[str] = set()
    gnu = ".rela.text.roi.empty" in table
    for name, spec in rows.items():
        code = table[".text.roi."+name][1]
        offsets = labels[name]
        size = offsets[name][1]
        suffixes = ("64", "128") if spec[5] == "repeated" else ("64",)
        if len(offsets) != 1 + 3*len(suffixes) or offsets["warm_64"][0] != 16:
            raise InvalidProbe(f"{name}: unexpected ROI symbols")
        for suffix in suffixes:
            key = name + ":" + suffix
            pin = pins[key]
            seen.add(key)
            # .Lwarm follows the single 4-byte training-count initializer.
            # The first warm region also includes the function prologue.
            warm = 0 if suffix == "64" else offsets["warm_128"][0]-4
            begin = offsets[name+"_begin_"+suffix][0]
            end = offsets[name+"_end_"+suffix][0]
            finish = size if suffix == suffixes[-1] else offsets["warm_128"][0]-4
            bounds = ("warm_begin", "body_begin", "body_end", "consumer_end")
            if (pin["gate"] != spec[6] or not 0 <= warm < begin-4 <= end < finish-4 <= size
                    or (warm, begin, end, finish) != tuple(int(pin[k]) for k in bounds)):
                raise InvalidProbe(f"{key}: gate or bounds")
            body = code[begin:end]
            identical.setdefault(body, set()).add(key)
            warm_hash = pin["llvm_warm_sha256"]
            if gnu or warm_hash == "-":
                warm_hash = pin["warm_sha256"]
            check_bytes(key+" warm", code[warm:begin-4], warm_hash)
            check_bytes(key+" start", code[begin-4:begin], pin["start_sha256"])
            check_bytes(key+" body", body, pin["body_sha256"])
            check_bytes(key+" stop", code[end:end+4], pin["stop_sha256"])
            check_bytes(key+" consumer", code[end+4:finish], pin["consumer_sha256"])
            check_bytes(key+" check", table[".rodata.check."+name][1], pin["check_sha256"])
            check_bytes(key+" padding", code[size:], pin["gnu_padding_sha256"] if gnu else hashlib.sha256().hexdigest())
    if pins.keys() != seen:
        raise InvalidProbe("machine manifest coverage")
    # Compare bytes across *all* spans and gates, not just same-size pairs.
    # Deliberate aliases (operand sweeps, priming, shared calls and loops)
    # must enumerate every peer symmetrically, with no obsolete exceptions.
    for peers in identical.values():
        for key in peers:
            if pins[key]["shared_with"] != (",".join(sorted(peers - {key})) or "-"):
                raise InvalidProbe(f"{key}: undeclared or stale body alias")


def bodies(code: bytes) -> list[bytes]:
    spans: list[bytes] = []
    for match in re.finditer(b"\x73\x27\x00\xc0", code):
        start = match.end()
        if start % 64:
            raise InvalidProbe("alignment")
        stop = code.index(b"\xf3\x27\x00\xc0", start)
        spans.append(code[start:stop])
    return spans


def jal_target(pc: int, word: int) -> int:
    """J-immediate in bytes, relative to this instruction."""
    return (pc - ((word >> 31) << 20) + (word & 0xff000)
            + ((word >> 9) & 0x800) + ((word >> 20) & 0x7fe))


def check_reverse(code: bytes) -> None:
    """Replay the correct-path BHT writes, including the training helper."""
    words = [w for w, in struct.iter_unpack("<I", code)]
    start = words.index(0xc0002773) + 1
    end = words.index(0xc00027f3)
    seed = words.index(0x00528463)
    if (words[seed:seed+17] != [0x00528463, 0xc0001073]*8 + [0x000f0067]
            or words[seed+17] & 0xfff != 0xf6f
            or jal_target(4*(seed+17), words[seed+17]) != 4*seed):
        raise InvalidProbe("eight taken seed and return")
    sites = range(start, end, 4)
    if len(sites) != 32 or len(words) > 512:
        raise InvalidProbe("BHT packet layout")
    for q in sites:
        branch, decrement, call, increment = words[q:q+4]
        if ((branch, decrement, call & 0xfff, increment) != (0x88663, 0xfff38393, 0xf6f, 0x138393)
                or jal_target(4*q+8, call) != 4*seed):
            raise InvalidProbe("reverse training path")
    # Section alignment makes the two high address fold bits a common XOR.
    # Other conditional writes cannot alias a site, regardless of history.
    if any(q not in sites and (q-start) % 4 == 0 and w & 127 == 99 for q, w in enumerate(words)):
        raise InvalidProbe("history seed aliases a test site")
    trained: set[int] = set()
    for warm in (True, False):
        history = 0xff
        for q in sites:
            index = q ^ (((221 * history >> 5) & 7) << 6)
            if warm:
                trained.add(index)
                history = 0xff  # fall-through calls the verified seed above
            else:
                if index not in trained:
                    raise InvalidProbe("untrained or reused BHT slot")
                trained.remove(index)
                history = (history >> 1) | 0x80


def check_ras(code: bytes, start: int, depth: int) -> None:
    """Follow each call to the same tree. Only calls occur between counters."""
    pc = jal_target(start, struct.unpack_from("<I", code, start)[0])
    if not 0 <= pc < start:
        raise InvalidProbe("RAS target")
    tree, pattern = ras_operands(code, start, depth)
    check_registers(tree, pattern)
    links: set[int] = set()
    for _ in range(depth-1):
        save, call, restore, ret = struct.unpack_from("<4I", code, pc)
        reg = (save >> 7) & 31
        if (reg in links or reg not in (5, 6, 28, 29, 30, 31, 12)
                or save != 0x8013 | reg << 7 or restore != 0x93 | reg << 15
                or call != 0x00c000ef or ret != 0x8067):
            raise InvalidProbe("RAS link preservation")
        links.add(reg)
        pc += 16
    if struct.unpack_from("<2I", code, pc) != (0x138393, 0x8067):
        raise InvalidProbe("RAS leaf count/return")


def check_result(name: str, code: bytes) -> None:
    """Check post-counter consumers, including the result and fflags stores."""
    finish = {
        "ld_addr": [0x40b383b3],  # normalize pointer relative to hot
        "dirty_sd": [0x0105b383],  # reload the stored doubleword
        "cold_sd": [0xfc060613, 0x63e03, 0x006e4e33, 0x01c383b3]*32,
    }.get(name, [])
    if name.startswith(("fadd_", "fmul_", "fmadd_", "flw_", "fld_")):
        finish = [0xe00183d3 if "_s_" in name or name == "flw_use" else 0xe20183d3]
    # frflags t6; sd a4,a5,t2,t6 at successive eight-byte offsets of a3.
    tail = finish + [0x102ff3, 0x00e6b023, 0x00f6b423, 0x0076b823, 0x01f6bc23]
    for stop in re.finditer(b"\xf3\x27\x00\xc0", code):
        if code[stop.start()+16:][:4*len(tail)] != struct.pack(f"<{len(tail)}I", *tail):
            raise InvalidProbe("missing result consumer")


LOAD_WIDTH = {"lb_add": 0, "lh_add": 1, "lw_add": 2, "ld_add": 3,
              "lbu_add": 4, "lhu_add": 5, "lwu_add": 6}


X = ("zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
     *(f"a{i}" for i in range(8)), *(f"s{i}" for i in range(2, 12)), "t3", "t4", "t5", "t6")
F = tuple(f"f{i}" for i in range(32))
SOURCE_BITS = (15, 20, 27)


@lru_cache(maxsize=4096)
def operands(word: int) -> tuple[str, ...]:
    """RV64GC subset used here: destination (or '-') followed by real reads.

    Keep f0 distinct from x0. In particular rs2 can be a conversion format,
    an immediate, or a true register; only fused operations read rs3.
    """
    rd = (word >> 7) & 31
    a, b, c = ((word >> shift) & 31 for shift in SOURCE_BITS)
    match word & 127:
        case 0x03 | 0x13 | 0x67:
            return X[rd], X[a]
        case 0x07:
            return F[rd], X[a]
        case 0x23 | 0x63:
            return "-", X[a], X[b]
        case 0x33 | 0x3b:
            return X[rd], X[a], X[b]
        case 0x7b if (word >> 12) & 7 == 7:  # custom3 xd/xs1/xs2
            return X[rd], X[a], X[b]
        case 0x17 | 0x6f:
            return (X[rd],)
        case 0x73 if (word >> 12) & 7 in (1, 2):
            return X[rd], X[a]
        case 0x43:
            return F[rd], F[a], F[b], F[c]
        case 0x53:
            match word >> 27:
                case 0 | 2 | 3 | 5:  # add, multiply, divide, min/max
                    return F[rd], F[a], F[b]
                case 8 | 11:  # convert between formats, square root
                    return F[rd], F[a]
                case 20:  # compare
                    return X[rd], F[a], F[b]
                case 24 | 28:  # convert or move to integer
                    return X[rd], F[a]
                case 26:  # convert from integer
                    return F[rd], X[a]
                case _:
                    raise InvalidProbe(f"unknown FP operand format {word:#010x}")
        case 0x0f:  # fence
            return ("-",)
        case 0 if word == 0:
            return ("pad",)
        case 1 if word == 1:
            return ("c.nop",)
        case _:
            raise InvalidProbe(f"unknown operand format {word:#010x}")


def instruction_words(body: bytes) -> Iterator[tuple[int, int]]:
    """Keep byte positions even when a 32-bit ADDI straddles a packet."""
    offset = 0
    while offset < len(body):
        half, = struct.unpack_from("<H", body, offset)
        if half == 1:
            yield offset, half
            offset += 2
        else:
            word, = struct.unpack_from("<I", body, offset)
            yield offset, word
            offset += 4


def alternate_opcode(word: int) -> int:
    """Another legal instruction of the same format in the frozen RV64GC subset.

    JAL is the only standard J-format opcode. Exercise both a J-format
    retarget (below) and the other 32-bit unconditional transfer, JALR.
    Mutants are disassembly inputs only, never guest programs.
    """
    op, funct3, funct7 = word & 127, (word >> 12) & 7, word >> 25
    match op:
        case 1 if word == 1:
            return 0x4501  # C.NOP -> C.LI a0,0 (CI)
        case 0x03:
            return word ^ (0x4000 if funct3 in (0, 1, 4, 5, 6) else 0x1000)
        case 0x07 | 0x23 | 0x63:
            return word ^ 0x1000  # FLW/D, SD/W, BEQ/NE
        case 0x13:
            return word ^ (0x4000 if funct3 != 1 else 0x1000)  # ADDI/XORI, SLLI -> ADDI
        case 0x17 | 0x37:
            return word ^ 0x20  # AUIPC/LUI
        case 0x1b:
            return word ^ 8  # ADDIW -> ADDI
        case 0x33 if funct7 == 1:
            return word ^ 0x1000  # MUL/H, MULHSU/HU, DIV/U
        case 0x33:
            return word ^ (0x40000000 if funct3 == 0 else 0x2000)  # ADD/SUB, XOR -> OR
        case 0x3b:
            return word ^ 0x4000  # MULW -> DIVW
        case 0x43:
            return word ^ 4  # FMADD -> FMSUB
        case 0x53:
            match funct7 >> 2:  # upper five bits select the operation, low two the format
                case 0 | 2 | 3:  # FADD -> FSUB, FMUL -> FADD, FDIV -> FMUL
                    return word ^ (0x10000000 if funct7 >> 2 == 2 else 0x08000000)
                case 4 | 5 | 20 | 28:  # FSGNJ/N, MIN/MAX, FLT/LE, FMV -> FCLASS
                    return word ^ 0x1000
                case 8 | 11:  # FCVT.S.D/D.S or FSQRT -> FADD of matching format
                    return word & ~(0x3f << 26)
                case 24 | 26:
                    return word ^ (1 << 20)  # FCVT W -> WU
                case _:
                    raise InvalidProbe(f"no FP opcode control for {word:#010x}")
        case 0x67:
            return (word & ~127) | 0x13  # JALR -> ADDI
        case 0x6f:
            return (word & 0xf80) | 0x67  # JAL -> JALR rd,0(zero)
        case 0x73:
            return word ^ (0x3000 if funct3 == 1 else 0x1000)  # CSRRW -> CSRRS -> CSRRC
        case 0x7b:
            return (word & 0x01ffff80) | 0x33  # custom3 R -> AND
        case 0x0f:
            return 0x100f  # FENCE -> FENCE.I
        case _:
            raise InvalidProbe(f"no opcode control for {word:#010x}")


def sweep_opcodes(data: bytes, label: str, digest: str) -> Counter[str]:
    """One substitution per position; hash the complete bounded region each time."""
    counts: Counter[str] = Counter()
    trial = bytearray(data)
    for offset, word in instruction_words(data):
        width = 2 if word == 1 else 4
        end = offset + width
        original = word.to_bytes(width, "little")
        trial[offset:end] = original
        check_bytes(label, trial, digest)
        counts["noop"] += 1
        if word == 0:
            # Skipped .space is part of the hash, but is not an instruction.
            swaps = [("padding", 0x13)]
        elif word & 127 == 0x6f:
            swaps = [("jalr", alternate_opcode(word)), ("retarget", word ^ (1 << 22))]
        else:
            swaps = [("same_format", alternate_opcode(word))]
        for kind, replacement in swaps:
            if replacement == word:
                raise AssertionError(f"{label} +{offset:#x}: inert opcode swap")
            trial[offset:end] = replacement.to_bytes(width, "little")
            try:
                check_bytes(label, trial, digest)
            except InvalidProbe:
                counts[kind] += 1
            else:
                raise AssertionError(f"{label} +{offset:#x}: accepted {word:#x} -> {replacement:#x}")
        trial[offset:end] = original
    return counts


def register_pattern(name: str, n: int) -> list[str]:
    """Independent register contract in instruction order: rd rs1 [rs2 [rs3]].

    Include live-ins, not just required bypasses. Pinning every write and
    every read also forbids extra links, even across iterations or WAWs.
    """
    inc, nop, branch = "t2 t2", "zero zero", "- zero zero"
    advance = ["a6 a6", "- a6 zero"]
    history = [branch]*8 + [nop]
    if name in LOAD_WIDTH:
        return ["t3 a1", "t2 t3 t1"]*n
    if name.startswith(("overlap", "disjoint")):
        gap = ["t3 t0 t1", "t4 t0 t1"][:int(name[-1])]
        return ["- a1 t1", *gap, "t2 a1"]*n
    if name.startswith(("fadd_", "fmul_", "fmadd_")):
        tail = " f1 f1" if name.startswith("fmadd_") else " f1"
        if name.endswith("_dep"):
            return ["f3 f3"+tail]*n
        return [f"f{d} f0{tail}" for d in (4, 5, 6, 7, 28, 29, 30, 3)]*(n//8)
    if name.startswith(("mul", "swap", "divu_")) or name.startswith("div_") and name not in ("div_s", "div_d"):
        return ["t3 t0 t1", "t2 t3 zero"]*n
    if name.startswith(("min_", "max_")):
        return ["f3 f0 f1", "t2 f3"]*n
    if name.startswith("cmp_"):
        return ["t3 f1 f0", "t2 t3 t1"]*n
    if name.startswith("from_"):
        return ["t3 f0", "t2 t3 t1"]*n
    if name.startswith("to_"):
        return ["f3 t3", "t2 f3"]*n
    if name.startswith("btb"):
        return ["zero", nop, inc]*(int(name[3:])-1) + advance
    if name.startswith("ras") or name == "return_link":
        return ["ra"]*n  # shared callee checked separately
    if name == "pc_alias":
        # Skip to the next 8 KiB boundary; 513 packets between aliases.
        pad = (8192 - (192 if n == 64 else 2304))//4 - 1
        return (["zero"] + [nop]*pad + [branch, nop, *history, "zero"]
                + ["pad"]*501 + [branch, inc, *advance, *history, "zero"])
    if name == "redirect_refill":
        return ["- a7 zero", "zero"] + [nop]*14 + ([nop]*14 + [inc, "zero"] + ["pad"]*16)*n
    if name == "warm_ld":
        return ["t3 a1", "t4 a1", "t5 a1", "t2 a1"]*(n//4)
    if name in ("straddle", "line_half"):
        pad_words = [nop]*15 if name == "line_half" else []
        return [*pad_words, "c.nop", inc, "c.nop", *pad_words]*n
    loops = {
        "taken": ["- t0 t0", nop],
        "alternate": ["t3 t3", "- t3 zero"],
        "squash": ["t3 t3", "- t3 zero", "- t3 zero", nop],
        "history_alias": ["t3 t3", *([branch]*7), "- t3 zero", nop, "- t3 zero"],
    }
    if name in loops:
        return [*loops[name], inc, *advance]
    groups = {
        "empty": [],
        "add_ind": ["t2 t0 t1"],
        "add_dep": ["t2 t2 t1"],
        "ld_addr": [inc],
        "lw_waw": ["t2 a1", "t2 t0 t1"],
        "csr_add": ["t3 zero", "t2 t3 t1"],
        "jalr_add": ["t3", "t4 t3", nop, "t2 t4 t3", inc],
        "rocc_add": ["t3 zero zero", "t2 t3 t1"],
        "rocc_fence": ["t3 zero zero", "-", "t2 t3 t1"],
        "shared_md": ["t3 t0 t1", "t4 t0 t1", "t2 t3 t4"],
        "wb_overlap": ["t3 t0 t1", *(["t4 t4"]*8), "t2 t3 t4", "t4 zero"],
        "fp_md": ["t3 t0 t1", "f3 f0 f1", "t4 f3", "t2 t3 t4"],
        "dirty_sd": ["- a1 t1"],
        "cold_ld": ["t3 a2", "t4 a1", "t2 t2 t4", "t2 t2 t3", "a2 a2"],
        "cold_sd": ["- a2 t1", "t4 a1", "t2 t2 t4", "a2 a2"],
        "l2_hit": ["t3 a2", "a2 a2", "t2 t2 t3"],
        "l2_miss": ["t3 a2", "a2 a2", "t2 t2 t3"],
        "branch_refill": ["t3 a2", "- t0 t0", nop, "t2 t2 t3", "a2 a2"],
        "flw_use": ["f3 a1", "f3 f3 f1"],
        "fld_use": ["f3 a1", "f3 f3 f1"],
        "s_to_d": ["f3 f0", "t2 f3"],
        "d_to_s": ["f3 f0", "t2 f3"],
        "div_s": ["f3 f0 f2", "t2 f3"],
        "div_d": ["f3 f0 f2", "t2 f3"],
        "sqrt_s": ["f3 f2", "t2 f3"],
        "sqrt_d": ["f3 f2", "t2 f3"],
        "ic8": [inc], "ic16": [inc], "ic32": [inc],
        "mispredict": ["- a7 zero", inc, "t5", inc],
        "aligned32": [nop, inc],
        "jump": ["zero", nop, inc],
        "indirect": ["t3", "zero t3", nop, inc],
        "fallthrough": ["- t0 t0", inc],
    }
    return groups[name]*n


def check_registers(body: bytes, pattern: list[str]) -> None:
    for (offset, word), expected in zip(instruction_words(body), pattern, strict=True):
        actual = " ".join(operands(word))
        if actual != expected:
            raise InvalidProbe(f"RAW producer/consumer at +{offset:#x}: {actual}, expected {expected}")


def ras_operands(code: bytes, start: int, depth: int) -> tuple[bytes, list[str]]:
    """The unrolled JAL sites share one tree before each start counter."""
    pc = jal_target(start, struct.unpack_from("<I", code, start)[0])
    pattern: list[str] = []
    for link in ("t0", "t1", "t3", "t4", "t5", "t6", "a2")[:depth-1]:
        pattern.extend((f"{link} ra", "ra", f"ra {link}", "zero ra"))
    pattern.extend(("t2 t2", "zero ra"))
    return code[pc:pc+4*len(pattern)], pattern


def sweep_sources(body: bytes, pattern: list[str], validate: Callable[[bytes], None]) -> Counter[str]:
    """Change one source at a time in actual object bytes.

    Use the declared register file and operand count to generate mutations,
    not the decoder under test. A read of an earlier destination is changed
    to a live-in; otherwise use the most recent write in that register file.
    With no such write (e.g. first input), test a different live-in instead.
    """
    counts: Counter[str] = Counter()
    writers: dict[str, int] = {}
    classes: dict[tuple[str, int, int], list[tuple[int, bytes, bytes]]] = {}
    sites = list(instruction_words(body))
    for i, ((offset, word), signature) in enumerate(zip(sites, pattern, strict=True)):
        dst, *reads = signature.split()
        position = "first" if i == 0 else "last" if i == len(sites)-1 else "interior"
        for slot, source in enumerate(reads):
            bank = F if source.startswith("f") else X
            original = bank.index(source)
            if source in writers:
                kind = "break"
                replacement = next(r for r in bank if r not in writers)
            elif any(r in writers for r in bank):
                kind = "create"
                replacement = max((r for r in bank if r in writers), key=writers.__getitem__)
            else:
                kind = "live_in"
                replacement = bank[original ^ 1]
            shift = SOURCE_BITS[slot]
            mask = 31 << shift
            unchanged = struct.pack("<I", (word & ~mask) | (original << shift))
            changed = struct.pack("<I", (word & ~mask) | (bank.index(replacement) << shift))
            if unchanged != body[offset:offset+4] or changed == unchanged:
                raise AssertionError(f"invalid source rewrite at {offset}")
            classes.setdefault((signature, word & 127, slot), []).append((offset, unchanged, changed))
            # This is the same per-instruction predicate as the full pass.
            # Isolate each changed word so no other error can reject it.
            check_registers(unchanged, [signature])
            counts["noop"] += 1
            try:
                check_registers(changed, [signature])
            except InvalidProbe as exc:
                if "RAW producer/consumer" not in str(exc):
                    raise
            else:
                raise AssertionError(f"+{offset:#x} rs{slot+1}: accepted {source}->{replacement}")
            counts[kind] += 1
            counts[position] += 1
            counts[f"rs{slot+1}"] += 1
        if dst not in ("-", "pad", "zero", "c.nop"):
            writers[dst] = i
    # Also route first/interior/last occurrences of each operand role
    # through the complete machine-contract path. A missing call to the
    # decoder must fail this test even if the decoder itself is correct.
    for cases in classes.values():
        for index in sorted({0, len(cases)//2, len(cases)-1}):
            offset, original, mutation = cases[index]
            validate(body[:offset] + original + body[offset+4:])
            try:
                validate(body[:offset] + mutation + body[offset+4:])
            except InvalidProbe:
                counts["full_span"] += 1
            else:
                raise AssertionError(f"full span accepted mutation at +{offset:#x}")
    return counts


def check_raw(name: str, words: list[int], n: int) -> None:
    """Check every RAW edge, independently of the opcode/operand checks.

    Edges are (writer index, reader index, source bit offset) within a
    repeated group. A reader one group ahead denotes a carried dependency.
    WAW, independent writers and store/load aliasing are not register RAW.
    """
    rs1, rs2 = 15, 20
    edges: tuple[tuple[int, int, int], ...]
    if name == "ld_addr" or name.endswith("_dep"):
        width, edges = 1, ((0, 1, rs1),)
    elif name in LOAD_WIDTH or name in ("csr_add", "rocc_add", "flw_use", "fld_use") or (
        name.startswith(("mul", "swap", "div", "sqrt_", "min_", "max_", "to_", "from_",
                         "cmp_", "s_to_", "d_to_"))
    ):
        width, edges = 2, ((0, 1, rs1),)
    elif name == "jalr_add":
        width, edges = 5, ((0, 1, rs1), (1, 3, rs1), (0, 3, rs2), (3, 4, rs1))
    elif name == "indirect":
        width, edges = 4, ((0, 1, rs1),)
    elif name == "rocc_fence":
        width, edges = 3, ((0, 2, rs1),)
    elif name == "shared_md":
        width, edges = 3, ((0, 2, rs1), (1, 2, rs2))
    elif name == "wb_overlap":
        width = 11
        edges = ((0, 9, rs1), (8, 9, rs2), *((i, i+1, rs1) for i in range(1, 8)))
    elif name == "fp_md":
        width, edges = 4, ((0, 3, rs1), (1, 2, rs1), (2, 3, rs2))
    elif name == "cold_ld":
        width, edges = 5, ((1, 2, rs2), (0, 3, rs2), (2, 3, rs1), (3, 7, rs1), (4, 5, rs1))
    elif name == "cold_sd":
        width, edges = 4, ((1, 2, rs2), (2, 6, rs1), (3, 4, rs1))
    elif name in ("l2_hit", "l2_miss"):
        width, edges = 3, ((0, 2, rs2), (1, 3, rs1), (2, 5, rs1))
    elif name == "branch_refill":
        width, edges = 5, ((0, 3, rs2), (3, 8, rs1), (4, 5, rs1))
    else:
        return
    if len(words) != width*n:
        raise InvalidProbe(f"{name}: missing producer/consumer group")
    for writer, reader, shift in edges:
        for i in range(n - reader//width):
            base = i*width
            rd = (words[base+writer] >> 7) & 31
            rs = (words[base+reader] >> shift) & 31
            if rd != rs:
                source = "rs1" if shift == rs1 else "rs2"
                raise InvalidProbe(f"{name} group {i}: RAW consumer mismatch rd={rd} {source}={rs}")


def check_sequence(name: str, body: bytes, n: int) -> None:
    key = f"{name}:{128 if n == 128 else 64}"
    if name in ("straddle", "line_half"):
        pad = b"\x13\0\0\0" * (15 if name == "line_half" else 0)
        if body != (pad + b"\x01\0\x93\x83\x13\0\x01\0" + pad) * n:
            raise InvalidProbe("RVC boundary")
        check_registers(body, register_pattern(name, n))
        check_bytes(key+" body", body, machine_lock()[key]["body_sha256"])
        return
    if len(body) % 4 or any(x and x & 3 != 3 for x in body[::4]):
        raise InvalidProbe("unexpected RVC")
    words = [w for w, in struct.iter_unpack("<I", body)]
    ops = Counter(w & 127 for w in words)
    if name in LOAD_WIDTH:
        if len(words) != 2*n or words[1::2] != [0x006E03B3]*n:
            raise InvalidProbe("missing load consumer")
        # The producer must be the declared signed/unsigned load at 0(a1).
        # Leave rd to the dataflow check, not a constant-register assumption.
        load = (11 << 15) | (LOAD_WIDTH[name] << 12) | 3
        if any(word & ~(31 << 7) != load for word in words[::2]):
            raise InvalidProbe("wrong load width or address")
    check_raw(name, words, n)
    check_registers(body, register_pattern(name, n))
    if name.startswith("btb") and ops[0x6f] + ops[0x63] != int(name[3:]):
        raise InvalidProbe("BTB sites")
    if name.startswith("ras") or name == "return_link":
        targets = {jal_target(4*i, word) for i, word in enumerate(words)}
        if len(words) != n or len(targets) != 1 or any(w & 0xfff != 0xef for w in words):
            raise InvalidProbe("RAS escape inside counters")
    if name.startswith("ic") and len(words) != n:
        raise InvalidProbe("I-cache footprint")
    if name in ("warm_ld", "dirty_sd") and ops[3 if name == "warm_ld" else 35] != n:
        raise InvalidProbe("hit stream")
    if name.startswith(("overlap", "disjoint")) and len(words) != n*(2 + int(name[-1])):
        raise InvalidProbe("store/load gap")
    if (name.startswith(("mul", "swap", "div")) and not name.endswith(("_s", "_d"))
            and sum((w >> 25 == 1) and (w & 127 in (51, 59)) for w in words) != n):
        raise InvalidProbe("MulDiv count")
    if (name.startswith(("fadd_", "fmul_", "fmadd_"))
            and (len(words) != n or ops[67 if name.startswith("fmadd") else 83] != n)):
        raise InvalidProbe("FP body")
    if name.startswith("rocc") and (ops[123] != n or ops[15] != n*(name == "rocc_fence")):
        raise InvalidProbe("RoCC/fence")
    if name.startswith("add_") and words != [0x006383B3 if name == "add_dep" else 0x006283B3]*n:
        raise InvalidProbe("ADD chain")
    check_consumers(name, words, n)
    check_bytes(key+" body", body, machine_lock()[key]["body_sha256"])


def check_consumers(name: str, words: list[int], n: int) -> None:
    """Validate producer destinations and consumer sources at every site.

    t2 (x7) is the result slot. t3/t4 (x28/x29) carry intermediate
    integers, ft3 carries floating results. WAW is deliberately not RAW.
    """
    add = 0x006e03b3  # add t2,t3,t1
    merge = 0x01de03b3  # add t2,t3,t4
    inc = 0x00138393  # addi t2,t2,1
    next_line = 0x04060613
    stream = 0x00063e03  # ld t3,0(a2)
    collect = 0x01c383b3  # add t2,t2,t3
    hit = [0x0005be83, 0x01d383b3]  # ld t4,0(a1); add t2,t2,t4
    sequences = {
        "empty": [],
        "ld_addr": [0x0083b383],
        "lw_waw": [0x0005a383, 0x006283b3],
        "csr_add": [0x00302e73, add],
        "jalr_add": [0xe17, 0x00ce0ee7, 0xc0001073, 0x41ce83b3, 0xffc38393],
        "rocc_add": [0xfc007e7b, add],
        "rocc_fence": [0xfc007e7b, 0x0ff0000f, add],
        "shared_md": [0x02629e33, 0x0262deb3, merge],
        "wb_overlap": [0x02629e33, *([0x001e8e93]*8), merge, 0xe93],
        "fp_md": [0x02629e33, 0x001071d3, 0xc001fed3, merge],
        "dirty_sd": [0x0065b823],
        "cold_ld": [stream, *hit, collect, next_line],
        "cold_sd": [0x00663023, *hit, next_line],
        "l2_hit": [stream, next_line, collect],
        "l2_miss": [stream, next_line, collect],
        "branch_refill": [stream, 0x00528463, 0xc0001073, collect, next_line],
        "flw_use": [0x0205a187, 0x0011f1d3],
        "fld_use": [0x0285b187, 0x0211f1d3],
        "aligned32": [0x13, inc],
        "jump": [0x0080006f, 0xc0001073, inc],
        "indirect": [0xe17, 0x00ce0067, 0xc0001073, inc],
        "fallthrough": [0x00528263, inc],
    }
    expected = sequences.get(name)
    if name.startswith(("overlap", "disjoint")):
        gap = [0x00628e33, 0x00628eb3][:int(name[-1])]
        offset = 16 if name.startswith("overlap") else 24
        expected = [0x0065b823, *gap, offset << 20 | 0x5b383]
    if expected is not None and words != expected*n:
        raise InvalidProbe(f"{name}: producer/consumer sequence")
    # Mask only funct3: every MulDiv result goes to t3 from t0,t1 and
    # must immediately feed add t2,t3,x0, including word-width operations.
    if (name.startswith(("mul", "swap", "div")) and not name.endswith(("_s", "_d"))
            and (len(words) != 2*n or words[1::2] != [0x000e03b3]*n
                 or any(w & ~0x7000 not in (0x02628e33, 0x02628e3b) for w in words[::2]))):
        raise InvalidProbe("MulDiv consumer")
    if name.startswith(("cmp_", "from_")) and (
            words[1::2] != [add]*n or any(w & 0xfff != 0xe53 for w in words[::2])):
        raise InvalidProbe("FP integer consumer")
    if name.startswith(("min_", "max_", "to_", "sqrt_", "s_to_", "d_to_")) or name in ("div_s", "div_d"):
        move = 0xe00183d3 if name.endswith("_s") else 0xe20183d3
        if words[1::2] != [move]*n or any(w & 0xfff != 0x1d3 for w in words[::2]):
            raise InvalidProbe("FP move consumer")
    if name.startswith(("fadd_", "fmul_", "fmadd_")):
        dep = name.endswith("_dep")
        dest = [3]*n if dep else [4, 5, 6, 7, 28, 29, 30, 3]*(n//8)
        if ([(w >> 7) & 31 for w in words] != dest
                or any((w >> 15) & 31 != (3 if dep else 0) for w in words)):
            raise InvalidProbe("FP dependency")
    if name == "warm_ld" and words != [0x5be03, 0x5be83, 0x5bf03, 0x5b383]*(n//4):
        raise InvalidProbe("independent LD writers")
    if name.startswith("ic") and words != [inc]*n:
        raise InvalidProbe("footprint accumulator")
    if name in ("history_alias", "alternate", "squash", "taken"):
        toggle = 0x001e4e13
        front = {
            "history_alias": [toggle, *([0x1263]*7), 0xe1463, 0x13, 0xe0463],
            "alternate": [toggle, 0xe0463],
            "squash": [toggle, 0xe0863, 0xe1463, 0xc0001073],
            "taken": [0x528463, 0xc0001073],
        }
        if words[:-1] != [*front[name], inc, 0xfff80813] or words[-1] & 0x1fff07f != 0x81063:
            raise InvalidProbe("branch history or result")
    if name.startswith("btb") and words[:-2] != [0x80006f, 0xc0001073, inc]*(int(name[3:])-1):
        raise InvalidProbe("BTB result")
    if name in ("pc_alias", "redirect_refill") and words.count(inc) != (1 if name == "pc_alias" else n):
        raise InvalidProbe("redirect result")


class ProbeMap(unittest.TestCase):
    table: ClassVar[dict[str, tuple[int, bytes]]]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        cls.table = sections(assemble())

    def test_contract(self) -> None:
        root = os.environ.get("E")
        if root:
            raw = (Path(root) / "inputs/contract-v1.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),
                             "8da783f311db9153abefde3d449c0b6564603b308d6523472c30b2f7ff143901")
            spec = cast(Contract, json.loads(raw))
            self.assertEqual(spec["probes"], FIELDS)
            self.assertEqual(spec["repeated_probe"]["stdout_once_each"], [
                "RAW <id> 64 <counter_start_64> <counter_stop_64> <cycles_64>",
                "RAW <id> 128 <counter_start_128> <counter_stop_128> <cycles_128>",
                "CALIB <id> <D>", "CHECK <id> <digest>",
            ])
        rows = manifest(TSV)
        self.assertEqual({r[2] for r in rows.values()}, {f"C{i}" for i in range(2, 15)} | {"C16", "C17"})
        self.assertEqual({r[0] for r in rows.values() if r[6] == "0"}, REPORT)
        self.assertEqual(symbols(self.table), set(rows) | {k+"_check" for k in rows})

    def test_pinned_rtl_signals(self) -> None:
        # RC denotes src/main/scala, or use the public checkout from task 2.
        root = (Path(os.environ["RC"]) if "RC" in os.environ else
                Path(os.environ["E"]) / "rtl/chipyard/generators/rocket-chip/src/main/scala")
        git = ["git", "-C", str(root.parents[2])]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, timeout=10)
        self.assertEqual(head.strip(), ROCKET)
        sources: dict[str, list[str]] = {}
        for name, row in manifest(TSV).items():
            with self.subTest(probe=name, locator=row[-1]):
                path, number = row[-1].split(":")
                if path not in sources:
                    pinned = subprocess.check_output([*git, "show", f"{ROCKET}:src/main/scala/{path}"],
                                                     timeout=10)
                    self.assertEqual((root / path).read_bytes(), pinned)
                    sources[path] = pinned.decode().splitlines()
                line = sources[path][int(number)-1].partition("//")[0].strip()
                self.assertTrue(line)
                token, = (v for pattern, v in SIGNALS.items() if re.fullmatch(pattern, name))
                self.assertIn(token, line)

    def test_machine_contract(self) -> None:
        for name, row in manifest(TSV).items():
            with self.subTest(probe=name):
                align, code = self.table[".text.roi."+name]
                self.assertGreaterEqual(align, 64)
                spec = struct.unpack("<4Q", self.table[".rodata.check."+name][1])
                sizes = [64, 128] if row[5] == "repeated" else [int(row[4])]
                self.assertEqual(spec[3], int(len(sizes) == 1))
                check_result(name, code)
                if name == "mispredict":
                    self.assertGreaterEqual(align, 2048)
                    check_reverse(code)
                if name.startswith("ras") or name == "return_link":
                    depth = int(name[3:]) if name.startswith("ras") else 1
                    for start in re.finditer(b"\x73\x27\x00\xc0", code):
                        check_ras(code, start.end(), depth)
                for span, n in zip(bodies(code), sizes, strict=True):
                    check_sequence(name, span, n)
        verify_image(self.table)

    def test_opcode_identity(self) -> None:
        for name, mask, stride in (("divu_neg", 0x1000, 8), ("fmul_d_ind", 0x10000000, 4)):
            section = ".text.roi."+name
            align, code = self.table[section]
            changed = bytearray(code)
            for n in (64, 128):
                row = machine_lock()[f"{name}:{n}"]
                first, last = int(row["body_begin"]), int(row["body_end"])
                count = n if stride == 8 else n-1
                for pc in range(first, first + stride*count, stride):
                    word, = struct.unpack_from("<I", code, pc)
                    struct.pack_into("<I", changed, pc, word ^ mask)
                with self.assertRaisesRegex(InvalidProbe, "body: SHA-256"):
                    check_sequence(name, bytes(changed[first:last]), n)
            if name == "divu_neg":
                self.assertEqual(bodies(bytes(changed)), bodies(self.table[".text.roi.div_neg"][1]))
            with self.assertRaisesRegex(InvalidProbe, f"{name}:64 body: SHA-256"):
                verify_image({**self.table, section: (align, bytes(changed))})

    def test_opcode_sweep(self) -> None:
        verify_image(self.table)
        totals: dict[str, Counter[str]] = {"body": Counter(), "outside": Counter()}
        gnu = ".rela.text.roi.empty" in self.table
        for key, pin in machine_lock().items():
            code = self.table[".text.roi."+pin["id"]][1]
            warm, start, stop, finish = (int(pin[k]) for k in
                                         ("warm_begin", "body_begin", "body_end", "consumer_end"))
            for label, region in (("warm", code[warm:start-4]), ("start", code[start-4:start]),
                                  ("body", code[start:stop]), ("stop", code[stop:stop+4]),
                                  ("consumer", code[stop+4:finish])):
                digest = pin[label+"_sha256"]
                if label == "warm" and not gnu and pin["llvm_warm_sha256"] != "-":
                    digest = pin["llvm_warm_sha256"]
                counts = sweep_opcodes(region, key+" "+label, digest)
                totals["body" if label == "body" else "outside"].update(counts)
        for part, cases in totals.items():
            self.assertEqual(cases["retarget"], cases["jalr"])
            self.assertEqual(cases["same_format"] + cases["jalr"] + cases["padding"], cases["noop"])
            print("Opcode sweep:", part, dict(cases))
        self.assertEqual(totals["body"]["noop"] - totals["body"]["padding"], 61522)

    def test_operand_sweep(self) -> None:
        totals: Counter[str] = Counter()
        for name, row in manifest(TSV).items():
            code = self.table[".text.roi."+name][1]
            sizes = [64, 128] if row[5] == "repeated" else [int(row[4])]
            starts = re.finditer(b"\x73\x27\x00\xc0", code)
            for span, n, start in zip(bodies(code), sizes, starts, strict=True):
                with self.subTest(probe=name, size=n):
                    pattern = register_pattern(name, n)
                    check_registers(span, pattern)
                    def validate_body(data: bytes, probe: str = name, size: int = n) -> None:
                        check_sequence(probe, data, size)

                    cases = sweep_sources(span, pattern, validate_body)
                    if name.startswith("ras") or name == "return_link":
                        depth = int(name[3:]) if name.startswith("ras") else 1
                        tree, links = ras_operands(code, start.end(), depth)
                        pos = start.end()
                        target = jal_target(pos, struct.unpack_from("<I", code, pos)[0])

                        def validate_tree(data: bytes, section: bytes = code, pc: int = pos,
                                          base: int = target, levels: int = depth) -> None:
                            check_ras(section[:base] + data + section[base+len(data):], pc, levels)

                        cases.update(sweep_sources(tree, links, validate_tree))
                    self.assertEqual(cases["noop"] == 0, name == "empty")
                    totals.update(cases)
                    totals["spans"] += 1
        self.assertEqual(totals["spans"], 209)
        self.assertEqual(totals["create"] + totals["break"] + totals["live_in"], totals["noop"])
        self.assertEqual(totals["rs3"], 4*(64+128))
        print("Operand sweep:", dict(totals))

    def test_bad_body(self) -> None:
        ld = bodies(self.table[".text.roi.ld_add"][1])[0]
        add = bodies(self.table[".text.roi.add_dep"][1])[0]
        with self.assertRaisesRegex(InvalidProbe, "missing load consumer"):
            check_sequence("ld_add", ld[:4]+ld[8:], 64)
        with self.assertRaisesRegex(InvalidProbe, "unexpected RVC"):
            check_sequence("add_dep", b"\x01\0\x01\0"+add[4:], 64)

    def test_nops_cannot_replace_consumers(self) -> None:
        # Remove every closing consumer without changing code size, the
        # producer count, or anything after the stop counter.
        for name, stride in (("mul255", 8), ("rocc_add", 8), ("overlap1", 12)):
            code = self.table[".text.roi."+name][1]
            for span, n in zip(bodies(code), (64, 128), strict=True):
                with self.subTest(probe=name, size=n):
                    self.assertEqual(len(span), n*stride)
                    damaged = bytearray(span)
                    for end in range(stride, len(span)+1, stride):
                        struct.pack_into("<I", damaged, end-4, 0x13)
                    with self.assertRaisesRegex(InvalidProbe, "consumer"):
                        check_sequence(name, bytes(damaged), n)

    def test_stale_register_cannot_replace_raw_edges(self) -> None:
        # Preserve the first pair and every consumer. A stale register can
        # still hold the correct value even when the timed dependency is gone.
        for name in (*LOAD_WIDTH, "mul255", "csr_add", "flw_use", "div_d"):
            code = self.table[".text.roi."+name][1]
            for span, n in zip(bodies(code), (64, 128), strict=True):
                for first in (1, n-1):
                    with self.subTest(probe=name, size=n, first_broken=first):
                        damaged = bytearray(span)
                        for i in range(first, n):
                            damaged[8*i] ^= 0x80  # rd bit 0 only
                        with self.assertRaisesRegex(InvalidProbe, f"group {first}: RAW consumer"):
                            check_sequence(name, bytes(damaged), n)

    def test_carried_and_second_source_dependencies(self) -> None:
        for name, stride, writer, source in (("add_dep", 1, 0, "rs1"), ("ld_addr", 1, 0, "rs1"),
                                              ("fmadd_s_dep", 1, 0, "rs1"),
                                              ("shared_md", 3, 1, "rs2"), ("fp_md", 4, 2, "rs2")):
            code = self.table[".text.roi."+name][1]
            for span, n in zip(bodies(code), (64, 128), strict=True):
                with self.subTest(probe=name, size=n):
                    damaged = bytearray(span)
                    damaged[4*((n-2)*stride + writer)] ^= 0x80
                    with self.assertRaisesRegex(InvalidProbe, f"group {n-2}: RAW consumer mismatch .*{source}="):
                        check_sequence(name, bytes(damaged), n)

    def test_single_missing_dependency_or_history_update(self) -> None:
        for name, index in (("shared_md", 2), ("csr_add", 1), ("div_s", 1), ("branch_refill", 3),
                            ("squash", 2), ("history_alias", 8), ("ras8", 63), ("return_link", 63)):
            with self.subTest(probe=name):
                span = bytearray(bodies(self.table[".text.roi."+name][1])[0])
                struct.pack_into("<I", span, 4*index, 0x13)
                with self.assertRaisesRegex(InvalidProbe, "consumer|history|RAS escape"):
                    check_sequence(name, bytes(span), 32 if name == "branch_refill" else 64)

    def test_reverse_training_needs_all_eight_directions(self) -> None:
        code = self.table[".text.roi.mispredict"][1]
        altered = code.replace(struct.pack("<I", 0x00528463), struct.pack("<I", 0x13), 1)
        with self.assertRaisesRegex(InvalidProbe, "eight taken seed"):
            check_reverse(altered)

    def test_malformed_manifest(self) -> None:
        duplicate = TSV.rstrip("\n") + "\n" + TSV.splitlines()[1]
        for text, reason in [(duplicate, "duplicate id"),
                             (TSV.replace("\t64\t", "\t0\t", 1), "invalid field"),
                             (TSV.replace("\t1\trocket/", "\t0\trocket/", 1), "invalid field"),
                             (TSV.replace("\tint\t", "\t\t", 1), "columns"),
                             (TSV.replace("C-row", "C"), "header")]:
            with self.assertRaisesRegex(InvalidProbe, reason):
                _ = manifest(text)

    def test_reporter_rejects_nonpositive_delta_and_bad_result(self) -> None:
        # Link the real reporter against controlled observations, not a
        # copy of its arithmetic. The valid D=65 must not become 1.
        shim = """
        #include "roi.h"
        #include <stdlib.h>
        const uint64_t fixture_check[] = {320, 640, 0, 0};
        void fixture(void *ctx) {
            struct observation *p = ((struct roi_ctx *)ctx)->out;
            p[0] = (struct observation){10, 80, 320, 0};
            p[1] = (struct observation){100, atoi(getenv("END")), atoi(getenv("VALUE")), 0};
        }
        """
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "report"
            _ = subprocess.run(["cc", "-DPROBE=fixture", "-I", CPU, CPU.parents[1]/"calib_cpu.c",
                                "-x", "c", "-", "-o", exe], input=shim, text=True, check=True, timeout=30)
            for stop, value in [(170, 640), (169, 640), (235, 641), (235, 640)]:
                with self.subTest(stop=stop, value=value):
                    result = subprocess.run([exe], env=dict(os.environ, END=str(stop), VALUE=str(value)),
                                            text=True, capture_output=True, timeout=5, check=False)
                    if (stop, value) == (235, 640):
                        digest = hashlib.sha256(struct.pack("<4Q", 320, 0, 640, 0)).hexdigest()
                        self.assertEqual(result.returncode, 0)
                        self.assertEqual(result.stdout, "RAW fixture 64 10 80 70\nRAW fixture 128 100 235 135\n"
                                         + f"CALIB fixture 65\nCHECK fixture {digest}\n")
                    else:
                        self.assertEqual((result.returncode, result.stdout), (2, ""))
