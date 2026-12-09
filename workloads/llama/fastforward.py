#!/usr/bin/env python3
"""Fast-forward a llama run from a gem5 SE checkpoint and write gem5 checkpoints.

    fastforward.py CHECKPOINT --exe BENCH --config CONFIG.json --out DIR [--raw [--full]] [--first]
                   [--init-param N] [--map GUEST=HOST ...] [--wired-hart N] [--fault-log FILE]
                   [--checkpoint-at S|S.L,...]

CHECKPOINT is a gem5 checkpoint of the bench: the process before its first instruction
(riscv_gemmini_se.py --checkpoint-at-start) or after the model load; CONFIG.json is gem5's config
of the same system (the Gemmini parameters, the process's cwd and ids). The program runs
functionally (Unicorn, RV64GC) with simulator/npu's GemminiDevice for its RoCC commands
(ffgemmini.cc), and each m5_checkpoint it reaches is written as DIR/cpt.<n>, a checkpoint the
same gem5 system restores; --first ends after the first. With --raw the memory is an overlay on
CHECKPOINT's raw image (the pages that differ, a zero page for each since freed), or with --full
a whole sparse raw image; gem5 maps either copy-on-write. Otherwise it ends at the bench's m5_exit
or its exit. DIOLLAMA_FF_SYSLOG=FILE writes every syscall and its result.
DIOLLAMA_FF_ENGINE=libriscv selects the experimental CPU. DIOLLAMA_FF_INSTRUCTIONS=N
selects an instruction quantum for cross-engine verification.

The state follows gem5 SE so a restored run continues as if gem5 had run up to the checkpoint
(src/sim/mem_state.cc, process.cc, syscall_emul.hh, base/free_list.hh): VMAs; RISC-V mmap grows up
from mmapEnd, a free hint honored; brk regions; the stack grows on a fault below stackMin; a
physical page is taken on first touch by best fit (the last of equally small free ranges) and
zeroed and returned on unmap; each clone first takes the pages its child's initState() writes the
executable into; clone, futex and exit as gem5 does them. Threads switch only when one blocks or
yields, and cycle/time/instret reads return a counter, so runs are deterministic. Values read
from the clock differ from gem5's: the segments time themselves.

The DioLlama event instruction (custom-0, funct3=3, rd=x0; docs/diollama-sdk.md 4) advances the pc and is
counted by kind; --checkpoint-at S,S.L,... (in program order) also writes a checkpoint, like an m5_checkpoint, when the
coordinator's (thread 0) dio_step(S) or dio_layer(L) event of step S retires, and exits 1 if a tuple is never reached; the coordinator markers (roi, step, layer) are kept in order in Machine.markers and no
event stream is written. A RoCC command from a hart other than --wired-hart (default 0) stops the run as
an illegal instruction (7.3). --fault-log writes the Gemmini model faults as JSON (7.5).
"""
import argparse
import ctypes
import fcntl
import gzip
import json
import mmap
import os
import re
import struct
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

PAGE = 4096
# gem5/src/arch/riscv/regs/misc.hh (MiscRegIndex)
MISCREG_STATUS, MISCREG_FFLAGS, MISCREG_FRM = 6, 120, 121
TRANSLATE = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint64, ctypes.c_int)
FFR_TRANSLATE = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint64)
FFR_EVENT = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32)
MAP_FIXED, MAP_ANON = 0x10, 0x20
OPEN_FLAGS = ((0x40, "O_CREAT"), (0x80, "O_EXCL"), (0x100, "O_NOCTTY"), (0x200, "O_TRUNC"), (0x400, "O_APPEND"),
              (0x800, "O_NONBLOCK"), (0x1000, "O_DSYNC"), (0x2000, "O_ASYNC"), (0x4000, "O_DIRECT"),
              (0x8000, "O_LARGEFILE"), (0x10000, "O_DIRECTORY"), (0x20000, "O_NOFOLLOW"), (0x40000, "O_NOATIME"),
              (0x101000, "O_SYNC"))


def parse_cpt(path):
    sections, cur = OrderedDict(), None
    with open(path, errors="replace") as lines:
        text = lines.read()
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            cur = sections.setdefault(line[1:-1], OrderedDict())
        elif cur is not None and "=" in line:
            k, _, v = line.partition("=")
            cur[k] = v
    return sections


def u64s(text):
    b = bytes(int(x) for x in text.split())
    return list(struct.unpack(f"<{len(b) // 8}Q", b[: len(b) // 8 * 8]))


def up(x):
    return (x + PAGE - 1) & ~(PAGE - 1)


def marker_name(key):
    return str(key[0]) if key[1] is None else f"{key[0]}.{key[1]}"


def parse_markers(text):
    """--checkpoint-at: "S" (step S) or "S.L" (layer L of step S), comma separated, in program order."""
    keys = []
    for item in text.split(","):
        m = re.fullmatch(r"(\d+)(?:\.(\d+))?", item.strip())
        if not m:
            raise argparse.ArgumentTypeError(f"bad marker {item!r}: expected S or S.L with decimal integers")
        key = (int(m[1]), None if m[2] is None else int(m[2]))
        # A step event precedes the layer events of its step.
        if keys and (key[0], -1 if key[1] is None else key[1]) <= (keys[-1][0], -1 if keys[-1][1] is None else keys[-1][1]):
            raise argparse.ArgumentTypeError(
                f"marker {marker_name(key)} does not come after {marker_name(keys[-1])} in program order")
        keys.append(key)
    return keys


class Stop(Exception):
    pass


def clone_leak_pages(elf_path):
    """Pages gem5's doClone allocates for nothing: cp->initState() writes the executable image
    (each PT_LOAD page, in address order) and one stack page before the child takes the parent's
    page table."""
    with open(elf_path, "rb") as f:
        data = f.read()
    phoff, = struct.unpack_from("<Q", data, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    pages = 0
    for i in range(phnum):
        ptype, _flags, _off, vaddr, _paddr, _filesz, memsz = struct.unpack_from("<IIQQQQQ", data, phoff + i * phentsize)
        if ptype == 1 and memsz:
            pages += (up(vaddr + memsz) - (vaddr & ~(PAGE - 1))) // PAGE
    return pages + 1


EVENT_KINDS = ("version", "roi_begin", "roi_end", "span_begin", "span_end", "step", "layer", "metric", "mark")
DIO_VERSION = 0x00010000


def hook_sites(elf_path):
    """Addresses of every custom-0 and custom-3 (opcode 0x0b, 0x7b) instruction and counter read in the
    executable sections, by a linear sweep."""
    with open(elf_path, "rb") as f:
        data = f.read()
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3a)
    sites = []
    for i in range(shnum):
        _name, _type, flags, addr, off, size = struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize)
        if not flags & 4 or not size or _type != 1:
            continue
        at = 0
        while at + 2 <= size:
            half = struct.unpack_from("<H", data, off + at)[0]
            if half & 3 != 3:
                at += 2
                continue
            if at + 4 <= size:
                word = struct.unpack_from("<I", data, off + at)[0]
                # custom-0 (event), custom-3 (RoCC, m5 ops), or csrrs rd, cycle/time/instret, x0 (rdcycle and kin)
                if half & 0x7f in (0x0b, 0x7b) or (word & 0x000ff07f == 0x00002073 and (word >> 20) in (0xc00, 0xc01, 0xc02)):
                    sites.append((addr + at, word))
            at += 4
    return sites


class EngineError(Exception):
    pass


class UnicornEngine:
    def __init__(self, page, phys_ptr, size, sites, lib, instructions):
        from unicorn import (
            UC_ARCH_RISCV,
            UC_HOOK_BLOCK,
            UC_HOOK_CODE,
            UC_HOOK_INTR,
            UC_HOOK_TLB_FILL,
            UC_MODE_RISCV64,
            UC_PROT_ALL,
            UC_TLB_VIRTUAL,
            Uc,
            UcError,
        )
        from unicorn import riscv_const as rc
        from unicorn.unicorn_const import UC_CTL_TLB_FLUSH
        from unicorn.unicorn_py3.unicorn import uclib

        self.rc, self.uclib, self.UcError = rc, uclib, UcError
        self.prot_all, self.tlb_flush = UC_PROT_ALL, UC_CTL_TLB_FLUSH
        self.page, self.lib = page, lib
        self.instructions = instructions
        self.uc = uc = Uc(UC_ARCH_RISCV, UC_MODE_RISCV64)
        # One call per direction at each hart switch. emu_start restores PC.
        regs = ([rc.UC_RISCV_REG_X0 + i for i in range(1, 32)] + [rc.UC_RISCV_REG_F0 + i for i in range(32)]
                + [rc.UC_RISCV_REG_FCSR, rc.UC_RISCV_REG_PC])
        n = len(regs)
        self._reg_ids = (ctypes.c_int32 * n)(*regs)
        self._reg_vals = (ctypes.c_uint64 * n)()
        self._reg_ptrs = (ctypes.c_void_p * n)(*(ctypes.addressof(self._reg_vals) + 8 * i for i in range(n)))
        self.sites = dict(sites)
        self._hooked_next = None
        self.missed_hooks = 0
        uc.mem_map_ptr(0, size, UC_PROT_ALL, phys_ptr)
        uc.ctl_set_tlb_mode(UC_TLB_VIRTUAL)
        uc.hook_add(UC_HOOK_INTR, self._interrupt)
        uc.hook_add(UC_HOOK_TLB_FILL, self._tlb_fill)
        # Exact mode installs Unicorn's global instruction-count hook. Avoid
        # scanning every per-site hook on every instruction; dispatch these
        # illegal opcodes from the interrupt hook instead.
        for addr, word in sites:
            # Counter reads are legal instructions and still need their hook.
            if not instructions or word & 0x7f == 0x73:
                uc.hook_add(UC_HOOK_CODE, self._custom, word, addr, addr)
        self._slice_hook = ctypes.c_size_t()
        err = uclib.uc_hook_add(uc._uch, ctypes.byref(self._slice_hook), UC_HOOK_BLOCK,
                                ctypes.cast(lib.ffs_on_block, ctypes.c_void_p), None, 1, 0)
        if err:
            raise UcError(err)

    def _tlb_fill(self, uc, addr, access, entry, _):
        pa = self.page(addr & ~(PAGE - 1))
        if pa is None:
            return False
        entry.paddr = pa
        entry.perms = self.prot_all
        return True

    def unmap(self, start, length):
        self.uc._Uc__ctl_w(self.tlb_flush)

    def _interrupt(self, uc, intno, _):
        pc = self.pc()
        if intno == 2 and pc - 4 in self.sites:
            word = self.sites[pc - 4]
            if self.instructions and word & 0x7f != 0x73:
                self.custom(pc - 4, word)
                return
            if self._hooked_next == pc:
                self.trap(f"custom instruction at {pc - 4:#x} hooked and trapped")
                return
            self.missed_hooks += 1
            self._custom(uc, pc - 4, 4, word)
        elif intno in (8, 9, 11):
            self.ecall()
        else:
            self.trap(f"trap {intno} at {pc:#x}")

    def _custom(self, uc, pc, size, word):
        self._hooked_next = pc + 4
        self.custom(pc, word)

    def prepare(self, ecall, custom, trap):
        self.ecall, self.custom, self.trap = ecall, custom, trap
        uc, rc = self.uc, self.rc
        uc.reg_write(rc.UC_RISCV_REG_MSTATUS, uc.reg_read(rc.UC_RISCV_REG_MSTATUS) | 0x6000)

    def run(self, pc, blocks):
        try:
            if self.instructions:
                self.uc.emu_start(pc, 0, count=self.instructions)
                return
            self.lib.ffs_arm(ctypes.cast(self.uclib.uc_emu_stop, ctypes.c_void_p), blocks)
            self.uc.emu_start(pc, 0)
        except self.UcError as e:
            raise EngineError(f"unicorn: {e}") from e

    def stop(self):
        self.uc.emu_stop()

    def x(self, reg):
        return self.uc.reg_read(self.rc.UC_RISCV_REG_X0 + reg) if reg else 0

    def set_x(self, reg, value):
        self.uc.reg_write(self.rc.UC_RISCV_REG_X0 + reg, value)

    def pc(self):
        return self.uc.reg_read(self.rc.UC_RISCV_REG_PC)

    def set_pc(self, address):
        self.uc.reg_write(self.rc.UC_RISCV_REG_PC, address)

    @staticmethod
    def checkpoint_fp(regs):
        # Preserve the legacy Unicorn-only conversion to gem5's boxed singles.
        return [v | 0xffffffff00000000 if 0 < v < 1 << 32 else v for v in regs]

    def save_regs(self):
        vals = self._reg_vals
        vals[63] = 0  # fcsr may be narrower than its slot
        err = self.uclib.uc_reg_read_batch(self.uc._uch, self._reg_ids, self._reg_ptrs, len(vals))
        if err:
            raise self.UcError(err)
        v = vals[:]
        return {"x": [0] + v[:31], "f": v[31:63], "pc": v[64], "fcsr": v[63]}

    def load_regs(self, t):
        vals = self._reg_vals
        vals[:31] = t["x"][1:32]
        vals[31:63] = t["f"]
        vals[63] = t.get("fcsr", 0)
        err = self.uclib.uc_reg_write_batch(self.uc._uch, self._reg_ids, self._reg_ptrs, len(vals) - 1)
        if err:
            raise self.UcError(err)


class LibriscvEngine:
    missed_hooks = 0

    def __init__(self, page, phys_ptr, instructions):
        self.instructions = instructions
        name = "libffriscv.dylib" if sys.platform == "darwin" else "libffriscv.so"
        path = os.environ.get("DIOLLAMA_FFR_LIBRARY", str(Path(__file__).with_name(name)))
        try:
            lib = self.lib = ctypes.CDLL(path)
        except OSError as e:
            raise SystemExit(f"libriscv engine unavailable: {e}") from e
        ptr, u64 = ctypes.c_void_p, ctypes.c_uint64
        state = ctypes.POINTER(u64)
        char, size = ctypes.c_char_p, ctypes.c_size_t
        for symbol, result, args in (
            ("create", ptr, (FFR_TRANSLATE, char, size)),
            ("destroy", None, (ptr,)),
            ("unmap", None, (ptr, u64, size)),
            ("read", u64, (ptr, ctypes.c_uint)),
            ("write", None, (ptr, ctypes.c_uint, u64)),
            ("save", None, (ptr, state)),
            ("load", None, (ptr, state)),
            ("stop", None, (ptr,)),
            ("run", ctypes.c_int, (ptr, u64, u64, FFR_EVENT, char, size)),
        ):
            fn = getattr(lib, f"ffr_{symbol}")
            fn.restype, fn.argtypes = result, args

        @FFR_TRANSLATE
        def translate(va):
            try:
                pa = page(va)
                return None if pa is None else phys_ptr + pa
            except BaseException as e:
                self.callback_error = e
                return None

        self.translate = translate
        self.error = ctypes.create_string_buffer(256)
        self.state = (u64 * 66)()
        self.ptr = lib.ffr_create(translate, self.error, len(self.error))
        if not self.ptr:
            raise SystemExit(f"libriscv: {self.error.value.decode()}")

    def __del__(self):
        if getattr(self, "ptr", None):
            self.lib.ffr_destroy(self.ptr)

    def prepare(self, ecall, custom, trap):
        @FFR_EVENT
        def event(pc, word):
            try:
                if word == 0x73:
                    ecall()
                else:
                    custom(pc, word)
                return 0
            except BaseException as e:
                self.callback_error = e
                return 1

        self.event = event

    def unmap(self, start, length):
        self.lib.ffr_unmap(self.ptr, start, length)

    def run(self, pc, blocks):
        self.callback_error = None
        err = self.lib.ffr_run(self.ptr, pc, self.instructions or 4_000_000, self.event,
                               self.error, len(self.error))
        if self.callback_error is not None:
            raise self.callback_error
        if err:
            raise EngineError(f"libriscv: {self.error.value.decode()}")

    def stop(self):
        self.lib.ffr_stop(self.ptr)

    def x(self, reg):
        return self.lib.ffr_read(self.ptr, reg) if reg else 0

    def set_x(self, reg, value):
        self.lib.ffr_write(self.ptr, reg, value)

    def pc(self):
        return self.lib.ffr_read(self.ptr, 32)

    def set_pc(self, address):
        self.lib.ffr_write(self.ptr, 32, address)

    def save_regs(self):
        self.lib.ffr_save(self.ptr, self.state)
        return {"x": self.state[:32], "f": self.state[32:64],
                "fcsr": self.state[64], "pc": self.state[65]}

    def load_regs(self, t):
        self.state[:32], self.state[32:64] = t["x"][:32], t["f"][:32]
        self.state[64] = t["fcsr"]
        self.lib.ffr_load(self.ptr, self.state)

    @staticmethod
    def checkpoint_fp(regs):
        return regs


class Machine:
    def __init__(self, cpt_dir, maps, init_param, exe, config, wired_hart=0):
        self.sites = hook_sites(exe)
        self.wired_hart = wired_hart
        self.events = {}  # event kind -> executed count, malformed ones included
        self.markers = []  # coordinator markers in execution order: ("roi_begin",), ("step", n), ("layer", n)
        self.pending = []  # --checkpoint-at tuples not yet reached, in program order
        self.step = None  # the coordinator's current step
        self.hit = None  # the tuple whose event retired last and asks for a checkpoint
        self.clone_leak = clone_leak_pages(exe)
        self.config = config
        t = time.monotonic()
        self.cpt = parse_cpt(f"{cpt_dir}/m5.cpt")
        store = self.cpt["system.physmem.store0"]
        path, size = f"{cpt_dir}/{store['filename']}", int(store["range_size"])
        with open(path, "rb") as f:
            gz = f.read(2) == b"\x1f\x8b"
            self.base = None
            if not gz:
                # Copy-on-write, as gem5 maps a raw image: only the pages the run touches take memory.
                self.phys = mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY)
                # The image stays the base later checkpoints are overlays on.
                self.base = (os.path.realpath(path), mmap.mmap(f.fileno(), size, access=mmap.ACCESS_READ))
        if gz:
            self.phys = mmap.mmap(-1, size)
            chunk = 1 << 20
            zero = bytes(chunk)
            with gzip.open(path, "rb") as f:
                for at in range(0, size, chunk):
                    data = f.read(chunk)
                    if not data:
                        break
                    if data != zero[:len(data)]:
                        self.phys[at:at + len(data)] = data
        self.maps, self.init_param = maps, init_param
        # gem5 names a lone CPU system.cpu, several system.cpu0, system.cpu1, ...
        self.cpus = ["system.cpu"] if "system.cpu.xc.0" in self.cpt else [
            f"system.cpu{c}" for c in range(64) if f"system.cpu{c}.xc.0" in self.cpt]
        wl = f"{self.cpus[0]}.workload"
        self.ptable = {}
        for i in range(int(self.cpt[f"{wl}.ptable"]["size"])):
            e = self.cpt[f"{wl}.ptable.Entry{i}"]
            self.ptable[int(e["vaddr"])] = int(e["paddr"])
        self.mem = {k: int(v) for k, v in self.cpt[wl].items() if v.lstrip("-").isdigit()}
        self.vmas = []
        for i in range(int(self.cpt[f"{wl}.vmalist"]["size"])):
            e = self.cpt[f"{wl}.vmalist.Vma{i}"]
            self.vmas.append({"name": e["name"], "start": int(e["addrRangeStart"]), "end": int(e["addrRangeEnd"]),
                              "fd": None, "off": int(e.get("fileOffset", 0))})
        pool = "system.workload.mempools.pool0.free_list"
        self.base_pages = set(self.ptable.values())
        self.free = []
        for i in range(int(self.cpt[pool]["size"])):
            e = self.cpt[f"{pool}.free{i}"]
            self.free.append([int(e["base"]), int(e["size"])])
        self._phys_ptr = ctypes.c_char.from_buffer(self.phys)
        self._make_gemmini()
        engine = os.environ.get("DIOLLAMA_FF_ENGINE", "unicorn")
        instructions = int(os.environ.get("DIOLLAMA_FF_INSTRUCTIONS", "0"))
        if not 0 <= instructions < 2**64:
            raise SystemExit("DIOLLAMA_FF_INSTRUCTIONS must be in [0, 2**64)")
        if engine == "unicorn":
            self.engine = UnicornEngine(self.page, ctypes.addressof(self._phys_ptr), len(self.phys),
                                        self.sites, self.lib, instructions)
        elif engine == "libriscv":
            self.engine = LibriscvEngine(self.page, ctypes.addressof(self._phys_ptr), instructions)
        else:
            raise SystemExit(f"unknown fast-forward engine: {engine}")
        system = self.cpt["system"]
        self.threads = []
        for c, cpu in enumerate(self.cpus):
            xc = self.cpt[f"{cpu}.xc.0"]
            misc = self.cpt[f"{cpu}.isa"]["miscRegFile"].split()
            self.threads.append({"cpu": c, "status": int(xc["_status"]), "x": u64s(xc["regs.integer"]),
                                 "f": u64s(xc["regs.floating_point"]), "pc": int(xc["_pc"]),
                                 "fcsr": (int(misc[MISCREG_FRM]) << 5) | int(misc[MISCREG_FFLAGS]),
                                 "pid": 100 if c == 0 else None,
                                 "clear_tid": int(system.get(f"childClearTid_{c}", "0"))})
        # A suspended context only wakes if its serialized wait queue is restored too.
        self.futex = [list(waiter) for waiter in zip(
            *(map(int, system.get(k, "").split()) for k in ("futexAddr", "futexContext", "futexMask")),
            strict=True,
        )]  # [addr, thread, bitmask] in wait order
        self.cur = 0
        self.switch = False
        self.fds = {}
        for i in range(int(self.cpt[f"{wl}.fdarray"]["size"])):
            e = self.cpt[f"{wl}.fdarray.Entry{i}"]
            if e.get("_fileName"):
                self.fds[i] = {"name": e["_fileName"], "host": None, "off": int(e.get("_fileOffset", 0))}
        self.out = {1: bytearray(), 2: bytearray()}
        self.tick = int(self.cpt["root.globals"]["curTick"])
        self.syscalls = {}
        # DIOLLAMA_FF_SYSLOG=FILE: every syscall, its first arguments and result, to compare with gem5's
        # SyscallBase debug output.
        self.syslog = [] if os.environ.get("DIOLLAMA_FF_SYSLOG") else None
        print(f"loaded in {time.monotonic() - t:.1f}s: {len(self.ptable)} pages, {len(self.vmas)} vmas, "
              f"threads {[(t['cpu'], t['status']) for t in self.threads]}", flush=True)

    def _make_gemmini(self):
        with open(self.config) as f:
            cfg = json.load(f)
        g = cfg["system"]["gemmini"]
        cpu = cfg["system"]["cpu"]
        w = (cpu[0] if isinstance(cpu, list) else cpu)["workload"]
        self.workload = w[0] if isinstance(w, list) else w
        self.cwd = self.workload["cwd"].rstrip("/") + "/"  # gem5's normalize() keeps a trailing slash
        self.guest_exe = os.path.normpath(os.path.join(self.workload["cwd"], self.workload["cmd"][0]))
        period = cfg["system"]["clk_domain"]["clock"][0]
        names = ["input_bits", "array_output_bits", "accumulator_bits", "dim", "spad_banks", "spad_bank_rows",
                 "acc_banks", "acc_rows", "dma_max_bytes", "dma_bus_bits"]
        later = ["rs_entries_load", "rs_entries_execute", "rs_entries_store", "serial", "dma_requests_in_flight",
                 "xacts_per_stream", "sp_read_delay", "acc_scale_latency", "config_cycles",
                 "load_commands_in_flight", "store_commands_in_flight", "ex_in_flight", "ex_min_rows",
                 "ex_latency_cycles"]
        vals = [int(g[k]) for k in names] + [{"both": 0, "ws": 1, "os": 2}[g["dataflow"]], period]
        vals += [int(g[k]) for k in later]
        name = "libffgemmini.dylib" if sys.platform == "darwin" else "libffgemmini.so"
        lib = ctypes.CDLL(os.environ.get("DIOLLAMA_FFG_LIBRARY", str(Path(__file__).with_name(name))))
        lib.ffg_create.restype = ctypes.c_void_p
        lib.ffg_create.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p, ctypes.c_uint64, TRANSLATE,
                                   ctypes.c_char_p, ctypes.c_int]
        lib.ffg_issue.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
                                  ctypes.POINTER(ctypes.c_uint64)]
        lib.ffg_invalidate_translations.argtypes = [ctypes.c_void_p]
        lib.ffg_invalidate_translations.restype = None
        lib.ffg_faults.argtypes = lib.ffg_dma_faults.argtypes = lib.ffg_last_fault.argtypes = [ctypes.c_void_p]
        lib.ffg_faults.restype = lib.ffg_dma_faults.restype = ctypes.c_uint64
        lib.ffg_last_fault.restype = ctypes.c_char_p
        lib.ffg_fault_count.argtypes = [ctypes.c_void_p]
        lib.ffg_fault_count.restype = ctypes.c_uint64
        lib.ffg_fault_at.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
                                     ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p, ctypes.c_int]
        lib.ffs_arm.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.ffs_arm.restype = None
        self._translate = TRANSLATE(lambda va, write: self.ptable.get(va, -1))
        err = ctypes.create_string_buffer(256)
        params = (ctypes.c_int64 * len(vals))(*vals)
        self.gemmini = lib.ffg_create(params, ctypes.addressof(self._phys_ptr), len(self.phys), self._translate, err, 256)
        if not self.gemmini:
            raise SystemExit(f"Gemmini config: {err.value.decode()}")
        self.lib = lib
        self.rocc = 0
        self.checkpoints = 0
        self.counter = 0

    def fault_log(self):
        out = []
        for i in range(self.lib.ffg_fault_count(self.gemmini)):
            cmd, hart, reason = ctypes.c_uint64(), ctypes.c_uint32(), ctypes.create_string_buffer(64)
            self.lib.ffg_fault_at(self.gemmini, i, ctypes.byref(cmd), ctypes.byref(hart), reason, len(reason))
            out.append({"engine": "unicorn", "hart": hart.value, "command_id": cmd.value,
                        "reason": reason.value.decode()})
        return out

    def event(self, word, rs2):
        """The DioLlama event (custom-0): counted, markers noted in order, the version checked.
        True when it is the next --checkpoint-at tuple, a checkpoint is due."""
        if (word >> 12) & 7 != 3 or word >> 25 or (word >> 7) & 31:
            raise Stop(f"illegal custom-0 {word:#010x}")
        tag, payload = rs2 >> 60, rs2 & (1 << 60) - 1
        kind = EVENT_KINDS[tag] if tag < len(EVENT_KINDS) else f"reserved{tag}"
        self.events[kind] = self.events.get(kind, 0) + 1
        if kind == "version" and (payload >> 16 != DIO_VERSION >> 16 or payload & 0xffffffff != payload):
            raise Stop(f"dio version {payload:#x} is not compatible with {DIO_VERSION:#x}")
        if kind == "roi_begin" or kind == "roi_end":
            self.markers.append((kind,))
        elif kind in ("step", "layer"):
            value = payload & 0xffffffff
            self.markers.append((kind, value))
            if self.cur == 0:
                if kind == "step":
                    self.step = value
                key = (self.step, None) if kind == "step" else (self.step, value)
                if self.pending and self.pending[0] == key:
                    self.hit = self.pending.pop(0)
                    return True
        return False

    def alloc_page(self):
        # gem5 FreeList::allocate: best fit, the last of equally small ranges.
        best = None
        for k, r in enumerate(self.free):
            if r[1] >= 1 and (best is None or r[1] <= self.free[best][1]):
                best = k
        if best is None:
            raise Stop("out of physical pages")
        r = self.free[best]
        page = r[0]
        r[0] += 1
        r[1] -= 1
        if r[1] == 0:
            del self.free[best]
        return page << 12

    def free_page(self, paddr):
        # gem5 deallocateMem zeroes the page, then FreeList::insert merges it with its neighbours.
        self.phys[paddr:paddr + PAGE] = bytes(PAGE)
        base, size = paddr >> 12, 1
        k = 0
        while k < len(self.free) and self.free[k][0] < base:
            k += 1
        if k and self.free[k - 1][0] + self.free[k - 1][1] == base:
            base, size = self.free[k - 1][0], size + self.free[k - 1][1]
            del self.free[k - 1]
            k -= 1
        if k < len(self.free) and base + size == self.free[k][0]:
            size += self.free[k][1]
            del self.free[k]
        self.free.insert(k, [base, size])

    def vma_at(self, addr):
        return next((v for v in self.vmas if v["start"] <= addr < v["end"]), None)

    def unmapped(self, start, length):
        return all(v["end"] <= start or v["start"] >= start + length for v in self.vmas)

    def map_region(self, start, length, name, fd=None, off=0):
        self.vmas.append({"name": name, "start": start, "end": start + length, "fd": fd, "off": off})

    def unmap_region(self, start, length):
        end, kept = start + length, []
        for v in self.vmas:
            if v["end"] <= start or v["start"] >= end:
                kept.append(v)
                continue
            if v["start"] < start:
                kept.append({**v, "end": start})
            if v["end"] > end:
                kept.append({**v, "start": end, "off": v["off"] + (end - v["start"])})
        self.vmas = kept
        for va in range(start, end, PAGE):
            if va in self.ptable:
                self.free_page(self.ptable.pop(va))
        self.lib.ffg_invalidate_translations(self.gemmini)
        self.engine.unmap(start, length)

    def page(self, va):
        pa = self.ptable.get(va)
        if pa is not None:
            return pa
        v = self.vma_at(va)
        if v is None:
            m = self.mem
            if m["stackMin"] <= va < m["stackBase"]:
                pa = self.ptable[va] = self.alloc_page()
                self.phys[pa:pa + PAGE] = bytes(PAGE)
                return pa
            if m["stackBase"] - m["maxStackSize"] <= va < m["stackMin"]:
                while va < m["stackMin"]:
                    m["stackMin"] -= PAGE
                    q = self.ptable[m["stackMin"]] = self.alloc_page()
                    self.phys[q:q + PAGE] = bytes(PAGE)
                return self.ptable[va]
            return None
        pa = self.ptable[va] = self.alloc_page()
        data = b""
        if v["fd"] is not None:
            data = os.pread(self.fds[v["fd"]]["host"], PAGE, v["off"] + (va - v["start"]))
        self.phys[pa:pa + PAGE] = data.ljust(PAGE, b"\0")
        return pa

    def vread(self, addr, n):
        out = bytearray()
        while n > 0:
            va, o = addr & ~(PAGE - 1), addr & (PAGE - 1)
            pa = self.page(va)
            if pa is None:
                raise Stop(f"read of unmapped {addr:#x}")
            k = min(n, PAGE - o)
            out += self.phys[pa + o:pa + o + k]
            addr, n = addr + k, n - k
        return bytes(out)

    def vwrite(self, addr, data):
        i = 0
        while i < len(data):
            va, o = (addr + i) & ~(PAGE - 1), (addr + i) & (PAGE - 1)
            pa = self.page(va)
            if pa is None:
                raise Stop(f"write to unmapped {addr + i:#x}")
            k = min(len(data) - i, PAGE - o)
            self.phys[pa + o:pa + o + k] = data[i:i + k]
            i += k

    def extend_mmap(self, length):
        # RISC-V: mmapGrowsDown() is false; the region grows up from mmapEnd.
        start = self.mem["mmapEnd"]
        while not self.unmapped(start, length):
            start += PAGE
        self.mem["mmapEnd"] = start + length
        return start

    def host_path(self, path):
        path = os.path.normpath(os.path.join(self.workload["cwd"], path))
        for g, h in self.maps.items():
            if path == g or path.startswith(g + "/"):
                return h + path[len(g):]
        return path

    def special_file(self, path):
        """gem5's Linux::openSpecialFile: a host fd of generated contents, an -errno, or None."""
        path = os.path.normpath(os.path.join(self.workload["cwd"], path))
        prefixes = ("/proc/meminfo", "/system/", "/platform/", "/etc/passwd", "/proc/self/maps", "/dev/urandom",
                    "/sys/devices/system/cpu/online")
        if not path.startswith(prefixes):
            return None
        if path == "/sys/devices/system/cpu/online":
            data = f"0-{len(self.threads) - 1}\n"
        elif path == "/etc/passwd":
            data = f"gem5-user:x:1000:1000:gem5-user,,,:{self.cwd}:/bin/bash\n"
        elif path == "/proc/meminfo":
            free = sum(n for _, n in self.free) * PAGE
            data = f"MemTotal:{len(self.phys) >> 10:12d} kB\nMemFree: {free >> 10:12d} kB\n"
        elif path in ("/proc/self/maps", "/dev/urandom"):
            raise Stop(f"open of {path} is not emulated")
        else:
            return -13
        fd, tmp = tempfile.mkstemp()
        os.unlink(tmp)
        os.write(fd, data.encode())
        os.lseek(fd, 0, os.SEEK_SET)
        return fd

    def alloc_fd(self, entry):
        fd = next(i for i in range(1024) if i not in self.fds)
        self.fds[fd] = entry
        return fd

    def cstr(self, addr):
        out = bytearray()
        while True:
            chunk = self.vread(addr + len(out), 64)
            i = chunk.find(b"\0")
            if i >= 0:
                return (out + chunk[:i]).decode()
            out += chunk

    def syscall(self, n, a):
        """Linux riscv64 syscall @n with arguments @a, as gem5 SE answers it."""
        self.syscalls[n] = self.syscalls.get(n, 0) + 1
        if n == 56:  # openat
            path = self.cstr(a[1])
            flags = a[2]
            # Linux open flags: access mode in the low bits, O_CREAT 0x40, O_TRUNC 0x200, O_APPEND 0x400.
            special = self.special_file(path)
            if special is not None:
                if isinstance(special, int):
                    return special
                return self.alloc_fd({"name": path, "host": special, "off": 0, "flags": flags,
                                      "coe": bool(flags & 0x80000), "mode": a[3]})
            host_flags = (os.O_RDONLY, os.O_WRONLY, os.O_RDWR)[flags & 3]
            for bit, name in OPEN_FLAGS:  # the RISC-V Linux open flags gem5 translates for the host
                if flags & bit:
                    host_flags |= getattr(os, name, 0)
            try:
                host = os.open(self.host_path(path), host_flags, 0o644)
            except OSError as e:
                return -e.errno
            return self.alloc_fd({"name": path, "host": host, "off": 0, "flags": flags, "coe": bool(flags & 0x80000),
                                  "mode": a[3]})
        if n == 57:  # close
            e = self.fds.pop(a[0], None)
            if e and e["host"] is not None:
                os.close(e["host"])
            return 0
        if n in (63, 67):  # read, pread64
            e = self.fds[a[0]]
            if e["host"] is None:
                return 0
            data = os.pread(e["host"], a[2], a[3] if n == 67 else e["off"])
            self.vwrite(a[1], data)
            if n == 63:
                e["off"] += len(data)
            return len(data)
        if n in (64, 66):  # write, writev (a[2] iovecs of 64-bit base and length at a[1]); gem5 has no readv
            iov = [struct.unpack("<QQ", self.vread(a[1] + 16 * i, 16)) for i in range(a[2])] if n == 66 else []
            data = b"".join(self.vread(base, size) for base, size in iov) if n == 66 else self.vread(a[1], a[2])
            if a[0] in self.out:
                self.out[a[0]] += data
                return len(data)
            e = self.fds[a[0]]
            written = os.pwrite(e["host"], data, e["off"])
            e["off"] += written
            return written
        if n == 62:  # lseek
            e = self.fds[a[0]]
            size = os.fstat(e["host"]).st_size
            e["off"] = [a[1], e["off"] + a[1], size + a[1]][a[2]]
            return e["off"]
        if n in (79, 80):  # newfstatat, fstat: the host's stat as gem5's copyOutStatBuf writes it
            if n == 80:
                e = self.fds.get(a[0])
                if e is None:
                    return -9
                host_fd = e["host"] if e["host"] is not None else a[0]
                st, tty = os.fstat(host_fd), e["host"] is None and a[0] == 1
                buf = a[1]
            else:
                path = self.cstr(a[1])
                if not path and not a[3] & 0x1000:
                    return -2
                try:
                    st = os.fstat(self.fds[a[0]]["host"]) if not path else os.stat(self.host_path(path))
                except (OSError, KeyError) as err:
                    return -getattr(err, "errno", 9)
                tty, buf = False, a[2]
            out = bytearray(self.vread(buf, 128))
            struct.pack_into("<QQII", out, 0, 0xA if tty else st.st_dev, st.st_ino,
                             (st.st_mode & ~0o170000 | 0o020000) if tty else st.st_mode, st.st_nlink)
            struct.pack_into("<IIQ", out, 24, st.st_uid, st.st_gid, 0x880D if tty else st.st_rdev)
            struct.pack_into("<q", out, 48, st.st_size)
            struct.pack_into("<i", out, 56, 0x2000)  # gem5 forces 8 KiB
            struct.pack_into("<q", out, 64, st.st_blocks)
            for at, t in ((72, st.st_atime), (88, st.st_mtime), (104, st.st_ctime)):
                struct.pack_into("<q", out, at, int(t))
            self.vwrite(buf, bytes(out))
            return 0
        if n == 61:  # getdents64: the host's entries, as gem5 passes them on
            return self.getdents(a[0], a[1], a[2])
        if n == 214:  # brk
            old = self.mem["brkPoint"]
            new = a[0]
            if new == 0:
                return old
            if new < old:
                if up(old) > up(new):
                    self.unmap_region(up(new), up(old) - up(new))
            elif up(new) > up(old):
                if not self.unmapped(up(old), up(new) - up(old)):
                    return old
                self.map_region(up(old), up(new) - up(old), "heap")
            self.mem["brkPoint"] = new
            return new
        if n == 222:  # mmap
            start, length, flags, fd, off = a[0], up(a[1]), a[3], a[4], a[5]
            if not flags & MAP_FIXED and not (start and self.unmapped(start, length)):
                start = self.extend_mmap(length)
            if flags & MAP_FIXED:
                self.unmap_region(start, length)
            anon = flags & MAP_ANON
            self.map_region(start, length, "anon" if anon else self.fds[fd]["name"], None if anon else fd, off)
            return start
        if n == 215:  # munmap
            self.unmap_region(a[0], up(a[1]))
            return 0
        if n in (226, 233, 99, 135, 134):  # mprotect madvise set_robust_list sigprocmask sigaction
            return 0
        if n == 113:  # clock_gettime
            self.tick += 1_000_000
            ns = self.tick // 1000
            self.vwrite(a[1], struct.pack("<qq", ns // 1_000_000_000, ns % 1_000_000_000))
            return 0
        if n in (220, 435):  # clone, clone3
            if n == 435:
                flags, _pidfd, ctid, ptid, _sig, stack, size, tls = struct.unpack("<8Q", self.vread(a[0], 64))
                stack += size
            else:
                flags, stack, ptid, tls, ctid = a[0], a[1], a[2], a[3], a[4]
            child = next((t for t in self.threads if t["status"] == 3), None)
            if child is None:
                return -11
            pids = {t["pid"] for t in self.threads if t["pid"] is not None}
            pid = min(pids) + 1
            while pid in pids:
                pid += 1
            if flags & 0x100000:
                self.vwrite(ptid, struct.pack("<I", pid))  # gem5 doClone writes the child's pid
            for _ in range(self.clone_leak):
                self.alloc_page()
            regs = self.save_regs()
            child.update(x=list(regs["x"]), f=list(regs["f"]), pc=regs["pc"], fcsr=regs["fcsr"], status=0, pid=pid,
                         clear_tid=ctid if flags & 0x200000 else 0)
            if flags & 0x1000000:
                self.vwrite(ctid, struct.pack("<I", pid))
            if flags & 0x80000:
                child["x"][4] = tls
            if stack:
                child["x"][2] = stack
            child["x"][10] = 0
            return pid
        if n == 98:  # futex
            addr, op, val, val3 = a[0], a[1] & ~(128 | 256), a[2] & 0xffffffff, a[5] & 0xffffffff
            if op in (0, 9):
                mem = struct.unpack("<I", self.vread(addr, 4))[0]
                if mem != val:
                    return -11
                self.futex.append([addr, self.cur, 0xffffffff if op == 0 else val3])
                self.threads[self.cur]["status"] = 1
                self.switch = True
                return 0
            if op in (1, 10):
                mask = 0xffffffff if op == 1 else val3
                return self.wake(addr, val if op == 1 else 0x7fffffff, mask)
            raise Stop(f"futex op {op}")
        if n == 124:  # sched_yield
            self.switch = True
            return 0
        if n == 123:  # sched_getaffinity
            mask = bytearray(self.vread(a[2], a[1]))
            for i in range(len(self.threads)):
                mask[i // 8] |= 1 << (i % 8)
            self.vwrite(a[2], bytes(mask))
            return 8
        if n == 278:  # getrandom
            self.vwrite(a[0], bytes(a[1]))
            return a[1]
        if n == 179:  # sysinfo: gem5 sets uptime, totalram and mem_unit over the guest's buffer
            out = bytearray(self.vread(a[0], 112))
            struct.pack_into("<q", out, 0, self.tick // 10**12)
            struct.pack_into("<Q", out, 32, len(self.phys))
            struct.pack_into("<I", out, 104, 1)
            self.vwrite(a[0], bytes(out))
            return 0
        if n == 93:  # exit (one thread)
            t = self.threads[self.cur]
            if t["clear_tid"]:
                self.vwrite(t["clear_tid"], b"\0\0\0\0")
                self.wake(t["clear_tid"], 1, 0xffffffff)
            t["status"] = 3
            t["pid"] = None
            self.switch = True
            if not any(x["status"] == 0 for x in self.threads):
                raise Stop("all threads exited")
            return 0
        if n == 78:  # readlinkat: /proc/self/exe is the program as gem5 was given it
            path = self.cstr(a[1])
            if path == "/proc/self/exe":
                target = self.guest_exe.encode()
            else:
                try:
                    target = os.readlink(self.host_path(path)).encode()
                except OSError as e:
                    return -e.errno
            self.vwrite(a[2], target[:a[3]])
            return min(len(target), a[3])
        if n == 96:  # set_tid_address
            self.threads[self.cur]["clear_tid"] = a[0]
            return 100
        if n == 261:  # prlimit64: gem5 makes up the stack (8 MiB) and data (256 MiB) limits
            if a[0]:
                return -1
            if a[3]:
                limit = {3: 8 << 20, 2: 256 << 20}.get(a[1])
                if limit is None:
                    return -22
                self.vwrite(a[3], struct.pack("<QQ", limit, limit))
            return 0
        if n == 17:  # getcwd
            cwd = self.cwd.encode()
            if len(cwd) >= a[1]:
                return -34
            self.vwrite(a[0], cwd + b"\0")
            return len(cwd)
        if n == 160:  # uname: gem5 strcpy()s each field over the guest's buffer
            fields = (b"Linux", b"sim.gem5.org", self.workload["release"].encode(),
                      b"#1 Mon Aug 18 11:32:15 EDT 2003", b"riscv64")
            for k, text in enumerate(fields):
                self.vwrite(a[0] + 65 * k, text + b"\0")
            return 0
        if n in (174, 175, 176, 177):  # getuid geteuid getgid getegid
            return int(self.workload[("uid", "euid", "gid", "egid")[n - 174]])
        if n == 48:  # faccessat: the host's access() on the redirected path
            try:
                return 0 if os.access(self.host_path(self.cstr(a[1])), a[2]) else -2
            except OSError as e:
                return -e.errno
        if n == 25:  # fcntl, as gem5: close-on-exec kept here, status flags from the host
            e = self.fds.get(a[0])
            if e is None:
                return -9
            if a[1] == 1:  # F_GETFD
                return int(e.get("coe", False))
            if a[1] == 2:  # F_SETFD
                e["coe"] = bool(a[2])
                return 0
            if a[1] in (3, 4):  # F_GETFL, F_SETFL
                if e["host"] is None or not sys.platform.startswith("linux"):
                    return e.get("flags", 2) if a[1] == 3 else 0
                try:
                    return fcntl.fcntl(e["host"], a[1], a[2] & 0xffffffff)
                except OSError as err:
                    return -err.errno
            return 0
        if n == 29:  # ioctl: gem5 answers -ENOTTY for files and the standard streams
            return -25
        if n == 172:  # getpid
            return 100
        if n == 178:  # gettid
            return self.threads[self.cur]["pid"]
        if n == 94:
            raise Stop(f"exit_group {a[0]}")
        raise Stop(f"syscall {n} unhandled")

    def export(self, template_dir, out_dir, tick_advance=10**12, raw=False, full=False):
        """Write a gem5 SE checkpoint of the stopped state, using the checkpoint the run was
        restored from for every section this emulation does not change."""
        os.makedirs(out_dir, exist_ok=True)
        sections, cur = [], None
        with open(f"{template_dir}/m5.cpt", errors="replace") as f:
            text = f.read()
        for line in text.splitlines():
            if line.startswith("[") and line.endswith("]"):
                cur = [line[1:-1], []]
                sections.append(cur)
            elif cur is not None and line:
                cur[1].append(line)
        wl = f"{self.cpus[0]}.workload"
        family = re.compile(rf"^({re.escape(wl)}\.(ptable\.Entry|vmalist\.Vma)|system\.workload\.mempools\.pool0\.free_list\.free)\d+$")
        tick = int(self.cpt["root.globals"]["curTick"]) + tick_advance
        cpu0_misc = self.cpt[f"{self.cpus[0]}.isa"]["miscRegFile"]

        def regbytes(values, template):
            b = bytearray(int(x) for x in template.split())
            b[:8 * len(values)] = struct.pack(f"<{len(values)}Q", *values)
            return " ".join(str(x) for x in b)

        def fill(name, lines):
            kv = OrderedDict(l.split("=", 1) if "=" in l else (l, None) for l in lines)
            def put(k, v):
                kv[k] = str(v)
            m = re.fullmatch(rf"({'|'.join(map(re.escape, self.cpus))})\.xc\.0", name)
            if m and self.cpus.index(m.group(1)) < len(self.threads):
                t = self.threads[self.cpus.index(m.group(1))]
                put("_status", t["status"])
                put("regs.integer", regbytes([0] + t["x"][1:32], kv["regs.integer"]))
                put("regs.floating_point", regbytes(self.engine.checkpoint_fp(t["f"][:32]), kv["regs.floating_point"]))
                put("_pc", t["pc"])
                put("_npc", t["pc"] + 4)
            m = re.fullmatch(rf"({'|'.join(map(re.escape, self.cpus))})\.power_state", name)
            if m and self.cpus.index(m.group(1)) < len(self.threads) and self.threads[self.cpus.index(m.group(1))]["status"] != 3:
                put("currState", 2)
                put("prvEvalTick", tick)
            m = re.fullmatch(rf"({'|'.join(map(re.escape, self.cpus))})\.isa", name)
            if m and self.cpus.index(m.group(1)) < len(self.threads) and self.threads[self.cpus.index(m.group(1))]["status"] != 3:
                t = self.threads[self.cpus.index(m.group(1))]
                misc = cpu0_misc.split()
                # The threads ran floating point, so FS is dirty (and SD set).
                misc[MISCREG_STATUS] = str(int(misc[MISCREG_STATUS]) | 0x8000000000006000)
                misc[MISCREG_FFLAGS] = str(t["fcsr"] & 31)
                misc[MISCREG_FRM] = str((t["fcsr"] >> 5) & 7)
                put("miscRegFile", " ".join(misc))
            m = re.fullmatch(rf"{re.escape(wl)}\.fdarray\.Entry([12])", name)
            if m and "_fileOffset" in kv:
                put("_fileOffset", int(kv["_fileOffset"]) + len(self.out[int(m.group(1))]))
            if name == "root.globals":
                put("curTick", tick)
            if name == "system":
                for t in self.threads:
                    put(f"childClearTid_{t['cpu']}", t["clear_tid"])
                put("futexWaiters", len(self.futex))
                put("futexAddr", " ".join(str(w[0]) for w in self.futex))
                put("futexTgid", " ".join("100" for _ in self.futex))
                put("futexContext", " ".join(str(self.threads[w[1]]["cpu"]) for w in self.futex))
                put("futexMask", " ".join(str(w[2]) for w in self.futex))
            if name == wl:
                for k in ("brkPoint", "stackMin", "mmapEnd", "stackSize", "nextThreadStackBase"):
                    put(k, self.mem[k])
            if name == f"{wl}.vmalist":
                put("size", len(self.vmas))
            if name == f"{wl}.ptable":
                put("size", len(self.ptable))
            if name == "system.workload.mempools.pool0.free_list":
                put("size", len(self.free))
            return [k if v is None else f"{k}={v}" for k, v in kv.items()]

        out = []
        for name, lines in sections:
            if family.match(name):
                continue
            out.append(f"[{name}]")
            out += fill(name, lines)
            out.append("")
            if name == f"{wl}.vmalist":
                for i, v in enumerate(self.vmas):
                    if v["fd"] is not None:
                        raise Stop("file-backed VMA at a checkpoint is not exported")
                    out += [f"[{wl}.vmalist.Vma{i}]", f"name={v['name']}", f"addrRangeStart={v['start']}",
                            f"addrRangeEnd={v['end']}", ""]
            if name == f"{wl}.ptable":
                for i, (va, pa) in enumerate(self.ptable.items()):
                    out += [f"[{wl}.ptable.Entry{i}]", f"vaddr={va}", f"paddr={pa}", "flags=0", ""]
            if name == "system.workload.mempools.pool0.free_list":
                for i, (b, n) in enumerate(self.free):
                    out += [f"[system.workload.mempools.pool0.free_list.free{i}]", f"base={b}", f"size={n}", ""]
        extra = [k for k in self.fds if k > 2]
        if extra:
            raise Stop(f"open files at a checkpoint are not exported: {extra}")
        with open(f"{out_dir}/m5.cpt", "w") as f:
            f.write("\n".join(out) + "\n")
        name = self.cpt["system.physmem.store0"]["filename"]
        view = memoryview(self.phys)
        if raw and self.base is not None and not full:
            # An overlay on the raw image this run started from (gem5 maps it copy-on-write and
            # writes these pages over it): the pages that differ from it, and a zero page for each
            # of its pages that has been freed (gem5 zeroes a freed page; a later one starts zero).
            base_path, base = self.base
            zero = bytes(PAGE)
            mapped = set(self.ptable.values())
            with open(f"{out_dir}/{name}", "wb") as f:
                f.write(b"DIOLOVL1" + struct.pack("<Q", len(base_path.encode())) + base_path.encode())
                for pa in sorted(mapped):
                    if view[pa:pa + PAGE] != base[pa:pa + PAGE]:
                        f.write(struct.pack("<Q", pa))
                        f.write(view[pa:pa + PAGE])
                for pa in sorted(self.base_pages - mapped):
                    if base[pa:pa + PAGE] != zero:
                        f.write(struct.pack("<Q", pa) + zero)
        elif raw:
            # gem5 restores a non-gzip image by mapping it copy-on-write; zero pages stay holes.
            # Only mapped pages hold anything the program can see: unmapped pages were zeroed when
            # freed, or are the pages a clone's initState() took and never mapped.
            with open(f"{out_dir}/{name}", "wb") as f:
                f.truncate(len(self.phys))
                for pa in sorted(self.ptable.values()):
                    f.seek(pa)
                    f.write(view[pa:pa + PAGE])
        else:
            with gzip.open(f"{out_dir}/{name}", "wb", compresslevel=1) as f:
                for at in range(0, len(self.phys), 1 << 24):
                    f.write(view[at:at + (1 << 24)])

    def getdents(self, fd, buf, count):
        host = self.fds[fd]["host"]
        if sys.platform.startswith("linux"):
            out = ctypes.create_string_buffer(count)
            got = ctypes.CDLL(None, use_errno=True).syscall(61, host, out, count)
            if got < 0:
                return -ctypes.get_errno()
            self.vwrite(buf, out.raw[:got])
            return got
        # Elsewhere (a prototype on macOS): the entries in the host's order, from where the last call stopped.
        e = self.fds[fd]
        names = e.setdefault("entries", [".", ".."] + sorted(os.listdir(self.host_path(e["name"]))))
        data = bytearray()
        while e.get("next", 0) < len(names):
            name = names[e.get("next", 0)].encode()
            size = (19 + len(name) + 1 + 7) & ~7
            if len(data) + size > count:
                break
            e["next"] = e.get("next", 0) + 1
            data += struct.pack("<QqHB", 1, e["next"], size, 4) + name + bytes(size - 19 - len(name))
        self.vwrite(buf, bytes(data))
        return len(data)

    def wake(self, addr, count, mask):
        woken = 0
        for w in list(self.futex):
            if woken >= count:
                break
            if w[0] == addr and w[2] & mask:
                self.futex.remove(w)
                self.threads[w[1]]["status"] = 0
                woken += 1
        return woken

    def save_regs(self):
        return self.engine.save_regs()

    def load_regs(self, t):
        self.engine.load_regs(t)

    def run(self, slice_blocks=4_000_000):
        engine = self.engine
        stop = {}

        def on_trap(why):
            stop.update(why=why, pc=engine.pc(), thread=self.cur)
            engine.stop()

        def on_ecall():
            try:
                a = [engine.x(10 + i) for i in range(6)]
                num = engine.x(17)
                r = self.syscall(num, a)
                if self.syslog is not None:
                    self.syslog.append(f"{num} {' '.join(hex(x) for x in a[:4])} -> {r}\n")
                engine.set_x(10, r & (2 ** 64 - 1))
                if self.switch:
                    engine.stop()
            except Stop as s:
                on_trap(str(s))

        def on_custom(pc, word):
            if word & 0x7f == 0x73:
                # Host time would make every run differ: count reads instead.
                self.counter += 1000
                rd = (word >> 7) & 31
                if rd:
                    engine.set_x(rd, self.counter)
                engine.set_pc(pc + 4)
                return
            try:
                if word & 0x7f == 0x0b:
                    # Before any RoCC path; the operands are registers, not memory.
                    rs2 = engine.x((word >> 20) & 31)
                    due = self.event(word, rs2)
                    engine.set_pc(pc + 4)
                    if due:
                        self.checkpoints += 1
                        raise Stop("checkpoint")
                    return
                if word & 0x7000 == 0:
                    func = word >> 25
                    engine.set_pc(pc + 4)
                    if func == 0x30:
                        engine.set_x(10, self.init_param)
                        return
                    if func in (0x40, 0x42, 0x5a, 0x5b):
                        return
                    if func == 0x43:
                        self.checkpoints += 1
                        raise Stop("checkpoint")
                    raise Stop(f"m5 op {func:#x}")
                rs1 = engine.x((word >> 15) & 31)
                rs2 = engine.x((word >> 20) & 31)
                hart = self.threads[self.cur]["cpu"]
                if hart != self.wired_hart:
                    raise Stop(f"illegal instruction: RoCC on hart {hart}")
                rd = ctypes.c_uint64(0)
                answered = self.lib.ffg_issue(self.gemmini, word, rs1, rs2, hart, ctypes.byref(rd))
                self.rocc += 1
                if word & 0x4000 and (word >> 7) & 31:
                    if not answered:
                        raise Stop(f"rocc {word:#010x} expected an answer")
                    engine.set_x((word >> 7) & 31, rd.value)
                engine.set_pc(pc + 4)
            except Stop as s:
                stop["why"] = str(s)
                stop["pc"] = pc
                stop["thread"] = self.cur
                engine.stop()

        engine.prepare(on_ecall, on_custom, on_trap)
        t0 = time.monotonic()
        if not getattr(self, "_started", False):
            self._started = True
            self.cur = next(i for i, t in enumerate(self.threads) if t["status"] == 0)
            self.load_regs(self.threads[self.cur])
            self.switches = 0
            # Why a hart's turn ended: its time slice ran out, or a syscall asked for a switch.
            self.preempts = self.yields = 0
        while not stop:
            t = self.threads[self.cur]
            self.switch = False
            try:
                engine.run(t["pc"], slice_blocks)
            except EngineError as e:
                stop.update(why=str(e), pc=engine.pc(), thread=self.cur)
                break
            t.update(self.save_regs())
            if stop:
                break
            if self.switch:
                self.yields += 1
            else:
                self.preempts += 1
            ready = [i for i, x in enumerate(self.threads) if x["status"] == 0]
            if not ready:
                stop["why"] = "deadlock: no runnable thread"
                break
            later = [i for i in ready if i > self.cur] + [i for i in ready if i <= self.cur]
            nxt = later[0]
            if nxt != self.cur:
                self.switches += 1
                self.cur = nxt
                self.load_regs(self.threads[nxt])
        stop["s"] = round(time.monotonic() - t0, 3)
        stop["switches"] = self.switches
        stop["preempts"], stop["yields"] = self.preempts, self.yields
        return stop


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("cpt")
    p.add_argument("--map", action="append", default=[])
    p.add_argument("--init-param", type=int, default=0)
    p.add_argument("--exe", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", help="write each m5_checkpoint as <out>/cpt.<n>")
    p.add_argument("--raw", action="store_true",
                   help="write memory as a sparse raw image gem5 maps copy-on-write, or as an overlay on CHECKPOINT's when that is raw")
    p.add_argument("--full", action="store_true", help="with --raw: write whole images, not overlays on CHECKPOINT's")
    p.add_argument("--first", action="store_true", help="end at the first m5_checkpoint once it is written")
    p.add_argument("--wired-hart", type=int, default=0, help="the only hart that may issue RoCC commands")
    p.add_argument("--fault-log", help="write the Gemmini model faults to FILE as JSON")
    p.add_argument("--checkpoint-at", type=parse_markers, metavar="S|S.L,...",
                   help="also write a checkpoint when the coordinator's step S or layer L of step S event retires")
    a = p.parse_args(argv)
    if a.checkpoint_at and not a.out:
        p.error("--checkpoint-at needs --out")
    m = Machine(a.cpt, dict(x.split("=", 1) for x in a.map), a.init_param, a.exe, a.config, a.wired_hart)
    m.pending = list(a.checkpoint_at or [])
    written = []
    while True:
        stop = m.run()
        if stop.get("why") != "checkpoint" or not a.out:
            break
        t = time.monotonic()
        n = m.checkpoints - 1
        m.export(a.cpt, f"{a.out}/cpt.{n}", tick_advance=10**12 * (n + 1), raw=a.raw, full=a.full)
        print(f"DIOLLAMA checkpoint {n} written in {time.monotonic() - t:.1f}s (ran {stop['s']}s; "
              f"{stop['switches']} switches, {stop['preempts']} slice ends, {stop['yields']} syscall yields)", flush=True)
        if m.hit is not None:
            written.append(f"{marker_name(m.hit)}=cpt.{n}")
            m.hit = None
        if a.first:
            break
    if m.syslog is not None:
        Path(os.environ["DIOLLAMA_FF_SYSLOG"]).write_text("".join(m.syslog))
    ok = stop.get("why") in ("m5 op 0x21", "exit_group 0", "all threads exited") or (a.first and m.checkpoints > 0)
    faults = m.lib.ffg_faults(m.gemmini)
    if a.fault_log:
        Path(a.fault_log).write_text(json.dumps(m.fault_log(), indent=1) + "\n")
    print(f"DIOLLAMA fastforward {'done' if ok and not faults else 'failed'}: {stop.get('why')}; "
          f"{m.checkpoints} checkpoints, {m.rocc} RoCC commands, {sum(m.events.values())} events, {faults} Gemmini faults, "
          f"{m.engine.missed_hooks} missed hooks "
          f"{m.lib.ffg_last_fault(m.gemmini).decode()}", flush=True)
    if not ok:
        sys.stderr.write(m.out[2][-2000:].decode(errors="replace"))
    if a.checkpoint_at:
        print(f"DIOLLAMA checkpoint-at wrote {', '.join(written) or 'nothing'}", flush=True)
        if m.pending and not (a.first and m.checkpoints > 0):
            sys.stderr.write(f"DIOLLAMA checkpoint-at: never reached: {','.join(map(marker_name, m.pending))}\n")
            return 1
    return 0 if ok and not faults else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
