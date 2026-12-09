#!/usr/bin/env python3
"""Run short RV64GC programs through both fast-forward engines."""
import ctypes
import itertools
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastforward import LibriscvEngine, UnicornEngine

BASE = 0x10000
PAGE = 4096


def cases():
    for fmt, (one, half_ulp, three, nan, snan, infinity, smallest) in enumerate((
        (0x3f800000, 0x33800000, 0x40400000, 0x7fc12345, 0x7f812345, 0x7f800000, 1),
        (0x3ff0000000000000, 0x3ca0000000000000, 0x4008000000000000,
         0x7ff8123456789abc, 0x7ff0123456789abc, 0x7ff0000000000000, 1),
    )):
        def box(v):
            return v if fmt else v | 0xffffffff00000000

        for op, name in zip((0x43, 0x47, 0x4b, 0x4f), ("fmadd", "fmsub", "fnmsub", "fnmadd")):
            for rm in range(5):
                for dynamic in (False, True):
                    w = op | (fmt << 25) | (1 << 15) | (2 << 20) | (3 << 27) | (4 << 7)
                    w |= (7 if dynamic else rm) << 12
                    # For a result just below 1.0, the local ULP is half as large.
                    half = half_ulp - ((1 << (52 if fmt else 23)) if op in (0x47, 0x4b) else 0)
                    frm = rm if dynamic else (rm + 1) % 5
                    yield f"{name}.{fmt}.rm{rm}.dynamic{int(dynamic)}", w, tuple(map(box, (one, one, half))), frm << 5

        for name, funct, rm, ops in (
            ("fadd.nan", 0, 0, (nan, one)),
            ("fadd.snan", 0, 0, (snan, one)),
            ("fmin.snan", 5, 0, (snan, one)),
            ("fmax.snan", 5, 1, (snan, one)),
            ("fmin.two_nan", 5, 0, (nan, snan)),
            ("fmax.two_nan", 5, 1, (nan, snan)),
            ("fmin.signed_zero", 5, 0, (0, 1 << (63 if fmt else 31))),
            ("fmax.signed_zero", 5, 1, (0, 1 << (63 if fmt else 31))),
            ("fdiv.inexact", 3, 0, (one, three)),
            ("fdiv.zero", 3, 0, (one, 0)),
            ("fdiv.subnormal", 3, 0, (smallest, three)),
            ("fdiv.negative", 3, 2, (one | (1 << (63 if fmt else 31)), three)),
            ("fsqrt.inexact", 11, 0, (three,)),
            ("fsqrt.negative", 11, 0, (one | (1 << (63 if fmt else 31)),)),
        ):
            w = ((funct * 4 + fmt) << 25) | (int(len(ops) == 2) * 2 << 20) | (1 << 15) | (rm << 12) | (4 << 7) | 0x53
            yield f"{name}.{fmt}", w, tuple(map(box, ops)), 0

        sign = 1 << (63 if fmt else 31)
        biggest = infinity - 1
        for dest, rm, src in itertools.product(range(4), (0, 1, 4),
                                                (nan, infinity, smallest, three, biggest, biggest | sign)):
            w = ((0x60 + fmt) << 25) | (dest << 20) | (1 << 15) | (rm << 12) | (4 << 7) | 0x53
            yield f"fcvt.{fmt}.int{dest}.rm{rm}.{src:x}", w, (box(src),), 0

    fadd_s = (2 << 20) | (1 << 15) | (4 << 7) | 0x53
    yield "fadd.s.boxed", fadd_s, (0xffffffff3f800000, 0xffffffff3f800000), 0
    yield "fadd.s.unboxed", fadd_s, (0x3f800000, 0xffffffff3f800000), 0
    yield "fmv.x.d.raw_box", (0x71 << 25) | (1 << 15) | (4 << 7) | 0x53, (0xffffffff3f800000,), 0
    yield "fmv.x.d.raw_double_subnormal", (0x71 << 25) | (1 << 15) | (4 << 7) | 0x53, (1,), 0
    yield "fadd.s.sticky_flags", fadd_s, (0xffffffff3f800000, 0xffffffff3f800000), 0x1f


def main():
    library = ctypes.CDLL(os.environ["DIOLLAMA_FFG_LIBRARY"])
    for_stop = ctypes.c_void_p
    library.ffs_arm.argtypes = [for_stop, ctypes.c_uint64]
    library.ffs_arm.restype = None
    programs = list(cases())
    memory = (ctypes.c_uint8 * PAGE)()
    for i, (_, word, _, _) in enumerate(programs):
        struct.pack_into("<II", memory, i * 8, word, 0x00118193)  # addi x3, x3, 1: budget canary
    probe = BASE + len(programs) * 8
    struct.pack_into("<I", memory, probe - BASE, (0x71 << 25) | (4 << 15) | (4 << 7) | 0x53)

    def page(va):
        return 0 if va == BASE else None

    ptr = ctypes.addressof(memory)
    engines = (UnicornEngine(page, ptr, PAGE, [], library, 1), LibriscvEngine(page, ptr, 1))

    def unexpected(*detail):
        raise AssertionError(detail)

    for engine in engines:
        engine.prepare(unexpected, unexpected, unexpected)
    mismatches = representation_only = round_trips = boxing_failures = 0
    # Independent F/D 2.2 expectations where the Unicorn oracle disagrees.
    spec_results = {
        "fmin.snan.0": (0, 0xffffffff3f800000, 0x10),
        "fmax.snan.0": (0, 0xffffffff3f800000, 0x10),
        "fmin.snan.1": (0, 0x3ff0000000000000, 0x10),
        "fmax.snan.1": (0, 0x3ff0000000000000, 0x10),
        "fadd.s.unboxed": (0, 0xffffffff7fc00000, 0),
    }
    checked_spec = set()
    for i, (name, word, operands, fcsr) in enumerate(programs):
        pc = BASE + i * 8
        initial = {"pc": pc, "x": [0] * 32, "f": [0, *operands, *([0] * (31 - len(operands)))], "fcsr": fcsr}
        results, snapshots = [], []
        for engine in engines:
            engine.load_regs(initial)
            engine.run(pc, 0)
            state = engine.save_regs()
            if state["pc"] != pc + 4 or state["x"][3] != 0:
                raise AssertionError((type(engine).__name__, name, hex(state["pc"]), state["x"][3]))
            results.append((state["x"][4], state["f"][4], state["fcsr"]))
            snapshots.append(state)
        if name in spec_results:
            if results[1] != spec_results[name]:
                raise AssertionError((name, "libriscv F/D 2.2", results[1], spec_results[name]))
            checked_spec.add(name)
        if results[0] != results[1]:
            mismatches += 1
            u, r = results
            # The case encoded a single result, not a double subnormal with these bits.
            single_result = (word >> 25 & 1) == 0 and not name.startswith(("fmv.", "fcvt."))
            same_guest_result = single_result and r == (u[0], u[1] | 0xffffffff00000000, u[2])
            boxing_ok = True
            if same_guest_result:
                for producer, saved in zip(engines, snapshots):
                    saved["f"] = producer.checkpoint_fp(saved["f"])
                    for consumer in engines:
                        consumer.load_regs(saved)
                        consumer.run(probe, 0)
                        if consumer.x(4) == r[1]:
                            round_trips += 1
                        else:
                            boxing_ok = False
                            boxing_failures += 1
                            print(name, type(producer).__name__, type(consumer).__name__,
                                  f"checkpoint boxing FAIL: {consumer.x(4):#x} != {r[1]:#x}")
                representation_only += boxing_ok
            print(name, "unicorn=" + "/".join(f"{v:x}" for v in results[0]),
                  "libriscv=" + "/".join(f"{v:x}" for v in results[1]),
                  "single-register representation only" if same_guest_result and boxing_ok else "")
    print(f"FP cases={len(programs)} differences={mismatches} representation_only={representation_only}; "
          "single-instruction budget passed")
    print(f"Checkpoint boxing: {round_trips} producer/consumer round trips passed, {boxing_failures} failed")
    if checked_spec != spec_results.keys():
        raise AssertionError(("missing F/D 2.2 cases", spec_results.keys() - checked_spec))
    print(f"RISC-V F/D 2.2 expectations: {len(checked_spec)} passed")
    budget_tests(library)
    boxing_test(library)
    remap_test()
    return int(mismatches != 0)


def budget_tests(library):
    memory = (ctypes.c_uint8 * PAGE)()
    # c.addi x3,1; custom-0; ecall; rdcycle; custom-3; addi x3,x3,1; jal x0,0
    custom_word, rocc_word, counter_word = 0x300b, 0x7b, 0xc0002273
    struct.pack_into("<HIIIIII", memory, 0, 0x0185, custom_word, 0x73, counter_word,
                     rocc_word, 0x00118193, 0x6f)
    page = {BASE: 0}.get
    ptr = ctypes.addressof(memory)
    count = 0
    boundaries = ((2, 1, ""), (6, 1, "c"), (10, 1, "ce"),
                  (14, 1, "cet"), (18, 1, "cetr"), (22, 2, "cetr"))
    sites = [(BASE + 2, custom_word), (BASE + 10, counter_word), (BASE + 14, rocc_word)]
    events_by_word = {custom_word: "c", rocc_word: "r", counter_word: "t"}
    for budget, expected in enumerate(boundaries, 1):
        u = UnicornEngine(page, ptr, PAGE, sites, library, budget)
        r = LibriscvEngine(page, ptr, budget)
        for engine in (u, r):
            events = []

            def ecall():
                events.append("e")

            def custom(pc, word):
                events.append(events_by_word[word])
                engine.set_pc(pc + 4)

            def trap(why):
                raise AssertionError(why)

            engine.prepare(ecall, custom, trap)
            engine.run(BASE, 0)
            got = engine.pc() - BASE, engine.x(3), "".join(events)
            if got != expected:
                raise AssertionError((type(engine).__name__, budget, got, expected))
            count += 1
    print(f"Exact mixed compressed/custom/ecall budgets: {count} passed")


def boxing_test(library):
    memory = (ctypes.c_uint8 * PAGE)()
    fadd_s = (2 << 20) | (1 << 15) | (4 << 7) | 0x53
    fmv_x_d = (0x71 << 25) | (4 << 15) | (4 << 7) | 0x53
    struct.pack_into("<II", memory, 0, fadd_s, fmv_x_d)
    page, ptr = {BASE: 0}.get, ctypes.addressof(memory)
    u = UnicornEngine(page, ptr, PAGE, [], library, 1)
    r = LibriscvEngine(page, ptr, 1)

    def unexpected(*detail):
        raise AssertionError(detail)

    for engine in (u, r):
        engine.prepare(unexpected, unexpected, unexpected)
    initial = {"pc": BASE, "x": [0] * 32, "f": [0, 0xffffffff3f800000, 0xffffffff3f800000] + [0] * 29,
               "fcsr": 0}
    for producer in (u, r):
        producer.load_regs(initial)
        producer.run(BASE, 0)
        saved = producer.save_regs()
        saved["f"] = producer.checkpoint_fp(saved["f"])
        for consumer in (u, r):
            consumer.load_regs(saved)
            consumer.run(saved["pc"], 0)
            if consumer.x(4) != 0xffffffff40000000:
                raise AssertionError((type(producer).__name__, type(consumer).__name__, hex(consumer.x(4))))
    print("Nonzero single FP result through checkpoint boxing and restore: 4 producer/consumer pairs passed")


def remap_test():
    memory = (ctypes.c_uint8 * (2 * PAGE))()
    # addi x3,x0,1 (and 2): after unmap, VA must fetch from the newly selected PA.
    struct.pack_into("<I", memory, 0, 0x00100193)
    struct.pack_into("<I", memory, PAGE, 0x00200193)
    mapping = {BASE: 0}
    engine = LibriscvEngine(mapping.get, ctypes.addressof(memory), 1)

    def unexpected(*detail):
        raise AssertionError(detail)

    engine.prepare(unexpected, unexpected, unexpected)
    engine.run(BASE, 0)
    if engine.x(3) != 1:
        raise AssertionError(engine.x(3))
    engine.unmap(BASE, PAGE)
    mapping[BASE] = PAGE
    engine.run(BASE, 0)
    if engine.x(3) != 2:
        raise AssertionError(engine.x(3))
    print("External backing remap invalidates executable page lookup")


if __name__ == "__main__":
    sys.exit(main())
