#!/usr/bin/env python3
"""Check the fast-forward shim against recorded gem5 RV64 results."""
import ctypes
import itertools
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastforward import LibriscvEngine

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


def unexpected(*detail):
    raise AssertionError(detail)


def main():
    programs = list(cases())
    lines = Path(__file__).with_name("gem5-fp.tsv").read_text().splitlines()
    expected = {name: tuple(int(v, 16) for v in raw.split("/"))
                for line in lines if not line.startswith("#")
                for name, raw in (line.split("\t"),)}
    if len(programs) != len(expected) or {row[0] for row in programs} != expected.keys():
        raise AssertionError("gem5 fixture does not cover exactly the FP cases")
    memory = (ctypes.c_uint8 * PAGE)()
    for i, (_, word, _, _) in enumerate(programs):
        struct.pack_into("<II", memory, i * 8, word, 0x00118193)  # next instruction must not execute
    engine = LibriscvEngine({BASE: 0}.get, ctypes.addressof(memory), 1)
    engine.prepare(unexpected, unexpected)
    for i, (name, _, operands, fcsr) in enumerate(programs):
        pc = BASE + i * 8
        engine.load_regs({"pc": pc, "x": [0] * 32, "f": [0, *operands] + [0] * (31 - len(operands)),
                          "fcsr": fcsr})
        engine.run(pc)
        state = engine.save_regs()
        got = (state["x"][4], state["f"][4], state["fcsr"])
        if got != expected[name] or state["pc"] != pc + 4 or state["x"][3] != 0:
            raise AssertionError((name, got, expected[name], state["pc"], state["x"][3]))
    print(f"FP vs gem5: {len(programs)} passed")
    budget_tests()
    boxing_test()
    remap_test()


def budget_tests():
    memory = (ctypes.c_uint8 * PAGE)()
    # c.addi x3,1; custom-0; ecall; rdcycle; custom-3; addi x3,x3,1; jal x0,0
    custom_word, rocc_word, counter_word = 0x300b, 0x7b, 0xc0002273
    struct.pack_into("<HIIIIII", memory, 0, 0x0185, custom_word, 0x73, counter_word,
                     rocc_word, 0x00118193, 0x6f)
    boundaries = ((2, 1, ""), (6, 1, "c"), (10, 1, "ce"),
                  (14, 1, "cet"), (18, 1, "cetr"), (22, 2, "cetr"))
    events_by_word = {custom_word: "c", rocc_word: "r", counter_word: "t"}
    for budget, expected in enumerate(boundaries, 1):
        engine = LibriscvEngine({BASE: 0}.get, ctypes.addressof(memory), budget)
        events = []

        def custom(pc, word):
            events.append(events_by_word[word])
            engine.set_pc(pc + 4)

        engine.prepare(lambda: events.append("e"), custom)
        engine.run(BASE)
        got = engine.pc() - BASE, engine.x(3), "".join(events)
        if got != expected:
            raise AssertionError((budget, got, expected))
    print(f"Exact mixed compressed/custom/ecall budgets: {len(boundaries)} passed")


def boxing_test():
    memory = (ctypes.c_uint8 * PAGE)()
    fadd_s = (2 << 20) | (1 << 15) | (4 << 7) | 0x53
    fmv_x_d = (0x71 << 25) | (4 << 15) | (4 << 7) | 0x53
    struct.pack_into("<II", memory, 0, fadd_s, fmv_x_d)
    page, ptr = {BASE: 0}.get, ctypes.addressof(memory)
    producer, consumer = (LibriscvEngine(page, ptr, 1) for _ in range(2))
    for engine in (producer, consumer):
        engine.prepare(unexpected, unexpected)
    producer.load_regs({"pc": BASE, "x": [0] * 32, "f": [0, 0xffffffff3f800000, 0xffffffff3f800000] + [0] * 29,
                        "fcsr": 0x1f})
    producer.run(BASE)
    saved = producer.save_regs()
    consumer.load_regs(saved)
    consumer.run(saved["pc"])
    if consumer.x(4) != 0xffffffff40000000 or consumer.save_regs()["fcsr"] != 0x1f:
        raise AssertionError((hex(consumer.x(4)), consumer.save_regs()["fcsr"]))
    print("FP boxing and FCSR preserved across register save/restore")


def remap_test():
    memory = (ctypes.c_uint8 * (2 * PAGE))()
    # addi x3,x0,1 (and 2): after unmap, VA must fetch from the newly selected PA.
    struct.pack_into("<I", memory, 0, 0x00100193)
    struct.pack_into("<I", memory, PAGE, 0x00200193)
    mapping = {BASE: 0}
    engine = LibriscvEngine(mapping.get, ctypes.addressof(memory), 1)

    engine.prepare(unexpected, unexpected)
    engine.run(BASE)
    if engine.x(3) != 1:
        raise AssertionError(engine.x(3))
    engine.unmap(BASE, PAGE)
    mapping[BASE] = PAGE
    engine.run(BASE)
    if engine.x(3) != 2:
        raise AssertionError(engine.x(3))
    print("External backing remap invalidates executable page lookup")


if __name__ == "__main__":
    sys.exit(main())
