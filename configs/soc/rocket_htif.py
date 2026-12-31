"""Testchipip boot, timed mailbox reads and functional FESVR console."""
import hashlib
import struct
import sys
from pathlib import Path

import m5
from m5.objects import Clint, PMAChecker, SimpleMemory, SnoopFilter, SystemXBar
from m5.params import AddrRange

POLL = 290000  # Console service quantum, not the interval between bus Gets.
TRANSFER = 310000
ROM_SHA256 = "8b2fe5114488eba0e04c788312e734804d01db980a6e3d4be01ea6afe964f4ab"


def configure(system):
    system.workload.auto_reset_vect = False
    system.workload.reset_vect = 0x10040
    system.l2cache.addr_ranges = [
        AddrRange(0, 0x4000), AddrRange(0x5000, 0x10000),
        AddrRange(0x20000, 0x2000000), AddrRange(0x200c000, 2**64 - 1)]
    system.rom = SimpleMemory(range=AddrRange(0x10000, size=65536), latency="1ns")
    system.scr = SimpleMemory(range=AddrRange(0x4000, size=4096), latency="1ns")
    system.clint = Clint(pio_addr=0x2000000, num_threads=1, pio_latency="1ns")
    system.rombus = SystemXBar(frontend_latency=0, forward_latency=0,
                              response_latency=0, header_latency=0,
                              snoop_filter=SnoopFilter(lookup_latency=0))
    system.rombus.cpu_side_ports = system.l2bus.mem_side_ports
    system.rom.port = system.rombus.mem_side_ports
    system.scr.port = system.l2bus.mem_side_ports
    system.clint.pio = system.l2bus.mem_side_ports
    system.cpu[0].mmu.pma_checker = PMAChecker(uncacheable=[
        AddrRange(0x4000, size=4096), AddrRange(0x2000000, size=0xc000)])


def mailboxes(binary):
    raw = Path(binary).read_bytes()
    if raw[:6] != b"\x7fELF\x02\x01":
        raise ValueError("expected little-endian ELF64")
    start, = struct.unpack_from("<Q", raw, 40)
    size, count = struct.unpack_from("<HH", raw, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", raw, start + i * size)
                for i in range(count)]
    result = {}
    for section in sections:
        if section[1] != 2:  # SHT_SYMTAB
            continue
        strings = sections[section[6]]
        table = raw[strings[4]:strings[4] + strings[5]]
        for pos in range(section[4], section[4] + section[5], section[9]):
            name, _, _, index, address, _ = struct.unpack_from("<IBBHQQ", raw, pos)
            key = table[name:table.index(b"\0", name)]
            if index and key in (b"tohost", b"fromhost"):
                if key in result or address % 8 or not 0x80000000 <= address <= 0xfffffff8:
                    raise ValueError("invalid HTIF symbol")
                result[key] = address
    if len(set(result.values())) != 2:
        raise ValueError("expected distinct HTIF mailboxes")
    return result[b"tohost"], result[b"fromhost"]


def serve(system, binary, align):
    proxy = system.physProxy
    image = bytes.fromhex(Path(__file__).with_name("rocket_bootrom.hex").read_text())
    if hashlib.sha256(image).hexdigest() != ROM_SHA256:
        raise ValueError("wrong boot ROM")
    proxy.write(0x10000, image)
    proxy.write(0x4000, (0x80000000).to_bytes(8, "little"))
    if proxy.read(0x10000, len(image)) != image:
        raise RuntimeError("ROM readback failed")
    tohost, fromhost = mailboxes(binary)
    out = Path(m5.options.outdir)

    def load(addr):
        return int.from_bytes(proxy.read(addr, 8), "little")

    def store(addr, value):
        proxy.write(addr, value.to_bytes(8, "little"))
        if load(addr) != value:
            raise RuntimeError("HTIF mailbox write failed")

    def step(ticks):
        start = m5.curTick()
        event = m5.simulate(ticks)
        if event.getCause() == "rocket start pc":
            align()
            # The drain takes time. Keep the console on its original grid.
            event = m5.simulate((start - m5.curTick()) % ticks or ticks)
        if event.getCause() != "simulate() limit reached":
            raise RuntimeError(event.getCause())

    with (out / "guest.bin").open("xb") as guest, (out / "htif.tsv").open("x") as log:
        def record(op, value):
            print(m5.curTick(), op, value, sep="\t", file=log, flush=True)

        print("tick\toperation\tvalue", file=log)
        record("tohost", hex(tohost))
        record("fromhost", hex(fromhost))
        while m5.curTick() < 200000000000:
            step(POLL)
            cmd = system.l2cache.htifCommand()
            if not cmd:
                continue
            record("request", hex(cmd))
            # A functional snoop may see the store before retirement.
            step(TRANSFER)
            if load(tohost) != cmd or cmd >> 48:
                raise RuntimeError("unstable or unsupported HTIF request")
            store(tohost, 0)
            if cmd & 1:
                record("exit", cmd >> 1)
                if cmd != 1:
                    raise RuntimeError(f"HTIF exit {cmd >> 1}")
                print(f"Exiting @ tick {m5.curTick()} because HTIF (code 0)")
                return
            if cmd % 8 or not 0x80000000 <= cmd <= 0xffffffc0:
                raise RuntimeError("invalid syscall block")
            block = proxy.read(cmd, 64)
            call, fd, buf, size = struct.unpack_from("<QQQQ", block)
            if (call != 64 or fd not in (1, 2) or size > 1048576 or
                    not 0x80000000 <= buf <= 0x100000000 - size or load(fromhost)):
                raise RuntimeError("unsupported HTIF syscall")
            data = proxy.read(buf, size)
            guest.write(data)
            sys.stdout.write(data.decode("ascii"))
            proxy.write(cmd, size.to_bytes(8, "little") + block[8:])
            step(TRANSFER)
            store(fromhost, 1)
            system.l2cache.resumeHtif()
            record("write", size)
        raise RuntimeError("no HTIF exit by tick cap")
