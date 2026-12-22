/* Gemmini scheduling contracts at the command and memory trace boundary. */
#include "npu/StandaloneHost.h"
#include "npu/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/Emitter.h"
#include "npu/runtime/EventSelect.h"
#include "npu/runtime/Reservations.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;

namespace
{
constexpr uint64_t ONE = 0x3f800000ull << 32;
constexpr uint32_t ACC = 1u << 31;
constexpr uint32_t ACCUMULATE = 1u << 30;
constexpr uint64_t WS = ONE | 1u << 16 | 4;
constexpr uint64_t OS = ONE | 1u << 16;
constexpr uint64_t LD = ONE | 1u << 8 | 1;

uint64_t tile(uint32_t local, uint64_t cols = 1, uint64_t rows = 1)
{
    return rows << 48 | cols << 32 | local;
}

NpuConfig d16()
{
    NpuConfig c;
    c.isa_revision      = IsaRevision::GemminiAisaV1;
    c.input_bits        = 8;
    c.array_output_bits = 20;
    c.accumulator_bits  = 32;
    c.dim               = 16;
    c.spad_banks        = 4;
    c.spad_bank_rows    = 4096;
    c.acc_banks         = 2;
    c.acc_rows          = 1024;
    c.dma_max_bytes     = 64;
    c.dma_bus_bits      = 128;
    return c;
}

GemminiTiming timing()
{
    GemminiTiming t;
    t.clock                  = Clock{1000};
    t.rs_entries_load        = 8;
    t.rs_entries_execute     = 16;
    t.rs_entries_store       = 4;
    t.dma_requests_in_flight = 16;
    t.config_cycles          = 1;
    t.ex_in_flight           = 5;
    t.ex_min_rows            = 4;
    t.ex_latency_cycles      = 10;
    return t;
}

template<class T>
void expect(const char *what, const T &actual, const T &expected)
{
    if (actual != expected) {
        std::cerr << "FAIL " << what << ": got " << actual << ", expected " << expected << '\n';
        std::exit(1);
    }
}

struct Rig final : TraceSink
{
    StandaloneHost host;
    GemminiDevice device;
    Tick at = 0;
    uint64_t id = 0;
    std::vector<CommandEvent> commands;
    std::vector<MemoryEvent> writes;
    std::string order;

    explicit Rig(Tick latency = 100) : host(65536, latency), device(host, d16(), timing())
    {
        host.attach(device);
        device.set_trace(this);
    }

    uint64_t cmd(uint32_t funct, uint64_t rs1, uint64_t rs2)
    {
        RawCommand c;
        c.command_id = ++id;
        c.instruction = funct << 25 | 1u << 13 | 1u << 12 | 0x7b;
        c.rs1 = rs1;
        c.rs2 = rs2;
        host.issue(c, at);
        return id;
    }

    void run()
    {
        host.run();
        for (const auto &f : host.faults)
            std::cerr << f.reason << '\n';
        expect("no faults", host.faults.empty(), true);
        expect("quiescent", device.quiescent(), true);
    }

    void command(const CommandEvent &e) override
    {
        commands.push_back(e);
        if (e.tick == 15000) {
            if (e.stage == Stage::Accepted && e.parent_id == 7)
                order += std::string("feed:") + e.name + " ";
            if (e.stage == Stage::Issued && e.command_id == 5)
                order += std::string("slot:") + e.name;
        }
    }

    void memory(const MemoryEvent &e) override
    {
        if (e.op != MemoryOp::Write)
            return;
        if (!e.done)
            writes.push_back(e);
        if (e.tick == 15000 && e.command_id == 3)
            order += std::string(e.done ? "ack:" : "put:") + std::to_string(e.address) + " ";
    }

    Tick tick(uint64_t command_id, Stage stage = Stage::Retired) const
    {
        for (const auto &e : commands)
            if (e.command_id == command_id && e.stage == stage)
                return e.tick;
        throw std::logic_error("missing event for command " + std::to_string(command_id));
    }
};

void emitter_field_coverage()
{
    using S = FieldSource;
    const EmitterSpec missing_rows{{
        {isa::Funct::Mvin, EmissionKind::Plain,
         {{"dram_addr", S::Derived}, {"local_addr", S::Derived}, {"cols", S::Derived}}},
    }};
    expect("MVIN without rows source", validate(missing_rows), false);

    // A duplicate cannot supply the missing field, even when counts match.
    const EmitterSpec duplicate_cols{{
        {isa::Funct::Mvin, EmissionKind::Plain,
         {{"dram_addr", S::Derived}, {"local_addr", S::Derived},
          {"cols", S::Derived}, {"cols", S::Constant}}},
    }};
    expect("MVIN with duplicate cols", validate(duplicate_cols), false);

    auto extended = command_fields;
    const std::initializer_list<std::string_view> names =
        {"dram_addr", "local_addr", "cols", "rows", "new_field"};
    for (auto &row : extended)
        if (row.funct == isa::Funct::Mvin)
            row.names = names;
    expect("LOOP_WS sources", validate(emission::loop_ws), true);
    expect("LOOP_CONV sources", validate(emission::loop_conv), true);
    expect("LOOP_WS needs new MVIN source", validate(emission::loop_ws, extended), false);
    expect("LOOP_CONV needs new MVIN source", validate(emission::loop_conv, extended), false);
}

void conv_capacity_fault_preserves_slot()
{
    Rig r;
    r.host.write_bytes(4096, {3});
    r.host.write_bytes(8192, {7});
    r.cmd(0, LD, 1);
    r.cmd(2, 4096, tile(0));             // Only the first SPAD half holds input.
    r.cmd(0, WS, 1ull << 48);
    r.cmd(0, 2, ONE | 1);

    // A 1x1 kernel over 32x32 pixels needs 1024 rows in a 512-row ACC half.
    constexpr uint64_t side = 32;
    constexpr uint64_t strides = 1ull << 48 | 1ull << 32 | 1ull << 16;
    r.cmd(16, 1ull << 48 | 1ull << 32 | side << 16 | 1, 1ull << 32 | side);
    r.cmd(17, 1ull << 48, 1ull << 48 | 1);
    r.cmd(18, strides, 0);
    r.cmd(19, side << 48 | 1, strides | side);
    r.cmd(20, 8192, 12288);
    r.cmd(21, 0, 0);                     // Reuse the resident input.
    const auto bad = r.cmd(15, 1, 1);
    r.cmd(19, 1ull << 48 | 1, strides | 1);
    const auto good = r.cmd(15, 1, 1);
    r.host.run();

    expect("conv fault count", r.host.faults.size(), std::size_t{1});
    expect("conv fault parent", r.host.faults.front().command_id, bad);
    expect("conv capacity", r.host.faults.front().reason,
           std::string("LOOP_CONV tile exceeds local memory"));
    expect("conv quiescent", r.device.quiescent(), true);
    expect("conv resident input", int(r.host.read_bytes(12288, 1)[0]), 21);
    expect("conv rejected retirement", r.tick(bad), Tick{0});
    expect("conv valid retirement", r.tick(good), Tick{48000});
    std::vector<Tick> children;
    for (const auto &e : r.commands) {
        if (e.stage != Stage::Retired)
            continue;
        if (e.command_id == bad) {
            expect("conv fault trace", e.faulted, true);
            expect("conv rejected before expansion", e.conv, false);
        }
        if (e.parent_id == good)
            children.push_back(e.tick);
    }
    // CONFIG_LD, MVIN2, PRELOAD, COMPUTE_PRELOADED, MVOUT.
    expect("conv child retirements",
           children == std::vector<Tick>{10000, 17000, 47000, 47000, 48000}, true);
}

void stable_source_order()
{
    for (std::size_t first : {3u, 7u}) {
        EventSelect<int> next;
        next.consider({15, 1, 4, first});
        next.consider({15, 1, 4, 10 - first});
        next.consider({15, 1, 5, 0});   // A younger command owns a lower slot.
        expect("stable source after RS sequence", next.best().value().source, std::size_t{3});
    }
}

void same_tick_order()
{
    Rig r(0);
    r.cmd(0, LD, 64);
    r.cmd(0, 2, ONE | 16);
    r.cmd(3, 4096, tile(128, 16, 3));      // SPAD Puts at edges 13, 14, 15
    r.at = 4000;
    r.cmd(2, 8192, tile(ACC | 256, 16));   // four Get beats hold D through edge 14
    r.at = 9000;
    r.cmd(0, WS, 1ull << 48);              // six ingress edges to the EX slot
    r.cmd(9, 0, 1ull << 32 | 1ull << 16 | 1);
    r.at = 14000;
    r.cmd(8, 0, 0);                        // feed PRELOAD now, COMPUTE one edge later
    r.run();
    expect("same-tick order", r.order,
           std::string("feed:COMPUTE_PRELOADED ack:4096 put:4128 slot:CONFIG"));
}

void ex_lookups()
{
    struct Case {
        uint32_t tag;
        bool gap;
        Tick preload_retire, compute_retire;
        int64_t result;
    };
    // OS: PRELOAD sees A past the first MVIN, so A and D serialize for
    // 32 edges. COMPUTE skips both loads but tests physical row 5: only
    // tag 6 lets it absorb the next PRELOAD (32 instead of 16 edges).
    // At writeback only adjacent RS entries count, and 0x405 != 0x005.
    // Fusion delays the first tag, so the next D sees zero instead of 12.
    constexpr Case cases[] = {
        {0x005, false, 216000, 184000,  9},
        {0x005, true,  184000, 184000, 21},
        {0x006, true,  200000, 200000,  9},
    };
    for (const auto &c : cases) {
        Rig r(100000);                     // keep intervening loads in the RS
        r.host.write_bytes(4096, {3});
        r.cmd(0, LD, 1);
        r.cmd(2, 4096, tile(32));
        r.cmd(0, OS, 1ull << 48);
        r.at = 120000;
        const auto p = r.cmd(6, tile(32), tile(ACC | c.tag));
        r.cmd(2, 8192, tile(4096));
        const auto m = r.cmd(4, tile(32), tile(32));
        if (c.gap)
            r.cmd(2, 8192, tile(4097));
        const auto next = r.cmd(6, tile(ACC | 0x405), tile(ACC | 64));
        const auto last = r.cmd(4, tile(32), tile(32));
        r.run();

        expect("EX first multiply start", r.tick(m, Stage::Issued), Tick{158000});
        expect("EX first preload", r.tick(p), c.preload_retire);
        expect("EX first multiply", r.tick(m), c.compute_retire);
        expect("EX second preload", r.tick(next), Tick{216000});
        expect("EX second multiply", r.tick(last), Tick{216000});
        int64_t row[16];
        r.device.local_memory().read_acc(c.tag, row);
        expect("EX 3 + 3*3", row[0], int64_t{12});
        r.device.local_memory().read_acc(64, row);
        expect("EX D + 3*3", row[0], c.result);
    }
}

void independent_ports()
{
    using namespace diollama::npu::runtime;
    using diollama::npu::runtime::Access;
    Reservations ports;
    const Resource split{2, 0, PortClass::Split};
    const Reservation read{7, split, Access::Read, 5};
    ports.reserve({9, split, Access::ReadModifyWrite, 6});
    expect("probe before future write", ports.probe(read), true);
    expect("probe did not claim read", ports.grant(read), true);
    expect("second read on same bank", ports.grant({7, split, Access::Read, 6}), false);
    expect("RMW needs read port", ports.grant({7, split, Access::ReadModifyWrite, 6}), false);
    expect("failed RMW leaves write free", ports.grant({7, split, Access::Write, 6}), true);
    expect("independent memory", ports.grant({7, {3, 0, PortClass::Split}, Access::Read, 5}), true);
    expect("independent bank", ports.grant({7, {2, 1, PortClass::Split}, Access::Read, 5}), true);
    expect("independent class", ports.grant({7, {2, 0, PortClass::Shared}, Access::Write, 5}), true);
    ports.expire(8);
    expect("expired read", ports.probe(read), true);
    expect("future RMW owns write", ports.probe({9, split, Access::Write, 5}), false);
}

void acc_store_read()
{
    // ZeroWriter starts at 7 and reserves row 5 at 9. At 9 use another
    // row in bank 0 to avoid the RS RAW hazard: RMW owns the whole bank.
    // At 10 and 11 the pending registers block only row 5; 12 is free.
    // Row two retires the store. Each Put trails its read by 11 edges
    // (norm, scale entry, eight scale cycles, writer).
    for (Tick offset = 0; offset <= 3000; offset += 1000) {
        Rig r;
        r.cmd(0, LD, 64);
        r.cmd(0, 2, ONE | 16);
        r.cmd(2, 0, tile(ACC | ACCUMULATE | 5, 16));
        r.at = 3000 + offset;
        const auto store = r.cmd(3, 4096, tile(ACC | (offset ? 5 : 8), 16, 2));
        r.run();

        expect("ACC start", r.tick(store, Stage::Issued), 9000 + offset);
        expect("ACC Put count", r.writes.size(), std::size_t{2});
        const Tick first = offset ? 23000 : 21000;
        expect("ACC first Put", r.writes[0].tick, first);
        expect("ACC second Put", r.writes[1].tick, first + 1000);
        expect("ACC retirement", r.tick(store), Tick(offset ? 13000 : 11000));
    }
}

void spad_write_priority()
{
    // The short PRELOAD takes edges 7..10. ZeroWriter reserves edge 11,
    // exactly when COMPUTE reads row 32. Only bank 0 adds a fifth edge
    // to the four-row WS pass before its ten-cycle tail.
    for (uint32_t dst : {128u, 4096u + 128}) {
        Rig r;
        r.cmd(0, LD, 16);
        r.cmd(0, WS, 1ull << 48);
        r.cmd(6, UINT32_MAX, tile(ACC));
        const auto compute = r.cmd(4, tile(32), UINT32_MAX);
        r.at = 3000;
        r.cmd(2, 0, tile(dst, 16));
        r.run();
        expect("SPAD start", r.tick(compute, Stage::Issued), Tick{11000});
        expect("SPAD retirement", r.tick(compute), Tick(dst == 128 ? 26000 : 25000));
    }
}
} // namespace

int main()
{
    emitter_field_coverage();
    conv_capacity_fault_preserves_slot();
    stable_source_order();
    same_tick_order();
    ex_lookups();
    acc_store_read();
    spad_write_priority();
    independent_ports();
    std::cout << "PASS conv capacity, same-tick order, EX lookups, ACC store reads, SPAD write priority\n";
}
