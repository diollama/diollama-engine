// The two standalone generators both name their first unit unit0. Keep
// their inline functions and input types distinct in the mixed device.
#define diollama_generated round_shift_generated
#include "s2/profile.cc"
#undef diollama_generated
#include "s3/diollama_npu_config.h"
#include "StreamReference.h"
#include "npu/StandaloneHost.h"
#include "npu/profiles/gemmini/GemminiDevice.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <tuple>

using namespace diollama::npu::runtime;

namespace
{
using diollama::npu::runtime::Access;
unsigned seed;
Tick tick;
#define CHECK(x) do { if (!(x)) { \
    std::cerr << "seed=" << seed << " tick=" << tick << " line=" << __LINE__ << ": " #x "\n"; \
    std::exit(1); \
} } while (0)

constexpr auto s3 = "gemmini@0bfe58f13a7920b02531fbfb2738dd9888240b067058785f25cdb5d6b95e36de";
constexpr Tick post_rq = 174;
constexpr Tick rq = post_rq + 6; // four ingress registers, RS and controller FIFO
constexpr uint64_t one = 0x3f800000ull << 32;
using Row = std::array<int64_t, 16>;

struct Stream {
    bool mesh, memory;
    unsigned rows, delay, stall;
    Tick bubble;
    std::vector<uint8_t> input;
    std::vector<std::pair<Tick, RawCommand>> commands;
    uint64_t compute = 0, requant = 0;

    Stream(unsigned kind, std::mt19937 &rng)
        : mesh(kind != 1), memory(kind != 0), rows(4 + rng() % 13),
          delay(1 + rng() % 9), stall(1 + rng() % 4),
          bubble(rq + 5 + stall + rng() % (rows - 3)), input(256)
    {
        for (auto &v : input)
            v = rng();
        auto post = [&](Tick at, unsigned funct, uint64_t a, uint64_t b) {
            RawCommand c{};
            c.command_id = commands.size() + 1;
            c.instruction = funct << 25 | 0xb5307b;
            c.rs1 = a;
            c.rs2 = b;
            commands.emplace_back(at, c);
            return c.command_id;
        };
        auto tile = [](uint32_t addr, uint64_t n) { return n << 48 | 16ull << 32 | addr; };
        post(0, 0, one | 16 << 16 | 1 << 8 | 1, 16);
        post(1, 2, 4096, tile(0, 16));
        if (mesh) {
            post(2 + rng() % 6, 2, 8192, tile(16, 16));
            post(10, 0, one | 1 << 16 | 4, 1ull << 48);
            post(11, 6, tile(16, 16), tile(0x80000000, rows));
            compute = post(12 + rng() % 8, 4, tile(0, rows), UINT32_MAX);
        }
        if (memory) {
            const auto op = dio_npu_encode_requant(0, 64, 32, rows, false);
            requant = post(post_rq, DIO_NPU_CMD_REQUANT, op.rs1, op.rs2);
        }
    }

    Row data(unsigned i, bool quant) const
    {
        Row row{};
        for (unsigned j = 0; j < 16; ++j) {
            double x = int8_t(input[16 * i + j]);
            if (mesh)
                x = std::nearbyint(x / 2);
            if (quant && j % 2)
                x = std::nearbyint(x / 2);
            row[j] = int64_t(x);
        }
        return row;
    }
};

struct Run final : TraceSink {
    StandaloneHost host;
    std::unique_ptr<Device> device;
    // One ordered log, not a set: preserve same-tick arbitration.
    std::vector<std::vector<uint64_t>> events;
    std::vector<std::pair<Tick, Tick>> shifts, writes;
    Tick issue = 0, mesh_done = 0, memory_done = 0;
    unsigned loads_done = 0;
    const Stream &s;

    GemminiDevice &dev() { return static_cast<GemminiDevice &>(*device); }

    explicit Run(const Stream &stream) : host(16384, stream.delay), s(stream)
    {
        ProfileConfig config;
        auto &c = config.geometry;
        c.input_bits = 8;
        c.array_output_bits = 20;
        c.accumulator_bits = 32;
        c.dim = 16;
        c.spad_banks = 4;
        c.spad_bank_rows = 4096;
        c.acc_banks = 2;
        c.acc_rows = 1024;
        c.dma_max_bytes = 64;
        c.dma_bus_bits = 128;
        GemminiTiming t;
        t.clock = Clock{1};
        t.rs_entries_load = t.rs_entries_execute = t.rs_entries_store = 8;
        t.dma_requests_in_flight = 16;
        t.ex_in_flight = 5;
        t.ex_min_rows = 4;
        t.ex_latency_cycles = 10;
        device = DeviceFactory::instance().create(s.mesh ? (s.memory ? "gemmini@mixed" : "gemmini@shift") : s3,
                                                  HostInterface::RoCC, host, config, t);
        host.attach(*device);
        device->set_trace(this);
        std::vector<uint8_t> identity(256);
        for (unsigned i = 0; i < 16; ++i)
            identity[i * 17] = 1;
        host.write_bytes(4096, s.input);
        host.write_bytes(8192, identity);
        if (s.memory) {
            Row scales{};
            for (unsigned j = 0; j < 16; ++j)
                scales[j] = j % 2 ? 0x3f000000 : 0x3f800000;
            dev().mem_.write_acc(64, scales.data(), 16, false);
            if (!s.mesh)
                for (unsigned i = 0; i < s.rows; ++i)
                    dev().mem_.write_acc(i, s.data(i, false).data(), 16, false);
            // Independent contenders: delay the first ACC operand, then
            // hold the SPAD sink while all three registers are occupied.
            auto &ports = dev().local_ports_.reads_;
            ports.reserve({rq + 1, {1, 0, PortClass::Split}, Access::Read, 80});
            ports.reserve({s.bubble, {1, 0, PortClass::Split}, Access::Read, 81});
            for (unsigned i = 0; i < s.stall; ++i)
                ports.reserve({rq + 5 + i, {0, 0, PortClass::Shared}, Access::Read, 96});
        }
        for (auto &[at, cmd] : s.commands)
            host.issue(cmd, at);
    }

    void advance(Tick cut)
    {
        // Before the last load returns, every wakeup might submit DMA.
        // Afterwards, coalesce only internal wakeups. Deliver host inputs
        // at their original ticks even when a split crosses a new command.
        while (!host.events_.empty() && host.events_.top().when <= cut) {
            const auto event = host.events_.top();
            if (loads_done == (s.mesh ? 2u : 1u) && event.kind == StandaloneHost::Kind::Wakeup)
                host.events_.pop();
            else
                host.run(event.when);
        }
        dev().run_until(cut);
    }

    void command(const CommandEvent &e) override
    {
        events.push_back({0, e.tick, e.command_id, uint64_t(e.stage), e.parent_id, e.faulted,
                          e.macs, e.spad_reads, e.spad_writes, e.acc_reads, e.acc_writes});
        if (e.stage == Stage::Issued && e.command_id == s.requant)
            issue = e.tick;
        if (e.stage == Stage::Retired && e.unit == Unit::Load && e.spad_writes)
            ++loads_done;
        if (e.stage == Stage::Retired && e.command_id == s.compute)
            mesh_done = e.tick;
        if (e.stage == Stage::Retired && e.command_id == s.requant)
            memory_done = e.tick;
    }
    void memory(const MemoryEvent &e) override
    {
        events.push_back({1, e.tick, e.request_id, e.command_id, uint64_t(e.op), e.address, e.size, e.done});
    }
    void span(const UnitSpan &u) override
    {
        const bool mesh = u.unit == "RoundShift";
        CHECK(mesh || u.unit == "Requant");
        CHECK(u.command_id == (mesh ? s.compute : s.requant));
        events.push_back({2, mesh, u.begin, u.end, u.command_id, u.parent_id});
        (mesh ? shifts : writes).emplace_back(u.begin, u.end);
    }
};

// The base controllers supply the first mesh response and the command
// issue edge. From there predict every row independently, one clock at a
// time. In particular neither ready times nor grants come from the DUT.
struct Oracle {
    StreamReference mesh{EdgeMode::NonStallable}, memory{EdgeMode::ReadyValid};
    unsigned sent = 0, shifted = 0, written = 0;
    std::deque<Tick> starts;
    Tick meshed = 0;
    std::vector<Transaction> landing;
    Oracle()
    {
        mesh.unit({3, 1, {}});
        memory.unit({3, 1, {}});
    }

    void step(Run &r)
    {
        const auto &s = r.s;
        auto input = [&](unsigned i, bool quant) {
            Transaction row;
            auto data = s.data(i, quant);
            row.payload.assign(data.begin(), data.end());
            row.destination = (quant ? 32 : 0) + i;
            row.last = i + 1 == s.rows;
            return row;
        };
        auto check = [&](const Transaction &out) {
            Row actual{};
            r.dev().mem_.read_spad(out.destination, actual.data(), LocalMemory::Cells);
            CHECK(std::equal(actual.begin(), actual.end(), out.payload.begin()));
            CHECK(out.last == (r.memory_done == tick));
        };
        if (s.mesh && !r.shifts.empty()) {
            // The device tells of the rows when the pass is through the array, the last one just then:
            // catch up with those before it. The tile lands with the last row out.
            const Tick first = r.shifts.front().first, done = r.shifts.back().second;
            for (meshed = std::max(meshed, first); meshed <= tick; ++meshed) {
                std::optional<Transaction> row;
                if (meshed - first < s.rows)
                    row = input(meshed - first, false);
                if (auto out = mesh.step(row, true).output) {
                    CHECK(r.shifts.at(shifted) == std::make_pair(meshed - 3, meshed));
                    CHECK(meshed <= done);
                    landing.push_back(std::move(*out));
                    ++shifted;
                }
            }
            CHECK(r.dev().mem_.accesses().acc_writes == (tick < done ? 0 : s.rows) + unsigned(s.memory));
            if (tick == done) {
                CHECK(shifted == s.rows && r.mesh_done == done);
                for (const auto &out : landing) {
                    Row actual{};
                    r.dev().mem_.read_acc(out.destination, actual.data(), LocalMemory::Cells);
                    CHECK(std::equal(actual.begin(), actual.end(), out.payload.begin()));
                }
            }
        }
        if (!s.memory || tick < rq)
            return;
        CHECK(r.issue == rq);
        const bool ready = tick < rq + 5 || tick >= rq + 5 + s.stall;
        std::optional<Transaction> row;
        if (tick >= rq + 2 && tick != s.bubble && sent < s.rows)
            row = input(sent, true);
        auto result = memory.step(row, ready);
        if (result.accepted) {
            starts.push_back(tick);
            ++sent;
        }
        if (result.output) {
            CHECK(written < r.writes.size());
            CHECK(r.writes[written] == std::make_pair(starts.front(), tick));
            starts.pop_front();
            check(*result.output);
            ++written;
        }
        const auto &p = r.dev().pipes_.front();
        CHECK(r.writes.size() == written);
        CHECK(p.sent == (written == s.rows ? 0 : sent));
        CHECK(p.pending.size() == starts.size());
        CHECK(p.in.empty() == (written == s.rows));
        for (unsigned j = 0; j < starts.size(); ++j) {
            const auto &v = p.pending[j];
            const auto expected = input(written + j, true);
            CHECK(v.start == starts[j] && v.ready == v.start + 3);
            CHECK(v.row.payload == expected.payload && v.row.destination == expected.destination);
            CHECK(v.row.last == expected.last && v.row.completion_tag.has_value() == expected.last);
            CHECK(v.row.lane_mask == std::vector<bool>(16, true));
        }
        // Only successful accesses occupy the generated unit's port.
        const auto &ports = r.dev().local_ports_.memory_;
        CHECK(!ports.probe({tick, {1, 0, PortClass::Split}, Access::Read, 0}) ==
              (tick == rq || result.accepted));
        CHECK(!ports.probe({tick, {0, 0, PortClass::Shared}, Access::Read, 0}) ==
              result.output.has_value());
    }
};

void compare(Run &fast, Run &cycle)
{
    CHECK(fast.events == cycle.events && fast.host.accepts == cycle.host.accepts);
    CHECK(fast.host.faults.empty() && cycle.host.faults.empty());
    auto &a = fast.dev(), &b = cycle.dev();
    CHECK(a.next_event() == b.next_event() && a.last_commit_ == b.last_commit_);
    CHECK(a.mem_.spad_ == b.mem_.spad_ && a.mem_.acc_ == b.mem_.acc_);
    auto slots = [](const auto &u) { return std::tie(u.seq, u.queue, u.busy, u.phase, u.event); };
    for (unsigned i = 0; i < a.units_.size(); ++i)
        CHECK(slots(a.units_[i]) == slots(b.units_[i]));
    auto rs = [](const Entry &e) { return std::tie(e.seq, e.queue, e.issued, e.earliest); };
    CHECK(std::equal(a.rs_.begin(), a.rs_.end(), b.rs_.begin(), b.rs_.end(),
                     [&](const Entry &x, const Entry &y) { return rs(x) == rs(y); }));
    for (auto field : {&LocalPorts::reads_, &LocalPorts::memory_, &LocalPorts::acc_writes_,
                       &LocalPorts::sp_writes_}) {
        auto &x = (a.local_ports_.*field).calendar_.records();
        auto &y = (b.local_ports_.*field).calendar_.records();
        auto key = [](const Reservation &v) { return std::tie(v.edge, v.resource, v.row, v.access); };
        CHECK(std::equal(x.begin(), x.end(), y.begin(), y.end(),
                         [&](auto &u, auto &v) { return key(u) == key(v); }));
    }
    for (unsigned i = 0; i < a.writebacks_.size(); ++i) {
        auto &x = a.writebacks_[i], &y = b.writebacks_[i];
        CHECK(x.pending == y.pending && x.stages == y.stages);
        CHECK(x.results.size() == y.results.size());
        for (unsigned j = 0; j < x.results.size(); ++j)
            CHECK(x.results[j].tile == y.results[j].tile && x.results[j].rows == y.results[j].rows);
    }
    for (unsigned i = 0; i < a.pipes_.size(); ++i) {
        auto &x = a.pipes_[i], &y = b.pipes_[i];
        CHECK(x.sent == y.sent && x.started == y.started && x.in == y.in && x.held == y.held && x.state == y.state && x.pending.size() == y.pending.size());
        auto key = [](const auto &v) {
            const auto &r = v.row;
            return std::tie(v.start, v.ready, r.payload, r.lane_mask, r.destination, r.accumulate,
                            r.sequence, r.parent_id, r.completion_tag, r.last);
        };
        for (unsigned j = 0; j < x.pending.size(); ++j)
            CHECK(key(x.pending[j]) == key(y.pending[j]));
    }
}

void schedule(const Stream &s, std::mt19937 &rng, Tick end)
{
    Run fast(s), cycle(s);
    Oracle oracle;
    Tick next = 0;
    for (Tick cut = 0;; cut = cut ? std::min<Tick>(end, cut + 1 + rng() % 23) : 1) {
        for (; next <= cut; ++next) {
            tick = next;
            cycle.host.run(tick);
            cycle.dev().run_until(tick);
            oracle.step(cycle);
        }
        for (int repeat = 0; repeat < 2; ++repeat) {
            fast.advance(cut);
            compare(fast, cycle); // includes N=0
        }
        if (cut == end)
            break;
    }
    if (end == 240) {
        CHECK(fast.dev().quiescent() && fast.host.accepts.size() == s.commands.size());
        CHECK(fast.loads_done == (s.mesh ? 2u : 1u));
        CHECK(oracle.shifted == (s.mesh ? s.rows : 0) && oracle.written == (s.memory ? s.rows : 0));
    }
}
} // namespace

int main()
{
    auto &factory = DeviceFactory::instance();
    auto mixed = additions();
    register_generated(factory, "shift", mixed);
    std::mt19937 init;
    Stream source(1, init);
    Run memory(source);
    const auto &profile = *memory.dev().extensions();
    mixed.memory = profile.memory;
    mixed.units.insert("Requant");
    mixed.descriptors = profile.descriptors;
    register_generated(factory, "mixed", mixed);
    for (unsigned kind = 0; kind < 3; ++kind) {
        auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < 400; ++i) {
            seed = 210000 + kind * 400 + i;
            std::mt19937 rng(seed);
            Stream s(kind, rng);
            // No soft reset in Device: discard both contexts with work
            // in flight and restart the same stream from empty state.
            if (i % 8 == 0)
                schedule(s, rng, s.memory ? rq + 5 : 12);
            schedule(s, rng, 240);
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << (kind == 0 ? "S2" : kind == 1 ? "S3" : "mixed")
                  << " 400 schedules " << 400 / secs << " schedules/s\n";
    }
    std::cout << "TIME_SKIPPING_PASS 1200\n";
}
