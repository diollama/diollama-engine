#include "npu/FloatFormat.h"
#include "npu/StandaloneHost.h"
#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/GeneratedProfile.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tuple>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x " line " + std::to_string(__LINE__)); } while (0)

constexpr uint32_t ACC = 0x80000000, FULL = 0x20000000;
constexpr uint64_t ONE = 0x3f800000ull << 32;
constexpr unsigned DIM = 16, ROWS = 16, OUTPUT = 32768;

/* Full rows leave as fp32(value) * scale; narrow rows are negated. */
static const char *convert(const StageRow &row)
{
    CHECK(row.setting == 5);
    for (uint32_t i = 0; i < row.lanes; ++i) {
        if (!row.wide) {
            row.payload[i] = std::min<int64_t>(-row.payload[i], 127);
            continue;
        }
        const auto product = fp32_mul(int32_to_fp32(int32_t(row.payload[i])), row.scale_bits);
        if (product.non_finite_input)
            return "non-finite scale";
        row.payload[i] = product.value;
    }
    return nullptr;
}

struct Trace final : TraceSink
{
    std::vector<Tick> puts;
    std::vector<std::pair<Tick, Tick>> spans;
    std::vector<std::tuple<Tick, uint64_t, int>> events;
    void command(const CommandEvent &e) override { events.emplace_back(e.tick, e.command_id, int(e.stage)); }
    void memory(const MemoryEvent &e) override
    {
        events.emplace_back(e.tick, e.request_id, 100 + 2 * int(e.op) + e.done);
        if (e.op == MemoryOp::Write && !e.done)
            puts.push_back(e.tick);
    }
    void span(const UnitSpan &s) override
    {
        CHECK(s.unit == "Convert");
        spans.emplace_back(s.begin, s.end);
    }
};

struct Setup
{
    uint32_t latency = 0, rate = 0, setting = 5, scale = 0x3dcccccd, units = 0;
    bool stage = true, wide = true, functional = false;
    unsigned cols = DIM;
};

struct Result
{
    Trace trace;
    std::vector<uint8_t> bytes;
    std::vector<StandaloneHost::Fault> faults;
};

static std::vector<int32_t> values()
{
    std::mt19937 rng(7);
    std::vector<int32_t> v(ROWS * DIM);
    for (auto &x : v)
        x = int32_t(rng()) >> (rng() % 32);
    v[0] = INT32_MIN;
    v[1] = INT32_MAX;
    v[2] = 0;
    v[3] = 0x1000001;   /* not an fp32 value */
    return v;
}

static Result run(const Setup &s)
{
    ProfileConfig config;
    auto &c = config.geometry;
    c.input_bits = 8;
    c.array_output_bits = 20;
    c.accumulator_bits = 32;
    c.dim = DIM;
    c.spad_banks = 4;
    c.spad_bank_rows = 4096;
    c.acc_banks = 2;
    c.acc_rows = 1024;
    c.dma_max_bytes = 64;
    c.dma_bus_bits = 128;
    GemminiTiming t;
    t.clock = Clock{1};
    t.rs_entries_load = t.rs_entries_execute = t.rs_entries_store = 8;
    t.dma_requests_in_flight = 32;
    t.ex_in_flight = 5;
    t.ex_min_rows = 4;
    t.ex_latency_cycles = 10;
    t.acc_scale_units = s.units;
    t.functional = s.functional;

    static unsigned serial = 0;
    std::string name = "gemmini";
    if (s.stage) {
        const auto digest = "store" + std::to_string(serial++);
        GeneratedProfile design;
        design.units = {"Convert"};
        design.acc_to_store = RowStage{"Convert", s.latency, s.rate, convert};
        register_generated(DeviceFactory::instance(), digest, design);
        name += "@" + digest;
    }
    StandaloneHost host(65536, 5);
    auto device = DeviceFactory::instance().create(name, HostInterface::RoCC, host, config, t);
    host.attach(*device);
    Result out;
    device->set_trace(&out.trace);
    const auto input = values();
    const auto *raw = reinterpret_cast<const uint8_t *>(input.data());
    host.write_bytes(4096, {raw, raw + input.size() * 4});
    host.write_bytes(OUTPUT, std::vector<uint8_t>(ROWS * DIM * 4, 0xa5));
    unsigned id = 0;
    auto issue = [&](uint32_t funct, uint64_t rs1, uint64_t rs2) {
        RawCommand cmd{};
        cmd.command_id = ++id;
        cmd.instruction = funct << 25 | 0xb5307b;
        cmd.rs1 = rs1;
        cmd.rs2 = rs2;
        host.issue(cmd, 0);
    };
    issue(0, ONE | 16 << 16 | 1 << 8 | 1, DIM * 4);
    issue(2, 4096, uint64_t(ROWS) << 48 | uint64_t(DIM) << 32 | ACC);
    issue(0, uint64_t(s.setting) << 12 | 2, uint64_t(s.scale) << 32 | DIM * 4);
    issue(3, OUTPUT, uint64_t(ROWS) << 48 | uint64_t(s.cols) << 32 | ACC | (s.wide ? FULL : 0));
    host.run();
    CHECK(device->quiescent() && host.accepts.size() == id);
    out.bytes = host.read_bytes(OUTPUT, ROWS * DIM * 4);
    out.faults = host.faults;
    return out;
}

static void check_values(const Setup &s)
{
    const auto r = run(s);
    CHECK(r.faults.empty());
    const auto input = values();
    float scale;
    std::memcpy(&scale, &s.scale, 4);
    for (unsigned i = 0; i < input.size(); ++i) {
        const uint8_t *at = r.bytes.data() + i / DIM * DIM * 4;
        if (i % DIM >= s.cols)
            continue;
        if (s.wide) {
            const float want = float(input[i]) * scale;
            CHECK(!std::memcmp(at + i % DIM * 4, &want, 4));
        } else {
            const int narrow = int(std::clamp(std::nearbyint(float(input[i]) * scale), -128.f, 127.f));
            CHECK(int8_t(at[i % DIM]) == std::min(-narrow, 127));
        }
    }
    /* Bytes past the last column stay as they were. */
    CHECK(r.bytes[s.cols * (s.wide ? 4 : 1)] == (s.cols == DIM && s.wide ? r.bytes[DIM * 4] : 0xa5));
}

static void check_spacing(const Setup &s, Tick expected)
{
    const auto puts = run(s).trace.puts;
    CHECK(puts.size() == ROWS);
    for (unsigned i = 8; i < ROWS; ++i)
        CHECK(puts[i] - puts[i - 1] == expected);
}

int main()
{
    Setup plain;
    plain.stage = false;
    plain.setting = 0;
    for (bool wide : {true, false}) {
        /* A stage nobody asks for changes no byte and no tick. */
        Setup base = plain, idle;
        base.wide = idle.wide = wide;
        idle.setting = 0;
        idle.latency = 9;
        idle.rate = 1;
        const auto a = run(base), b = run(idle);
        CHECK(a.bytes == b.bytes && a.trace.events == b.trace.events && b.trace.spans.empty());

        for (bool functional : {false, true})
            for (unsigned cols : {16u, 5u}) {
                Setup s;
                s.wide = wide;
                s.functional = functional;
                s.cols = cols;
                check_values(s);
            }
    }

    /* Latency moves every Put and leaves the bus as the bottleneck: 64 bytes in four beats. */
    const auto stock = run(plain).trace.puts;
    for (uint32_t latency : {0u, 1u, 7u, 20u}) {
        Setup s;
        s.latency = latency;
        const auto r = run(s);
        CHECK(r.trace.puts.size() == stock.size() && r.trace.spans.size() == ROWS);
        for (unsigned i = 0; i < stock.size(); ++i)
            CHECK(r.trace.puts[i] == stock[i] + latency);
        for (const auto &[begin, end] : r.trace.spans)
            CHECK(end - begin == latency);
    }

    /* The slower of stage and bus sets the distance between rows. */
    for (uint32_t rate : {1u, 2u, 3u, 4u, 8u, 16u}) {
        Setup s;
        s.rate = rate;
        s.latency = 3;
        check_spacing(s, std::max(4u, (DIM + rate - 1) / rate));
    }
    /* So do the base design's scalers, with or without a stage behind them. */
    for (uint32_t units : {1u, 2u, 4u}) {
        Setup s = plain;
        s.units = units;
        check_spacing(s, DIM / units);
        s.wide = false;
        check_spacing(s, DIM / units);
        s = Setup{};
        s.units = units;
        s.rate = 2;
        check_spacing(s, std::max(DIM / units, DIM / 2));
    }
    Setup full = plain;
    full.units = DIM;
    CHECK(run(full).trace.events == run(plain).trace.events);

    for (bool functional : {false, true}) {
        Setup bad;
        bad.scale = 0x7f800000;
        bad.functional = functional;
        const auto r = run(bad);
        CHECK(r.faults.size() == 1 && r.faults[0].reason == "non-finite scale");
        CHECK(r.trace.puts.empty() && std::count(r.bytes.begin(), r.bytes.end(), 0xa5) == std::ptrdiff_t(r.bytes.size()));
    }

    GeneratedProfile unnamed;
    unnamed.acc_to_store = RowStage{"Convert", 0, 0, convert};
    try {
        register_generated(DeviceFactory::instance(), "unnamed", unnamed);
        CHECK(false && "accepted a stage of no unit");
    } catch (const std::invalid_argument &) {}
    std::cout << "store stage: values, latency, rate, scalers, faults\n";
}
