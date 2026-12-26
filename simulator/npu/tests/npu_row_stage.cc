#include "stage_rig.h"
#include "npu/FloatFormat.h"

#include <optional>
#include <random>
#include <tuple>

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

/* The other place: loaded rows gain three times the setting. */
static const char *offset(const StageRow &row)
{
    CHECK(row.setting && row.setting < 8);
    for (uint32_t i = 0; i < row.lanes; ++i) {
        if (row.wide && row.payload[i] == INT32_MAX && row.setting == 7)
            return "refused value";
        const int64_t v = row.payload[i] + 3 * row.setting;
        row.payload[i] = row.wide ? int32_t(uint32_t(v)) : std::min<int64_t>(v, 127);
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
        CHECK(s.unit == "Convert" || s.unit == "Offset" || s.unit == "Add" || s.unit == "Invert");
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
    const auto config = geometry();
    const auto t = timing(s.units, s.functional);
    std::string name = "gemmini";
    if (s.stage) {
        GeneratedProfile design;
        design.units = {"Convert"};
        design.acc_to_store = {RowStage{"Convert", s.latency, s.rate, convert}};
        name = registered(design);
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
    Issuer issue{host};
    issue(0, ONE | 16 << 16 | 1 << 8 | 1, DIM * 4);
    issue(2, 4096, uint64_t(ROWS) << 48 | uint64_t(DIM) << 32 | ACC);
    issue(0, uint64_t(s.setting) << 12 | 2, uint64_t(s.scale) << 32 | DIM * 4);
    issue(3, OUTPUT, uint64_t(ROWS) << 48 | uint64_t(s.cols) << 32 | ACC | (s.wide ? FULL : 0));
    host.run();
    CHECK(device->quiescent() && host.accepts.size() == issue.id);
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

/* The last place: rows of either memory, behind pooling, gain the setting. */
static const char *add(const StageRow &row)
{
    CHECK(row.setting == 9 && !row.wide);
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = std::min<int64_t>(row.payload[i] + 9, 127);
    return nullptr;
}

struct Out
{
    bool stage = true, acc = false, pool = false, functional = false;
    uint32_t setting = 9, latency = 0, rate = 0;
};

/* An MVIN of input-width rows and an MVOUT of them, plain or 2x2 pooled. */
static Result run(const Out &o)
{
    std::string name = "gemmini";
    if (o.stage) {
        GeneratedProfile design;
        design.units = {"Add"};
        design.store_to_dma = {RowStage{"Add", o.latency, o.rate, add}};
        name = registered(design);
    }
    StandaloneHost host(65536, 5);
    auto device = DeviceFactory::instance().create(name, HostInterface::RoCC, host, geometry(),
                                                   timing(0, o.functional));
    host.attach(*device);
    Result out;
    device->set_trace(&out.trace);
    const auto input = values();
    const auto *raw = reinterpret_cast<const uint8_t *>(input.data());
    host.write_bytes(4096, {raw, raw + ROWS * DIM});
    host.write_bytes(OUTPUT, std::vector<uint8_t>(ROWS * DIM, 0xa5));
    const uint64_t shape = uint64_t(ROWS) << 48 | uint64_t(DIM) << 32, from = o.acc ? ACC : 0;
    Issuer issue{host};
    issue(0, ONE | 16 << 16 | 1 << 8 | (o.acc ? 4 : 0) | 1, DIM);
    issue(2, 4096, shape | from);
    /* 4x4 pixels to 2x2: stride 2, size 2. */
    const uint64_t pooling = 2ull << 4 | 2ull << 6 | 2ull << 24 | 2ull << 32 | 2ull << 40 | 4ull << 48 | 4ull << 56;
    issue(0, (o.pool ? pooling : 0) | uint64_t(o.setting) << 18 | 2, ONE | DIM);
    issue(3, OUTPUT, shape | from);
    host.run();
    CHECK(device->quiescent() && host.accepts.size() == issue.id);
    out.bytes = host.read_bytes(OUTPUT, ROWS * DIM);
    out.faults = host.faults;
    return out;
}

static void check_out()
{
    const auto input = values();
    const auto *narrow = reinterpret_cast<const int8_t *>(input.data());
    for (bool acc : {false, true})
        for (bool pool : {false, true}) {
            Out base, idle;
            base.acc = idle.acc = acc;
            base.pool = idle.pool = pool;
            base.stage = false;
            base.setting = idle.setting = 0;
            idle.latency = 9;
            idle.rate = 1;
            const auto stock = run(base), b = run(idle);
            CHECK(stock.faults.empty() && stock.bytes == b.bytes);
            CHECK(stock.trace.events == b.trace.events && b.trace.spans.empty());
            const unsigned rows = pool ? 4 : ROWS;
            for (bool functional : {false, true}) {
                Out o = base;
                o.stage = true;
                o.setting = 9;
                o.functional = functional;
                const auto r = run(o);
                CHECK(r.faults.empty());
                for (unsigned i = 0; i < rows; ++i)
                    for (unsigned j = 0; j < DIM; ++j) {
                        int v = narrow[i * DIM + j];
                        if (pool) {
                            const unsigned at = i / 2 * 8 + i % 2 * 2;
                            v = -128;
                            for (unsigned k : {0u, 1u, 4u, 5u})
                                v = std::max<int>(v, narrow[(at + k) * DIM + j]);
                        }
                        CHECK(int8_t(r.bytes[i * DIM + j]) == std::min(v + 9, 127));
                    }
            }
            for (uint32_t latency : {0u, 1u, 7u, 20u}) {
                Out o = base;
                o.stage = true;
                o.setting = 9;
                o.latency = latency;
                const auto r = run(o);
                CHECK(r.trace.spans.size() == rows && r.trace.puts.size() == rows);
                CHECK(r.trace.puts[0] == stock.trace.puts[0] + latency);
            }
            for (uint32_t rate : {1u, 2u}) {
                Out o = base;
                o.stage = true;
                o.setting = 9;
                o.rate = rate;
                const auto puts = run(o).trace.puts;
                for (unsigned i = rows / 2 + 1; i < rows; ++i)
                    CHECK(puts[i] - puts[i - 1] == row_cycles(DIM, rate));
            }
        }
}

struct Load
{
    bool stage = true, wide = true, functional = false, zero = false;
    uint32_t setting = 2, latency = 0, rate = 0, repeats = 1;
    unsigned cols = DIM;
    float scale = 1;
    uint32_t commands = 0;
};

/* One MVIN into ACC (wide) or SPAD, then an MVOUT that needs all of it. */
static Result run(const Load &l)
{
    std::string name = "gemmini";
    if (l.stage) {
        GeneratedProfile design;
        design.units = {"Offset"};
        design.dma_to_local = {RowStage{"Offset", l.latency, l.rate, offset}};
        design.dma_to_local[0].commands = l.commands;
        name = registered(design);
    }
    StandaloneHost host(65536, 5);
    auto device = DeviceFactory::instance().create(name, HostInterface::RoCC, host, geometry(),
                                                   timing(0, l.functional));
    host.attach(*device);
    Result out;
    device->set_trace(&out.trace);
    const auto input = values();
    const auto *raw = reinterpret_cast<const uint8_t *>(input.data());
    host.write_bytes(4096, {raw, raw + input.size() * 4});
    host.write_bytes(OUTPUT, std::vector<uint8_t>(ROWS * DIM * 4, 0xa5));
    uint32_t scale;
    std::memcpy(&scale, &l.scale, 4);
    const uint64_t shape = uint64_t(ROWS) << 48 | uint64_t(l.cols) << 32;
    Issuer issue{host};
    issue(0, uint64_t(scale) << 32 | 16 << 16 | l.repeats << 8 | l.setting << 5 | 1, DIM * 4);
    issue(2, l.zero ? 0 : 4096, shape | (l.wide ? ACC : 0));
    issue(0, 2, ONE | DIM * 4);
    issue(3, OUTPUT, shape | (l.wide ? ACC | FULL : 0));
    host.run();
    CHECK(device->quiescent() && host.accepts.size() == issue.id);
    out.bytes = host.read_bytes(OUTPUT, ROWS * DIM * 4);
    out.faults = host.faults;
    return out;
}

static Tick stage_tick(const Result &r, uint64_t command, Stage stage)
{
    for (const auto &[tick, id, what] : r.trace.events)
        if (id == command && what == int(stage))
            return tick;
    throw std::runtime_error("command did not reach the stage");
}

static void check_load()
{
    for (bool wide : {true, false}) {
        Load base, idle;
        base.wide = idle.wide = wide;
        base.stage = false;
        base.setting = idle.setting = 0;
        idle.latency = 9;
        idle.rate = 1;
        const auto a = run(base), b = run(idle);
        CHECK(a.bytes == b.bytes && a.trace.events == b.trace.events && b.trace.spans.empty());

        for (bool functional : {false, true})
            for (unsigned cols : {16u, 5u, 40u})
                for (float scale : {1.0f, 0.5f}) {
                    if (wide && cols > DIM)
                        continue;   /* one ACC block per DMA packet */
                    Load l;
                    l.wide = wide;
                    l.functional = functional;
                    l.cols = cols;
                    l.scale = scale;
                    const auto r = run(l);
                    CHECK(r.faults.empty());
                    const auto input = values();
                    const auto *narrow = reinterpret_cast<const int8_t *>(input.data());
                    for (unsigned row = 0; row < ROWS; ++row)
                        for (unsigned j = 0; j < cols; ++j) {
                            const uint8_t *at = r.bytes.data() + row * DIM * 4;
                            if (wide) {   /* the base scales input-width rows only */
                                const auto want = int32_t(uint32_t(input[row * DIM + j]) + 6);
                                CHECK(!std::memcmp(at + j * 4, &want, 4));
                            } else {
                                const int v = int(std::nearbyint(narrow[row * DIM * 4 + j] * scale)) + 6;
                                CHECK(int8_t(at[j]) == std::min(v, 127));
                            }
                        }
                }

        /* The command, and what waits for its rows, moves by the latency. */
        const auto stock = run(base);
        for (uint32_t latency : {0u, 1u, 7u, 20u}) {
            Load l;
            l.wide = wide;
            l.latency = latency;
            const auto r = run(l);
            CHECK(r.trace.spans.size() == ROWS);
            for (const auto &[begin, end] : r.trace.spans)
                CHECK(end - begin == latency);
            CHECK(stage_tick(r, 2, Stage::Retired) == stage_tick(stock, 2, Stage::Retired) + latency);
            CHECK(stage_tick(r, 4, Stage::Issued) >= stage_tick(r, 2, Stage::Retired));
        }
    }

    /* Rows of 64 bytes arrive every four cycles; four narrow blocks share a packet. */
    for (uint32_t rate : {1u, 2u, 3u, 4u, 16u}) {
        Load l;
        l.rate = rate;
        l.latency = 3;
        auto spans = run(l).trace.spans;
        CHECK(spans.size() == ROWS);
        for (unsigned i = 8; i < ROWS; ++i)
            CHECK(spans[i].first - spans[i - 1].first == std::max(4u, row_cycles(DIM, rate)));
        l.wide = false;
        l.cols = 64;
        spans = run(l).trace.spans;
        CHECK(spans.size() == 4 * ROWS);
        for (unsigned i = 32; i < 4 * ROWS; ++i)
            CHECK(spans[i].first - spans[i - 1].first == row_cycles(DIM, rate));
    }

    /* A stage for some of the load commands: MVIN passes one for MVIN2 and MVIN3 by. */
    for (bool functional : {false, true}) {
        Load base, l;
        base.stage = false;
        base.setting = 0;
        base.functional = l.functional = functional;
        const auto all = run(l);
        l.commands = 1u << 2;
        const auto own = run(l);
        CHECK(own.bytes == all.bytes && own.trace.events == all.trace.events && own.trace.spans == all.trace.spans);
        l.commands = 1u << 1 | 1u << 14;
        const auto others = run(l);
        CHECK(others.faults.empty() && others.trace.spans.empty() && others.bytes == run(base).bytes);
    }

    for (bool functional : {false, true}) {
        Load l;
        l.functional = functional;
        l.zero = true;
        auto r = run(l);
        CHECK(r.faults.empty() && r.trace.spans.empty());
        CHECK(std::count(r.bytes.begin(), r.bytes.end(), 0) == std::ptrdiff_t(r.bytes.size()));
        l.zero = false;
        l.setting = 7;
        r = run(l);
        CHECK(r.faults.size() == 1 && r.faults[0].reason == "refused value");
        l = Load{};
        l.functional = functional;
        l.wide = false;
        l.cols = 4;
        l.repeats = 2;
        r = run(l);
        CHECK(r.faults.size() == 1 && r.faults[0].reason == "MVIN pixel packing with a stage on the load path");
    }
}

/* A stage that is always on works under a program that never heard of it,
 * and only on rows of the width it was made for. */
static const char *invert(const StageRow &row)
{
    CHECK(row.setting == 0);
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = ~row.payload[i];
    return nullptr;
}

static void check_always()
{
    using Place = Stages GeneratedProfile::*;
    for (Place place : {&GeneratedProfile::dma_to_local, &GeneratedProfile::acc_to_store,
                        &GeneratedProfile::store_to_dma})
        for (bool wide : {true, false})
            for (auto rows : {RowStage::Any, RowStage::Wide, RowStage::Narrow})
                for (bool functional : {false, true}) {
                    auto move = [&](const std::string &name) {
                        StandaloneHost host(65536, 5);
                        auto device = DeviceFactory::instance().create(name, HostInterface::RoCC, host, geometry(),
                                                                       timing(0, functional));
                        host.attach(*device);
                        Trace trace;
                        device->set_trace(&trace);
                        const auto input = values();
                        const auto *raw = reinterpret_cast<const uint8_t *>(input.data());
                        host.write_bytes(4096, {raw, raw + input.size() * 4});
                        /* Narrow values reach ACC through CONFIG_LD's shrink bit. */
                        const uint64_t shape = uint64_t(ROWS) << 48 | uint64_t(DIM) << 32 | ACC;
                        Issuer issue{host};
                        issue(0, ONE | 16 << 16 | 1 << 8 | (wide ? 0 : 4) | 1, DIM * 4);
                        issue(2, 4096, shape);
                        issue(0, 2, ONE | DIM * 4);
                        issue(3, OUTPUT, shape | (wide ? FULL : 0));
                        host.run();
                        CHECK(device->quiescent() && host.faults.empty());
                        return std::pair{host.read_bytes(OUTPUT, ROWS * DIM * 4), trace.events};
                    };
                    GeneratedProfile design;
                    design.units = {"Invert"};
                    design.*place = {RowStage{"Invert", 0, 0, invert, true, rows}};
                    const auto stock = move("gemmini"), staged = move(registered(design));
                    const bool applies = rows == RowStage::Any || (rows == RowStage::Wide) == wide;
                    CHECK(staged.second == stock.second);   /* latency 0 */
                    for (unsigned i = 0; i < ROWS; ++i)
                        for (unsigned j = 0; j < DIM * (wide ? 4 : 1); ++j) {
                            const uint8_t was = stock.first[i * DIM * 4 + j];
                            CHECK(staged.first[i * DIM * 4 + j] == uint8_t(applies ? ~was : was));
                        }
                }
}

int main()
{
    check_always();
    check_load();
    check_out();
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
    unnamed.acc_to_store = {RowStage{"Convert", 0, 0, convert}};
    try {
        register_generated(DeviceFactory::instance(), "unnamed", unnamed);
        CHECK(false && "accepted a stage of no unit");
    } catch (const std::invalid_argument &) {}
    std::cout << "row stages on loads and stores: values, latency, rate, faults\n";
}
