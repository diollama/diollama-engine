#include "stage_rig.h"

#include <map>
#include <random>
#include <tuple>

/* Units with a command of their own: two operands a step, state over a command,
 * results into either memory, checked against plain loops over the same rows. */
constexpr unsigned DIM = 16, ROWS = 12, UNIT = 31, OUTPUT = 32768;
constexpr CommandField SRC{1, 0, 16}, OTHER{1, 16, 16}, DST{2, 0, 16}, COUNT{2, 16, 16}, GAIN{2, 32, 4};

/* a * gain + b */
static const char *blend(const UnitRow &row)
{
    if (row.fields[0] == 15)
        return "refused gain";
    for (unsigned j = 0; j < DIM; ++j)
        row.out[j] = int32_t(row.in[0][j] * int64_t(row.fields[0]) + row.in[1][j]);
    return nullptr;
}

/* The largest value of each lane, and in lane 0 the number of rows seen. */
static const char *largest(const UnitRow &row)
{
    for (unsigned j = 0; j < DIM; ++j)
        if (!row.index || row.in[0][j] > row.state[j])
            row.state[j] = row.in[0][j];
    ++row.state[DIM];
    if (row.last) {
        std::copy_n(row.state, DIM, row.out);
        row.out[0] = row.state[DIM];
    }
    return nullptr;
}

/* Rows less the mean the command keeps from its first row on. */
static const char *running(const UnitRow &row)
{
    for (unsigned j = 0; j < DIM; ++j) {
        row.state[j] += row.in[0][j];
        row.out[j] = row.state[j];
    }
    return nullptr;
}

struct Trace final : TraceSink
{
    std::vector<std::tuple<Tick, uint64_t, int>> events;
    std::map<uint64_t, std::map<int, Tick>> at;
    std::vector<Tick> writes;
    void command(const CommandEvent &e) override
    {
        events.emplace_back(e.tick, e.command_id, int(e.stage));
        at[e.command_id][int(e.stage)] = e.tick;
    }
    void memory(const MemoryEvent &e) override { events.emplace_back(e.tick, e.request_id, 100 + e.done); }
    void span(const UnitSpan &s) override { writes.push_back(s.end); }
};

struct Result
{
    Trace trace;
    std::vector<int32_t> out;
    std::vector<StandaloneHost::Fault> faults;
    unsigned first = 0, second = 0, store = 0;
};

using Rows = std::vector<std::array<int32_t, DIM>>;

static Rows rows(unsigned seed, bool wide)
{
    std::mt19937 rng(seed);
    Rows r(ROWS);
    for (auto &row : r)
        for (auto &v : row)
            v = wide ? int32_t(rng()) >> 12 : int8_t(rng());
    return r;
}

/* SPAD rows 0.. and 4096.. (another bank) and ACC rows 0.. hold the inputs. The unit runs
 * twice, to rows @into.. and @into + 100.. (600 is in the other ACC bank), and both are stored. */
static Result run(MemoryUnit unit, unsigned src, unsigned other, unsigned gain, bool functional, bool step = false,
                  unsigned into = 600)
{
    GeneratedProfile design;
    design.units = {"Unit"};
    design.descriptors[UNIT] = {"UNIT", "Unit"};
    const bool acc = unit.write.memory == UnitPort::Acc;
    const unsigned written = unit.reduces ? 1 : ROWS;
    design.memory = std::move(unit);
    StandaloneHost host(65536, 5);
    auto device = DeviceFactory::instance().create(registered(design), HostInterface::RoCC, host, geometry(),
                                                   timing(0, functional));
    host.attach(*device);
    Result r;
    device->set_trace(&r.trace);
    const auto put = [&](uint64_t at, const Rows &values, bool wide) {
        std::vector<uint8_t> bytes;
        for (const auto &row : values)
            for (int32_t v : row)
                for (unsigned b = 0; b < (wide ? 4 : 1); ++b)
                    bytes.push_back(uint8_t(uint32_t(v) >> 8 * b));
        host.write_bytes(at, bytes);
    };
    put(4096, rows(1, false), false);
    put(8192, rows(2, false), false);
    put(16384, rows(3, true), true);
    auto tile = [](uint32_t address, uint64_t n) { return n << 48 | uint64_t(DIM) << 32 | address; };
    Issuer issue{host};
    issue(0, ONE | uint64_t(ROWS) << 16 | 1 << 8 | 1, DIM);
    issue(2, 4096, tile(0, ROWS));
    issue(2, 8192, tile(4096, ROWS));
    issue(0, ONE | uint64_t(ROWS) << 16 | 1 << 8 | 1 << 3 | 1, DIM * 4);
    issue(1, 16384, tile(ACC, ROWS));
    issue(0, 2, ONE | DIM * 4);
    for (unsigned at : {into, into + 100}) {
        issue(UNIT, src | uint64_t(other) << 16, at | uint64_t(ROWS) << 16 | uint64_t(gain) << 32);
        (at == into ? r.first : r.second) = issue.id;
        issue(1, 16384, tile(ACC | 300, ROWS));     /* what follows a unit is as without it */
        issue(3, OUTPUT + (at - into) * 64, tile((acc ? ACC | FULL : 0) | at, written));
        r.store = issue.id;
    }
    issue(3, 57344, tile(ACC | FULL | 300, ROWS));
    if (step)
        for (Tick t = 0; t < 5000; ++t)
            host.run(t);
    host.run();
    CHECK(device->quiescent());
    CHECK(host.read_bytes(57344, ROWS * DIM * 4) == host.read_bytes(16384, ROWS * DIM * 4));
    r.faults = host.faults;
    for (unsigned at : {0u, 1u})
        for (unsigned i = 0; i < written; ++i) {
            const auto bytes = host.read_bytes(OUTPUT + at * 6400 + i * DIM * 4, DIM * 4);
            for (unsigned j = 0; j < DIM; ++j) {
                int32_t v = int8_t(bytes[j]);
                if (acc)
                    std::memcpy(&v, bytes.data() + 4 * j, 4);
                r.out.push_back(v);
            }
        }
    return r;
}

static MemoryUnit unit(std::vector<UnitPort> reads, UnitPort::Memory to, const char *(*apply)(const UnitRow &))
{
    MemoryUnit u{UNIT, DIM, 3, 4, 1, std::move(reads), {to, DST}, COUNT, {GAIN}};
    u.apply = apply;
    if (u.reads.size() == 1)
        u.fields.push_back(OTHER);   /* the encoder always sets it */
    return u;
}

static void check(const MemoryUnit &u, unsigned src, unsigned other, unsigned gain, const Rows &expected, Tick pace)
{
    const auto r = run(u, src, other, gain, false);
    CHECK(r.faults.empty());
    std::vector<int32_t> twice;
    for (unsigned again = 0; again < 2; ++again)     /* state starts over: the second run gives the same */
        for (const auto &row : expected)
            twice.insert(twice.end(), row.begin(), row.end());
    CHECK(r.out == twice);
    CHECK(run(u, src, other, gain, true).out == twice);
    CHECK(run(u, src, other, gain, false, true).trace.events == r.trace.events);
    const auto &w = r.trace.writes;
    CHECK(w.size() == 2 * expected.size());
    for (unsigned i = 1; i < expected.size(); ++i)
        CHECK(w[i] - w[i - 1] == pace);
    /* A store of the result waits for the unit, and the unit for its operands. */
    const int issued = int(Stage::Issued), retired = int(Stage::Retired);
    auto at = r.trace.at;
    CHECK(at[r.first][retired] == w[expected.size() - 1]);
    for (unsigned i = 0; i < u.reads.size(); ++i) {
        const auto &port = u.reads[i];
        const unsigned load = port.memory == UnitPort::Acc ? 5 : (i ? other : src) < 4096 ? 2 : 3;
        CHECK(at[r.first][issued] >= at[load][retired]);
    }
    CHECK(at[r.store][issued] >= at[r.second][retired]);
}

static void refused(const char *what, MemoryUnit u)
{
    GeneratedProfile design;
    design.units = {"Unit"};
    design.descriptors[UNIT] = {"UNIT", "Unit"};
    design.memory = std::move(u);
    try {
        register_generated(DeviceFactory::instance(), std::string("refused-") + what, design);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error(std::string("accepted ") + what);
}

/* Rows to or from main memory at MAIN, among loads and stores that use the same channels. */
constexpr uint64_t MAIN = 40960;
constexpr CommandField ADDRESS{1, 0, 64}, LOCAL{2, 0, 16}, LENGTH{2, 16, 16};

static const char *plus_one(const UnitRow &row)
{
    for (unsigned j = 0; j < DIM; ++j)
        row.out[j] = row.in[0][j] + 1;
    return nullptr;
}

static const char *third_row(const UnitRow &row)
{
    return row.index == 2 ? "refused row" : plus_one(row);
}

static Result over_dma(UnitPort from, UnitPort to, uint64_t at, bool functional, bool step = false, bool busy = false,
                       const char *(*apply)(const UnitRow &) = plus_one, Tick latency = 5)
{
    GeneratedProfile design;
    design.units = {"Unit"};
    design.descriptors[UNIT] = {"UNIT", "Unit"};
    const bool reads = from.memory == UnitPort::Dram;
    design.memory = MemoryUnit{UNIT, DIM, 3, 4, 1, {from}, to, LENGTH, {}};
    design.memory->apply = apply;
    StandaloneHost host(65536, latency);
    auto device = DeviceFactory::instance().create(registered(design), HostInterface::RoCC, host, geometry(),
                                                   timing(0, functional));
    host.attach(*device);
    Result r;
    device->set_trace(&r.trace);
    const Rows wide = rows(3, true), narrow = rows(1, false);
    std::vector<uint8_t> bytes, small;
    for (unsigned i = 0; i < ROWS; ++i)
        for (unsigned j = 0; j < DIM; ++j) {
            for (unsigned b = 0; b < 4; ++b)
                bytes.push_back(uint8_t(uint32_t(wide[i][j]) >> 8 * b));
            small.push_back(uint8_t(narrow[i][j]));
        }
    const bool byte = (reads ? from : to).element == UnitPort::I8;
    host.write_bytes(16384, bytes);
    host.write_bytes(4096, small);
    if (reads && at < 60000)
        host.write_bytes(at, byte ? small : bytes);
    auto tile = [](uint32_t address, uint64_t n) { return n << 48 | uint64_t(DIM) << 32 | address; };
    Issuer issue{host};
    issue(0, ONE | uint64_t(ROWS) << 16 | 1 << 8 | 1, DIM * 4);
    issue(2, 16384, tile(ACC, ROWS));
    issue(0, 2, ONE | DIM * 4);
    if (busy) {
        issue(2, 16384, tile(ACC | 200, ROWS));
        issue(3, 24576, tile(ACC | FULL, ROWS));
    }
    issue(UNIT, at, (reads ? 600 : 0) | uint64_t(ROWS) << 16);
    r.first = issue.id;
    if (busy) {
        issue(3, 28672, tile(ACC | FULL, ROWS));
        issue(2, 16384, tile(ACC | 300, ROWS));
    }
    if (reads)
        issue(3, OUTPUT, tile(ACC | FULL | 600, ROWS));
    if (step)
        for (Tick t = 0; t < 8000; ++t)
            host.run(t);
    host.run();
    CHECK(device->quiescent());
    r.faults = host.faults;
    const unsigned size = !reads && byte ? 1 : 4;
    const auto out = host.read_bytes(reads ? OUTPUT : at < 60000 ? at : MAIN, ROWS * DIM * size);
    for (unsigned i = 0; i < ROWS * DIM; ++i) {
        int32_t v = int8_t(out[i]);
        if (size == 4)
            std::memcpy(&v, out.data() + 4 * i, 4);
        r.out.push_back(v);
    }
    if (busy)      /* the stores around the unit wrote what they would without it */
        CHECK(host.read_bytes(24576, bytes.size()) == bytes && host.read_bytes(28672, bytes.size()) == bytes);
    return r;
}

/* A Put keeps the channel for all its beats: another sender's short one cannot end it. */
static void put_channel()
{
    DmaFabric dma(Clock{1}, 4, 16);
    const Chunk row{0, 0, 0, 64, 64}, word{64, 0, 0, 16, 16};
    const int store = 0, unit = 0;
    for (Tick t = 0; t < 3; ++t) {
        CHECK(!dma.put_ready(t, row, &store));
        CHECK(!dma.put_ready(t + 1, word, &unit));
    }
    CHECK(dma.put_ready(3, row, &store));
    dma.accept_put(3, {}, row, 1);
    CHECK(!dma.put_ready(3, word, &unit) && dma.put_ready(4, word, &unit));
    dma.accept_put(4, {}, word, 2);
    CHECK(dma.writer().outstanding == 2);
}

static void main_memory()
{
    const UnitPort acc{UnitPort::Acc, LOCAL};
    const Rows wide = rows(3, true), narrow = rows(1, false);
    for (auto element : {UnitPort::I8, UnitPort::I32})
        for (bool reads : {true, false}) {
            UnitPort dram{UnitPort::Dram, ADDRESS};
            dram.element = element;
            const auto &given = reads && element == UnitPort::I8 ? narrow : wide;
            std::vector<int32_t> expected;
            for (const auto &row : given)
                for (int32_t v : row)
                    expected.push_back(!reads && element == UnitPort::I8 ? int8_t(v + 1) : v + 1);
            for (uint64_t at : {MAIN, MAIN + 24})       /* a row that takes several packets */
                for (bool busy : {false, true}) {
                    const auto go = [&](bool functional, bool step, Tick latency) {
                        return over_dma(reads ? dram : acc, reads ? acc : dram, at, functional, step, busy, plus_one, latency);
                    };
                    const auto timed = go(false, false, 5), stepped = go(false, true, 5), slow = go(false, false, 200);
                    CHECK(timed.faults.empty() && timed.out == expected && slow.out == expected);
                    CHECK(go(true, false, 5).out == expected);
                    CHECK(stepped.trace.events == timed.trace.events && stepped.trace.writes == timed.trace.writes);
                    CHECK(timed.trace.writes.size() == ROWS);
                    auto slower = slow.trace.at, faster = timed.trace.at;
                    const int retired = int(Stage::Retired);
                    if (reads)
                        CHECK(slower[slow.first][retired] >= faster[timed.first][retired] + 195);
                }
            for (bool functional : {false, true}) {
                const auto refused = over_dma(reads ? dram : acc, reads ? acc : dram, MAIN, functional, false, true, third_row);
                CHECK(refused.faults.size() == 1 && refused.faults[0].reason == "refused row");
                const auto outside = over_dma(reads ? dram : acc, reads ? acc : dram, 65536 - 128, functional);
                CHECK(!outside.faults.empty() &&
                      outside.faults[0].reason == (reads ? "DMA request failed" : "DMA write failed"));
                const auto wraps = over_dma(reads ? dram : acc, reads ? acc : dram, UINT64_MAX - 100, functional);
                CHECK(wraps.faults.size() == 1 && wraps.faults[0].reason == "UNIT invalid operands");
            }
        }
}

int main()
{
    put_channel();
    main_memory();
    const Rows a = rows(1, false), b = rows(2, false), w = rows(3, true);
    const UnitPort spad{UnitPort::Spad, SRC}, spad2{UnitPort::Spad, OTHER}, acc{UnitPort::Acc, SRC}, acc2{UnitPort::Acc, OTHER};
    const auto mixed = [&](const Rows &x, const Rows &y, int gain) {
        Rows out(ROWS);
        for (unsigned i = 0; i < ROWS; ++i)
            for (unsigned j = 0; j < DIM; ++j)
                out[i][j] = x[i][j] * gain + y[i][j];
        return out;
    };
    check(unit({spad, acc2}, UnitPort::Acc, blend), 0, 0, 3, mixed(a, w, 3), 1);
    check(unit({spad, spad2}, UnitPort::Acc, blend), 0, 4096, 5, mixed(a, b, 5), 1);
    check(unit({spad, spad2}, UnitPort::Acc, blend), 0, 0, 5, mixed(a, a, 5), 2);   /* one bank, one port */

    /* Results into the bank a load is filling wait for its writes, and come out the same. */
    const auto two = unit({spad, spad2}, UnitPort::Acc, blend);
    const auto apart = run(two, 0, 4096, 5, false), beside = run(two, 0, 4096, 5, false, false, 100);
    CHECK(apart.out == beside.out && beside.trace.writes[ROWS - 1] > apart.trace.writes[ROWS - 1]);

    /* A kept row serves every step. */
    auto once = unit({spad, acc2}, UnitPort::Acc, blend);
    once.reads[1].rows = UnitPort::Once;
    check(once, 0, 4, 2, mixed(a, Rows(ROWS, w[4]), 2), 1);

    auto top = unit({acc}, UnitPort::Acc, largest);
    top.state = DIM + 1;
    top.reduces = true;
    Rows most(1, w[0]);
    for (const auto &row : w)
        for (unsigned j = 0; j < DIM; ++j)
            most[0][j] = std::max(most[0][j], row[j]);
    most[0][0] = ROWS;
    check(top, 0, 0, 0, most, 1);

    auto sums = unit({spad}, UnitPort::Acc, running);
    sums.state = DIM;
    Rows prefix = a;
    for (unsigned i = 1; i < ROWS; ++i)
        for (unsigned j = 0; j < DIM; ++j)
            prefix[i][j] += prefix[i - 1][j];
    check(sums, 0, 0, 0, prefix, 1);

    /* Adding to rows that are there: twice into the same place is twice the value. */
    auto adding = unit({spad, acc2}, UnitPort::Acc, blend);
    adding.write.accumulate = true;
    check(adding, 0, 0, 1, mixed(a, w, 1), 1);

    for (bool functional : {false, true}) {
        const auto bad = run(unit({spad, acc2}, UnitPort::Acc, blend), 0, 0, 15, functional);
        CHECK(bad.faults.size() == 2 && bad.faults[0].reason == "refused gain" && bad.trace.writes.empty());
        const auto outside = run(unit({spad, acc2}, UnitPort::Acc, blend), 0, 1020, 1, functional);
        CHECK(outside.faults.size() == 2 && outside.faults[0].reason == "UNIT invalid operands");
    }
    refused("no operand", unit({}, UnitPort::Acc, blend));
    refused("three operands", unit({spad, spad2, acc}, UnitPort::Acc, blend));
    refused("only a kept row", unit({{UnitPort::Acc, SRC, UnitPort::Once}}, UnitPort::Acc, blend));
    refused("two main memory ports", unit({{UnitPort::Dram, SRC}, {UnitPort::Dram, OTHER}}, UnitPort::Acc, blend));
    refused("overlapping fields", unit({spad, {UnitPort::Acc, {1, 8, 16}}}, UnitPort::Acc, blend));
    std::cout << "memory units: operands, kept rows, state, accumulate, ports, order, main memory, faults\n";
}
