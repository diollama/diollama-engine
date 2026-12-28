#include "stage_rig.h"

#include <array>
#include <random>

/* The banks' paths and ports, the transposer and the pooling of a design. */
constexpr unsigned DIM = 16, OUTPUT = 32768, BANK = 4096, COMPUTE = 11;

static const char *same(const BlockRow &) { return nullptr; }

static const char *negated(const BlockRow &row)
{
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = -std::max<int64_t>(row.payload[i], -127);
    return nullptr;
}

static const char *more(const BlockRow &row)
{
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = std::min<int64_t>(row.payload[i] + 1, 127);
    return nullptr;
}

template<bool least>
static const char *pooled(const BlockRow &row)
{
    CHECK(row.stored);
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = least ? std::min(row.payload[i], row.stored[i]) : std::max(row.payload[i], row.stored[i]);
    return nullptr;
}

/* What the base keeps: the row that comes, on top of the one that is there if the command says so. */
static const char *kept(const BlockRow &row)
{
    CHECK(row.stored);
    for (uint32_t i = 0; row.accumulate && i < row.lanes; ++i)
        row.payload[i] = int32_t(uint32_t(row.payload[i]) + uint32_t(row.stored[i]));
    return nullptr;
}

static const char *held(const StageRow &) { return nullptr; }

struct Trace final : TraceSink
{
    std::vector<std::array<uint64_t, 3>> events;
    void command(const CommandEvent &e) override { events.push_back({e.tick, e.command_id, uint64_t(e.stage)}); }
    void memory(const MemoryEvent &e) override { events.push_back({e.tick, e.request_id, e.done ? 101u : 100u}); }
};

struct Result
{
    Trace trace;
    std::vector<uint8_t> bytes;
    int8_t at(unsigned i) const { return int8_t(bytes[i]); }
    Tick end() const { return trace.events.back()[0]; }
    Tick of(uint64_t command) const
    {
        Tick last = 0;
        for (const auto &e : trace.events)
            if (e[1] == command && e[2] < 100)
                last = std::max<Tick>(last, e[0]);
        return last;
    }
};

/* Loads of 16 and of 5 columns into banks 0 and 1, a pass, and stores of its result, of both
 * banks and of a pooled window. */
static Result run(const GeneratedProfile *design, bool ws, bool a_transpose, bool b_transpose)
{
    StandaloneHost host(65536, 5);
    auto device = DeviceFactory::instance().create(design ? registered(*design) : "gemmini", HostInterface::RoCC,
                                                   host, geometry(DIM), timing(0, false));
    host.attach(*device);
    Result r;
    device->set_trace(&r.trace);
    std::mt19937 rng(7);
    std::vector<uint8_t> bytes(4 * DIM * DIM);
    for (auto &b : bytes)
        b = uint8_t(rng());
    host.write_bytes(4096, bytes);
    auto tile = [](uint32_t address, unsigned cols = DIM) { return uint64_t(DIM) << 48 | uint64_t(cols) << 32 | address; };
    constexpr uint64_t SMALL = 0x3b800000ull << 32;
    Issuer issue{host};
    issue(0, ONE | DIM << 16 | 1 << 8 | 1, DIM);
    issue(2, 4096, tile(0));
    issue(2, 4096 + DIM * DIM, tile(BANK));
    issue(2, 4096 + 2 * DIM * DIM, tile(BANK, 5));            /* over part of the rows above */
    issue(0, ONE | 1 << 16 | (ws ? 4 : 0) | a_transpose << 8 | b_transpose << 9, 1ull << 48);
    for (unsigned i = 0; i < 4; ++i)                          /* bank 0 again, while the pass reads it */
        issue(2, 4096 + 3 * DIM * DIM, tile(64 + i * DIM));
    issue(6, ws ? tile(BANK) : tile(0xffffffffu), tile(ACC));
    issue(4, tile(0), ws ? tile(0xffffffffu) : tile(BANK));
    CHECK(issue.id == COMPUTE);
    issue(0, 2, SMALL | DIM);
    issue(3, OUTPUT, tile(ACC));
    issue(0, 2, ONE | DIM);
    issue(3, OUTPUT + DIM * DIM, tile(0));
    issue(3, OUTPUT + 2 * DIM * DIM, tile(BANK));
    issue(3, OUTPUT + 3 * DIM * DIM, tile(64));
    /* 4 x 4 pixels in windows of 2 x 2. */
    issue(0, 2 | 2 << 4 | 2 << 6 | 2ull << 24 | 2ull << 32 | 2ull << 40 | 4ull << 48 | 4ull << 56, ONE | DIM);
    issue(3, OUTPUT + 4 * DIM * DIM, tile(0));
    host.run();
    CHECK(device->quiescent() && host.faults.empty());
    r.bytes = host.read_bytes(OUTPUT, 4 * DIM * DIM + 4 * DIM);
    return r;
}

int main()
{
    struct { bool ws, a, b; } flows[] = {{true, false, false}, {true, true, false}, {true, false, true}, {false, false, false},
                                         {false, true, false}, {false, true, true}};
    GeneratedProfile base;
    base.units = {"Own"};
    base.pool = Block{"Own", 0, pooled<false>};
    base.transposer = Block{"Own", 0, same};
    for (auto *path : {&base.spad_read, &base.spad_write, &base.acc_read})
        path->push_back({"Own", same});
    base.acc_write.push_back({"Own", kept});
    for (const auto &f : flows) {
        const auto was = run(nullptr, f.ws, f.a, f.b), now = run(&base, f.ws, f.a, f.b);
        CHECK(was.bytes == now.bytes);
        CHECK(was.trace.events == now.trace.events);
    }
    const auto was = run(nullptr, true, false, false);

    /* A path is of its banks alone, and each element passes it once: a load of part of a row too. */
    for (const bool write : {false, true}) {
        GeneratedProfile design;
        design.units = {"Own"};
        (write ? design.spad_write : design.spad_read).push_back({"Own", more, 1u << 1});
        const auto now = run(&design, true, false, false);
        for (unsigned i = 0; i < DIM * DIM; ++i) {
            const unsigned at = 2 * DIM * DIM + i;
            CHECK(now.at(DIM * DIM + i) == was.at(DIM * DIM + i));
            CHECK(now.at(at) == std::min(was.at(at) + 1, 127));
        }
        CHECK(!std::equal(now.bytes.begin(), now.bytes.begin() + DIM * DIM, was.bytes.begin()));   /* the weights */
        CHECK(now.trace.events == was.trace.events);
    }
    /* Each user of a bank has a way of its own: what the store reads of bank 1 is changed, and the weights are not. */
    {
        GeneratedProfile design;
        design.units = {"Own"};
        design.spad_read.push_back({"Own", more, 1u << 1, 1u << Stores});
        const auto now = run(&design, true, false, false);
        CHECK(std::equal(now.bytes.begin(), now.bytes.begin() + DIM * DIM, was.bytes.begin()));
        CHECK(!std::equal(now.bytes.begin() + 2 * DIM * DIM, now.bytes.begin() + 3 * DIM * DIM, was.bytes.begin() + 2 * DIM * DIM));
        design.spad_read[0].users = 1u << ReadA | 1u << ReadB | 1u << ReadD;
        const auto other = run(&design, true, false, false);
        CHECK(!std::equal(other.bytes.begin(), other.bytes.begin() + DIM * DIM, was.bytes.begin()));
        CHECK(std::equal(other.bytes.begin() + DIM * DIM, other.bytes.end(), was.bytes.begin() + DIM * DIM));
    }
    for (const bool write : {false, true}) {
        GeneratedProfile design;
        design.units = {"Own"};
        (write ? design.acc_write : design.acc_read).push_back({"Own", negated});
        const auto now = run(&design, true, false, false);
        CHECK(!std::equal(now.bytes.begin(), now.bytes.begin() + DIM * DIM, was.bytes.begin()));
        CHECK(std::equal(now.bytes.begin() + DIM * DIM, now.bytes.end(), was.bytes.begin() + DIM * DIM));
    }

    GeneratedProfile design;
    design.units = {"Own"};
    design.pool = Block{"Own", 0, pooled<true>};
    const auto least = run(&design, true, false, false);
    for (unsigned lane = 0; lane < DIM; ++lane) {
        const unsigned in = DIM * DIM + lane, out = 4 * DIM * DIM + lane;
        const int found = std::min({was.at(in), was.at(in + DIM), was.at(in + 4 * DIM), was.at(in + 5 * DIM)});
        CHECK(least.at(out) == found);
    }

    /* Only what is transposed passes the transposer. */
    design = {};
    design.units = {"Own"};
    design.transposer = Block{"Own", 0, negated};
    for (const auto &f : flows) {
        const auto now = run(&design, f.ws, f.a, f.b), usual = run(nullptr, f.ws, f.a, f.b);
        const bool passes = f.ws ? f.a || f.b : !f.a || f.b;
        CHECK(std::equal(now.bytes.begin(), now.bytes.begin() + DIM * DIM, usual.bytes.begin()) != passes);
        CHECK(now.trace.events == usual.trace.events);
    }

    /* A second port lets a load in while the array reads; registers behind the port take their time. */
    design = {};
    design.spad_wires.assign(4, SpadWires{0, 0, 0, 1});
    const auto split = run(&design, true, false, false);
    CHECK(split.bytes == was.bytes);
    CHECK(split.trace.events != was.trace.events);
    CHECK(split.end() <= was.end());
    /* Every user on a port of its own never waits longer; all on one port, whichever, is the base. */
    design.spad_wires.assign(4, SpadWires{0, 1, 2, 3});
    const auto apart = run(&design, true, false, false);
    CHECK(apart.bytes == was.bytes);
    CHECK(apart.end() <= split.end());
    design.spad_wires.assign(4, SpadWires{2, 2, 2, 2});
    CHECK(run(&design, true, false, false).trace.events == was.trace.events);
    design = {};
    design.units = {"Own"};
    design.spad_read_latency = 6;
    for (auto &stages : design.spad_to_mesh)
        stages.push_back({"Own", 6, 0, held, true});
    const auto late = run(&design, true, false, false);
    /* The array waits for them. Stores may end sooner: the registers also hold more rows on their way. */
    CHECK(late.bytes == was.bytes);
    CHECK(late.of(COMPUTE) == was.of(COMPUTE) + 6);

    for (auto change : {+[](GeneratedProfile &d) { d.pool = Block{"Own", 1, same}; }, +[](GeneratedProfile &d) { d.transposer = Block{"Own", 1, same}; },
                        +[](GeneratedProfile &d) { d.spad_read.push_back({"Own", nullptr}); }, +[](GeneratedProfile &d) { d.acc_write.push_back({"Own", same, 0}); },
                        +[](GeneratedProfile &d) { d.spad_write.push_back({"Nobody", same}); }}) {
        GeneratedProfile wrong;
        wrong.units = {"Own"};
        change(wrong);
        bool thrown = false;
        try {
            registered(wrong);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        CHECK(thrown);
    }
}
