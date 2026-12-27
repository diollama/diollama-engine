#include "stage_rig.h"

#include <array>
#include <random>

/* Stages that keep something from row to row, and stages whose time is in the values. */
constexpr unsigned DIM = 16, OUTPUT = 32768, COMPUTE = 6;

/* The sum of the rows of a command so far. */
static const char *running(const StageRow &row)
{
    for (uint32_t i = 0; i < row.lanes; ++i) {
        row.state[i] = row.index ? row.state[i] + row.payload[i] : row.payload[i];
        row.payload[i] = std::clamp<int64_t>(row.state[i], -128, 127);
    }
    return nullptr;
}

static const char *held(const StageRow &) { return nullptr; }
static uint32_t once(const StageRow &) { return 1; }

/* A cycle for every two values that are not zero. */
static uint32_t nonzero(const StageRow &row)
{
    uint32_t count = 0;
    for (uint32_t i = 0; i < row.lanes; ++i)
        count += row.payload[i] != 0;
    return (count + 1) / 2;
}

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
    Tick of(uint64_t command) const
    {
        Tick last = 0;
        for (const auto &e : trace.events)
            if (e[1] == command && e[2] < 100)
                last = std::max<Tick>(last, e[0]);
        return last;
    }
};

/* A of @dense nonzero values a row, weights, @passes one after the other, and stores of the sums and of A. */
static Result run(const GeneratedProfile *design, unsigned dense, bool functional = false, unsigned passes = 1)
{
    StandaloneHost host(65536, 5);
    auto device = DeviceFactory::instance().create(design ? registered(*design) : "gemmini", HostInterface::RoCC,
                                                   host, geometry(DIM), timing(0, functional));
    host.attach(*device);
    Result r;
    device->set_trace(&r.trace);
    std::mt19937 rng(9);
    std::vector<uint8_t> bytes(2 * DIM * DIM);
    for (unsigned i = 0; i < DIM * DIM; ++i)
        bytes[i] = i % DIM < dense ? 1 + rng() % 90 : 0;
    for (unsigned i = DIM * DIM; i < 2 * DIM * DIM; ++i)
        bytes[i] = uint8_t(rng());
    host.write_bytes(4096, bytes);
    auto tile = [](uint32_t address) { return uint64_t(DIM) << 48 | uint64_t(DIM) << 32 | address; };
    Issuer issue{host};
    issue(0, ONE | DIM << 16 | 1 << 8 | 1, DIM);
    issue(2, 4096, tile(0));
    issue(2, 4096 + DIM * DIM, tile(DIM));
    issue(0, ONE | 1 << 16 | 4, 1ull << 48);
    for (unsigned i = 0; i < passes; ++i) {
        issue(6, tile(DIM), tile(ACC));
        issue(4, tile(0), tile(0xffffffffu));
        CHECK(i || issue.id == COMPUTE);
    }
    issue(0, 2, 0x3b800000ull << 32 | DIM);
    issue(3, OUTPUT, tile(ACC));
    issue(3, OUTPUT + DIM * DIM, tile(0));
    host.run();
    CHECK(device->quiescent() && host.faults.empty());
    r.bytes = host.read_bytes(OUTPUT, 2 * DIM * DIM);
    return r;
}

int main()
{
    const auto base = run(nullptr, 5);

    /* The state is of one command: each load starts anew. Its rows take the time they took. */
    GeneratedProfile sums;
    sums.units = {"Own"};
    sums.dma_to_local.push_back({"Own", 0, 0, running, true});
    sums.dma_to_local.back().state = DIM;
    for (const bool functional : {false, true}) {
        const auto now = run(&sums, 5, functional);
        for (unsigned lane = 0; lane < DIM; ++lane) {
            int sum = 0;
            for (unsigned r = 0; r < DIM; ++r) {
                const unsigned at = DIM * DIM + r * DIM + lane;
                sum += base.at(at);
                CHECK(now.at(at) == std::min(sum, 127));
            }
        }
    }

    /* One cycle a row, said by its values, is the array's own pace. */
    GeneratedProfile steady, skipping;
    steady.units = skipping.units = {"Own"};
    steady.spad_to_mesh[0].push_back({"Own", 0, 0, held, true});
    skipping.spad_to_mesh[0] = steady.spad_to_mesh[0];
    steady.spad_to_mesh[0].back().busy = once;
    skipping.spad_to_mesh[0].back().busy = nonzero;
    const auto same = run(&steady, 5);
    CHECK(same.bytes == base.bytes && same.trace.events == base.trace.events);
    for (const unsigned dense : {0u, 2u, 5u, 9u, 16u}) {
        const auto now = run(&skipping, dense), usual = run(nullptr, dense);
        const unsigned cycles = std::max(1u, (dense + 1) / 2);
        CHECK(now.bytes == usual.bytes);
        CHECK(now.of(COMPUTE) == usual.of(COMPUTE) + DIM * (cycles - 1));
    }

    /* A FIFO with room for every row that waits changes nothing. A shallower one holds the reads
     * back: one pass ends when it did, for its rows still enter one after the other, but the
     * passes behind it read later. */
    for (const unsigned depth : {1u, 3u, 64u}) {
        auto design = skipping;
        design.spad_to_mesh[0].back().queue = depth;
        const auto now = run(&design, 16), open = run(&skipping, 16);
        CHECK(now.bytes == open.bytes);
        CHECK(now.of(COMPUTE) == open.of(COMPUTE));
        const auto queued = run(&design, 16, false, 4), endless = run(&skipping, 16, false, 4);
        CHECK(queued.bytes == endless.bytes);
        CHECK((queued.trace.events == endless.trace.events) == (depth == 64));
    }

    /* A store's rows, on either side of pooling. */
    for (const bool out : {false, true}) {
        GeneratedProfile design;
        design.units = {"Own"};
        auto &stages = out ? design.store_to_dma : design.acc_to_store;
        stages.push_back({"Own", 0, 0, held, true});
        stages.back().busy = once;
        const auto quick = run(&design, 5);
        CHECK(quick.bytes == base.bytes && quick.trace.events == base.trace.events);
        stages.back().busy = [](const StageRow &row) { return row.index % 2 ? 9u : 1u; };
        const auto slow = run(&design, 5);
        CHECK(slow.bytes == base.bytes);
        CHECK(slow.trace.events.back()[0] > base.trace.events.back()[0]);
    }

    for (const bool twice : {false, true}) {
        GeneratedProfile wrong;
        wrong.units = {"Own"};
        for (unsigned n = 0; n < 1u + twice; ++n) {
            auto &stages = twice ? wrong.spad_to_mesh[0] : wrong.store_to_dma;
            stages.push_back({"Own", 0, 0, held, true});
            stages.back().queue = 2;
        }
        bool thrown = false;
        try {
            registered(wrong);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        CHECK(thrown);
    }
    for (const bool load : {false, true}) {
        GeneratedProfile wrong;
        wrong.units = {"Own"};
        auto &stages = load ? wrong.dma_to_local : wrong.mesh_to_acc;
        stages.push_back({"Own", 0, 0, held, true});
        stages.back().busy = once;
        bool thrown = false;
        try {
            registered(wrong);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        CHECK(thrown);
    }
}
