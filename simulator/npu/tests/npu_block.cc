#include "stage_rig.h"

#include <array>
#include <random>

constexpr unsigned DIM = 16, OUTPUT = 32768, ACCUMULATE = 1u << 30;

/* The base's own functions, written again: a design that computes these is the base. */
static float as_float(uint32_t bits)
{
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static const char *load(const BlockRow &row)
{
    CHECK(!row.stored);
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = int64_t(std::clamp(std::nearbyint(float(row.payload[i]) * as_float(row.scale_bits)), -128.f, 127.f));
    return nullptr;
}

static const char *output(const BlockRow &row)
{
    for (uint32_t i = 0; i < row.lanes; ++i) {
        const int64_t v = row.relu ? std::max<int64_t>(row.payload[i], 0) : row.payload[i];
        row.payload[i] = int64_t(std::clamp(std::nearbyint(float(v) * as_float(row.scale_bits)), -128.f, 127.f));
    }
    return nullptr;
}

static const char *sum(const BlockRow &row)
{
    CHECK(row.stored);
    for (uint32_t i = 0; row.accumulate && i < row.lanes; ++i)
        row.payload[i] = int32_t(uint32_t(row.payload[i]) + uint32_t(row.stored[i]));
    return nullptr;
}

static const char *largest(const BlockRow &row)
{
    for (uint32_t i = 0; row.accumulate && i < row.lanes; ++i)
        row.payload[i] = std::max(row.payload[i], row.stored[i]);
    return nullptr;
}

static const char *negated(const BlockRow &row)
{
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = std::min<int64_t>(-row.payload[i], 127);
    return nullptr;
}

static const char *refused(const BlockRow &) { return "refused row"; }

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
    std::size_t faults = 0;
};

static Result run(const GeneratedProfile *design, uint32_t load_scale, uint32_t out_scale, bool relu)
{
    StandaloneHost host(65536, 5);
    auto device = DeviceFactory::instance().create(design ? registered(*design) : "gemmini", HostInterface::RoCC,
                                                   host, geometry(DIM), timing(0, false));
    host.attach(*device);
    Result r;
    device->set_trace(&r.trace);
    std::mt19937 rng(3);
    std::vector<uint8_t> bytes(3 * 4 * DIM * DIM);
    for (auto &b : bytes)
        b = uint8_t(rng());
    /* Sums small enough that the output scale does not clip them all. */
    for (std::size_t i = 4 * DIM * DIM; i < bytes.size(); i += 4) {
        const int32_t v = int32_t(rng()) >> 20;
        std::memcpy(&bytes[i], &v, 4);
    }
    host.write_bytes(4096, bytes);
    auto tile = [](uint32_t address) { return uint64_t(DIM) << 48 | uint64_t(DIM) << 32 | address; };
    Issuer issue{host};
    issue(0, uint64_t(load_scale) << 32 | DIM << 16 | 1 << 8 | 1, DIM);
    issue(2, 4096, tile(0));                                  /* narrow, scaled */
    issue(0, ONE | DIM << 16 | 1 << 8 | 1 << 3 | 1, DIM * 4);
    issue(1, 4096 + 4 * DIM * DIM, tile(ACC));
    issue(1, 4096 + 8 * DIM * DIM, tile(ACC | ACCUMULATE));
    issue(0, uint64_t(relu) << 2 | 2, uint64_t(out_scale) << 32 | DIM);
    issue(3, OUTPUT, tile(0));
    issue(3, OUTPUT + DIM * DIM, tile(ACC));                  /* narrow, activated and scaled */
    issue(0, 2, uint64_t(out_scale) << 32 | DIM * 4);
    issue(3, OUTPUT + 2 * DIM * DIM, tile(ACC | FULL));
    host.run();
    CHECK(device->quiescent());
    r.bytes = host.read_bytes(OUTPUT, 6 * DIM * DIM);
    r.faults = host.faults.size();
    return r;
}

int main()
{
    constexpr uint32_t HALF = 0x3f000000, ONE_F = 0x3f800000, SMALL = 0x3d800000;
    GeneratedProfile same;
    same.units = {"Load_scale", "Output_scale", "Accumulate"};
    same.load_scale = Block{"Load_scale", 0, load};
    same.output_scale = Block{"Output_scale", 0, output};
    same.acc_write.push_back({"Accumulate", sum});
    for (const uint32_t in : {HALF, ONE_F})
        for (const uint32_t out : {SMALL, ONE_F})
            for (const bool relu : {false, true}) {
                const auto base = run(nullptr, in, out, relu), own = run(&same, in, out, relu);
                CHECK(!base.faults && !own.faults);
                CHECK(base.bytes == own.bytes);
                CHECK(base.trace.events == own.trace.events);
            }

    const auto base = run(nullptr, ONE_F, SMALL, false);
    auto lane = [](const Result &r, unsigned i) { int32_t v; std::memcpy(&v, &r.bytes[2 * DIM * DIM + 4 * i], 4); return v; };
    GeneratedProfile design;
    design.units = {"Own"};
    design.load_scale = Block{"Own", 0, negated};
    const auto loaded = run(&design, ONE_F, SMALL, false);
    for (unsigned i = 0; i < DIM * DIM; ++i)
        CHECK(int8_t(loaded.bytes[i]) == std::min(-int(int8_t(base.bytes[i])), 127));
    CHECK(std::equal(base.bytes.begin() + DIM * DIM, base.bytes.end(), loaded.bytes.begin() + DIM * DIM));

    design = {};
    design.units = {"Own"};
    design.acc_write.push_back({"Own", largest});
    const auto kept = run(&design, ONE_F, SMALL, false);
    unsigned less = 0;
    for (unsigned i = 0; i < DIM * DIM; ++i)
        less += lane(kept, i) != lane(base, i);
    CHECK(less > DIM * DIM / 2);
    CHECK(kept.trace.events == base.trace.events);

    /* Registers in the output scaler make a store later and change nothing else. */
    auto slower = same;
    slower.output_scale->latency = 7;
    const auto late = run(&slower, HALF, SMALL, true), usual = run(&same, HALF, SMALL, true);
    CHECK(late.bytes == usual.bytes);
    CHECK(late.trace.events.back()[0] > usual.trace.events.back()[0]);

    design = {};
    design.units = {"Own"};
    design.load_scale = Block{"Own", 0, refused};
    CHECK(run(&design, ONE_F, SMALL, false).faults);
    for (auto change : {+[](GeneratedProfile &d) { d.acc_write.push_back({"Nobody", sum}); },
                        +[](GeneratedProfile &d) { d.load_scale = Block{"Own", 2, load}; },
                        +[](GeneratedProfile &d) { d.output_scale = Block{"Nobody", 0, output}; }}) {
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
