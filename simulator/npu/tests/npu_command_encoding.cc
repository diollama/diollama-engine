#include "stage_rig.h"

#include <array>
#include <map>
#include <random>

#include "npu/profiles/gemmini/Commands.h"

/* A program in a design's own encoding runs as the same program in the base's. */

constexpr uint32_t DIM = 16;
constexpr uint64_t A = 4096, B = 8192, D = 12288, C = 32768;

struct Base { uint8_t funct; int config; std::vector<std::array<unsigned, 3>> fields; };   /* reg, low, width */

static const std::vector<Base> bases{
    {0, 0, {{1, 0, 2}, {1, 2, 1}, {1, 3, 2}, {1, 7, 1}, {1, 8, 1}, {1, 9, 1}, {1, 16, 16}, {1, 32, 32},
            {2, 0, 32}, {2, 32, 16}, {2, 48, 16}}},
    {0, 1, {{1, 0, 2}, {1, 2, 1}, {1, 3, 2}, {1, 8, 8}, {1, 16, 16}, {1, 32, 32}, {2, 0, 64}}},
    {0, 2, {{1, 0, 2}, {1, 2, 2}, {1, 4, 2}, {1, 6, 2}, {1, 8, 2}, {1, 10, 2}, {1, 24, 8}, {1, 32, 8},
            {1, 40, 8}, {1, 48, 8}, {1, 56, 8}, {2, 0, 32}, {2, 32, 32}}},
    {2, -1, {{1, 0, 64}, {2, 0, 32}, {2, 32, 16}, {2, 48, 16}}},
    {3, -1, {{1, 0, 64}, {2, 0, 32}, {2, 32, 16}, {2, 48, 16}}},
    {4, -1, {{1, 0, 32}, {1, 32, 16}, {1, 48, 16}, {2, 0, 32}, {2, 32, 16}, {2, 48, 16}}},
    {6, -1, {{1, 0, 32}, {1, 32, 16}, {1, 48, 16}, {2, 0, 32}, {2, 32, 16}, {2, 48, 16}}},
    {8, -1, {{1, 0, 1}, {1, 1, 1}, {1, 2, 1}, {1, 8, 3}, {1, 16, 2}, {1, 18, 2}, {2, 0, 1}, {2, 1, 1}, {2, 2, 1}}},
    {9, -1, {{1, 0, 16}, {1, 16, 16}, {1, 32, 16}, {2, 0, 16}, {2, 16, 16}, {2, 32, 16}}},
    {10, -1, {{1, 0, 64}, {2, 0, 64}}},
    {11, -1, {{1, 0, 64}, {2, 0, 64}}},
    {12, -1, {{1, 0, 64}, {2, 0, 64}}},
    {13, -1, {{1, 0, 64}, {2, 0, 64}}},
};

struct Raw { uint8_t funct; uint64_t rs1, rs2; };

static uint64_t bits(unsigned width) { return width < 64 ? (uint64_t{1} << width) - 1 : UINT64_MAX; }

/* A single tile by hand, then the same product by LOOP_WS. */
static std::vector<Raw> program()
{
    const auto tile = [](uint32_t at) { return uint64_t(DIM) << 48 | uint64_t(DIM) << 32 | at; };
    return {
        {0, ONE | uint64_t(DIM) << 16 | 1 << 8 | 1, DIM},
        {2, A, tile(0)}, {2, B, tile(DIM)}, {2, D, tile(2 * DIM)},
        {0, ONE | 1 << 16 | 4, 1ull << 48},
        {6, tile(DIM), tile(ACC)}, {4, tile(0), tile(2 * DIM)},
        {0, 2, ONE | DIM * 4},
        {3, C, tile(ACC | FULL)},
        {0, ONE | uint64_t(DIM) << 16 | 1 << 8 | 0 << 3 | 1, DIM},
        {0, ONE | uint64_t(DIM) << 16 | 1 << 8 | 1 << 3 | 1, DIM},
        {0, ONE | uint64_t(DIM) << 16 | 1 << 8 | 2 << 3 | 1, 0},
        {9, 3ull << 32 | 2ull << 16 | 1, 1ull << 32 | 1ull << 16 | 1},
        {10, A, B}, {11, 0, C + 4096}, {12, DIM, DIM}, {13, DIM, DIM},
        {8, 1 << 1, 0},
    };
}

static RawCommand command(uint64_t id, const Raw &raw)
{
    RawCommand c{};
    c.command_id  = id;
    c.instruction = uint32_t(raw.funct) << 25 | 0x00b5307b;
    c.rs1 = raw.rs1;
    c.rs2 = raw.rs2;
    return c;
}

struct Seen final : TraceSink
{
    std::vector<std::vector<uint64_t>> events;
    std::vector<std::string> names;
    void command(const CommandEvent &e) override
    {
        events.push_back({e.tick, e.command_id, uint64_t(e.stage), e.parent_id, e.macs, e.faulted});
        if (e.stage == Stage::Retired && !e.parent_id)
            names.push_back(e.name);
    }
    void memory(const MemoryEvent &e) override { events.push_back({e.tick, e.request_id, 100u + e.done, e.address}); }
};

struct Outcome { Seen seen; std::vector<uint8_t> memory; std::size_t faults; std::string reason; };

static Outcome run(const std::vector<Raw> &raws, const GeneratedProfile &design, bool functional)
{
    StandaloneHost host(65536, 7);
    Outcome r;
    auto device = DeviceFactory::instance().create(design.encodings.empty() ? "gemmini" : registered(design),
                                                   HostInterface::RoCC, host, geometry(DIM), timing(0, functional));
    host.attach(*device);
    device->set_trace(&r.seen);
    std::mt19937 rng(5);
    for (const uint64_t at : {A, B, D}) {
        std::vector<uint8_t> v(DIM * DIM);
        for (auto &x : v)
            x = uint8_t(rng());
        host.write_bytes(at, v);
    }
    uint64_t id = 0;
    for (const auto &raw : raws)
        host.issue(command(++id, raw), 0);
    host.run();
    CHECK(device->quiescent() && host.accepts.size() == id);
    r.memory = host.read_bytes(C, 8192);
    r.faults = host.faults.size();
    r.reason = r.faults ? host.faults.front().reason : "";
    return r;
}

/* Any place for each field, in either register, under any number. CONFIG's kinds agree on theirs. */
static GeneratedProfile shuffled(std::mt19937 &rng)
{
    GeneratedProfile design;
    std::vector<uint8_t> numbers;
    for (unsigned f = 0; f < 60; ++f)
        if (std::any_of(bases.begin(), bases.end(), [&](const Base &b) { return b.funct == f; }) || f > 40)
            numbers.push_back(uint8_t(f));
    std::shuffle(numbers.begin(), numbers.end(), rng);
    std::map<uint8_t, std::size_t> at;
    for (const auto &base : bases) {
        if (!at.count(base.funct)) {
            at[base.funct] = design.encodings.size();
            design.encodings.push_back({numbers[design.encodings.size()], {}});
        }
        EncodedPart part{base.funct, base.config, {}};
        for (;;) {   /* first fit of a random order; wide fields first */
            part.fields.clear();
            uint64_t taken[2] = {base.config >= 0 ? uint64_t{3} << 9 : 0, 0};
            auto fields = base.fields;
            std::shuffle(fields.begin(), fields.end(), rng);
            std::stable_sort(fields.begin(), fields.end(), [](auto &x, auto &y) { return x[2] > y[2]; });
            bool fits = true;
            for (const auto &[reg, low, width] : fields) {
                if (base.config >= 0 && reg == 1 && low == 0) {
                    part.fields.push_back({1, 9, 2, 1, 0});
                    continue;
                }
                bool put = false;
                for (unsigned attempt = 0; attempt < 400 && !put; ++attempt) {
                    const unsigned to = rng() % 2, slot = rng() % (65 - width);
                    if (taken[to] & bits(width) << slot)
                        continue;
                    taken[to] |= bits(width) << slot;
                    part.fields.push_back({uint8_t(to + 1), uint8_t(slot), uint8_t(width), uint8_t(reg), uint8_t(low)});
                    put = true;
                }
                fits &= put;
            }
            if (fits)
                break;
        }
        design.encodings[at[base.funct]].parts.push_back(part);
    }
    return design;
}

/* What the design's own encoder does. */
static Raw encoded(const GeneratedProfile &design, const std::vector<Raw> &raws)
{
    for (const auto &e : design.encodings) {
        uint64_t to[2] = {};
        std::size_t found = 0;
        for (const auto &raw : raws)
            for (const auto &part : e.parts) {
                if (part.base != raw.funct || (part.config >= 0 && uint64_t(part.config) != (raw.rs1 & 3)))
                    continue;
                const uint64_t from[] = {raw.rs1, raw.rs2};
                ++found;
                for (const auto &f : part.fields)
                    if (f.width)
                        to[f.reg - 1] |= (from[f.base_reg - 1] >> f.base_low & bits(f.width)) << f.low;
            }
        if (found == raws.size())
            return {e.funct, to[0], to[1]};
    }
    throw std::logic_error("no encoding");
}

static const char *scaled(const StageRow &row)
{
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = std::clamp<int64_t>(row.payload[i] * row.setting, -128, 127);
    return nullptr;
}

/* CONFIG as the base has it, and the setting of stages on loads: placed, or always @fixed. */
static GeneratedProfile with_setting(unsigned width, uint64_t fixed)
{
    GeneratedProfile design;
    design.units = {"scaled"};
    design.dma_to_local.push_back({"scaled", 2, 0, scaled, false});
    design.encodings.push_back({0, {}});
    for (const auto &base : bases) {
        if (base.funct)
            continue;
        EncodedPart part{0, base.config, {}};
        for (const auto &[reg, low, wide] : base.fields)
            part.fields.push_back({uint8_t(reg), uint8_t(low), uint8_t(wide), uint8_t(reg), uint8_t(low)});
        if (base.config == 1)
            part.fields.push_back({1, 5, uint8_t(width), 1, 5, fixed});
        design.encodings[0].parts.push_back(part);
    }
    return design;
}

template<class F>
static void refused(F change)
{
    GeneratedProfile design;
    design.encodings = {{2, {{2, -1, {{1, 0, 64, 1, 0}, {2, 0, 32, 2, 0}, {2, 32, 16, 2, 32}, {2, 48, 16, 2, 48}}}}}};
    change(design);
    try {
        registered(design);
    } catch (const std::invalid_argument &) {
        return;
    }
    CHECK(false && "accepted a bad encoding");
}

int main()
{
    std::mt19937 rng(11);
    const auto plain = program();
    for (const bool functional : {false, true}) {
        const auto stock = run(plain, {}, functional);
        CHECK(!stock.faults);
        for (unsigned round = 0; round < 40; ++round) {
            const auto design = shuffled(rng);
            std::vector<Raw> raws;
            for (const auto &raw : plain)
                raws.push_back(encoded(design, {raw}));
            const auto r = run(raws, design, functional);
            CHECK(!r.faults && r.memory == stock.memory && r.seen.events == stock.seen.events &&
                  r.seen.names == stock.seen.names);
        }

        /* LOOP_WS in three commands: narrow addresses and counts, and a stride that is always DIM. */
        GeneratedProfile design;
        design.encodings = {
            {9, {{10, -1, {{1, 0, 40, 1, 0}, {2, 0, 40, 2, 0}}},
                 {9, -1, {{1, 40, 5, 1, 0}, {1, 45, 5, 1, 16}, {1, 50, 5, 1, 32}, {2, 40, 8, 2, 0}, {2, 48, 8, 2, 16},
                          {2, 56, 8, 2, 32}}}}},
            {10, {{11, -1, {{1, 0, 40, 1, 0}, {2, 0, 40, 2, 0}}},
                  {12, -1, {{1, 40, 24, 1, 0}, {2, 40, 24, 2, 0}}}}},
            {8, {{13, -1, {{0, 0, 0, 1, 0, DIM}, {1, 0, 24, 2, 0}}},
                 {8, -1, {{2, 0, 1, 1, 0}, {2, 1, 1, 1, 1}, {2, 2, 1, 1, 2}, {2, 3, 3, 1, 8}, {2, 6, 2, 1, 16},
                          {2, 8, 2, 1, 18}, {2, 10, 1, 2, 0}, {2, 11, 1, 2, 1}, {2, 12, 1, 2, 2}}}}}};
        std::vector<Raw> raws(plain.begin(), plain.end() - 6);
        const auto *loop = &plain[plain.size() - 6];
        raws.push_back(encoded(design, {loop[1], loop[0]}));
        raws.push_back(encoded(design, {loop[2], loop[3]}));
        raws.push_back(encoded(design, {loop[4], loop[5]}));
        const auto r = run(raws, design, functional);
        CHECK(!r.faults && r.memory == stock.memory && r.seen.names.size() == stock.seen.names.size() - 3);
        CHECK(std::count(r.seen.names.begin(), r.seen.names.end(), "LOOP_WS") == 1);

        /* The base's own LOOP_WS_CONFIG: bits where the design has none, and a number it gave up. */
        CHECK(run({plain.begin(), plain.end()}, design, functional).faults);
        CHECK(run({{11, 0, 0}}, design, functional).reason == "no command of the design has this funct7");
        CHECK(run({{8, 0, uint64_t{1} << 40}}, design, functional).reason ==
              "operand bits outside the fields of the design's command");
    }

    /* A setting the design fixes is the one a program would send. */
    auto asking = plain;
    for (auto &raw : asking)
        if (raw.funct == 0 && (raw.rs1 & 3) == 1)
            raw.rs1 |= 2 << 5;
    const auto sent = run(asking, with_setting(3, 0), false), fixed = run(plain, with_setting(0, 2), false);
    CHECK(!sent.faults && !fixed.faults && sent.memory == fixed.memory && sent.seen.events == fixed.seen.events);
    CHECK(run(plain, with_setting(3, 0), false).memory == run(plain, {}, false).memory && sent.memory != run(plain, {}, false).memory);

    /* A copy of MVIN, and stages that take the rows of one of the two. */
    GeneratedProfile twice = with_setting(3, 0);
    twice.encodings = {{50, {{2, -1, {{1, 0, 64, 1, 0}, {2, 0, 32, 2, 0}, {2, 32, 16, 2, 32}, {2, 48, 16, 2, 48}}}}, 1, "MVIN_COPY"}};
    twice.dma_to_local[0].always = true;
    twice.dma_to_local[0].apply = [](const StageRow &row) -> const char * {
        for (uint32_t i = 0; i < row.lanes; ++i)
            row.payload[i] = 0;
        return nullptr;
    };
    auto copied = plain;
    for (auto &raw : copied)
        if (raw.funct == 2 && raw.rs1 == B)
            raw.funct = 50;
    const auto stock = run(plain, {}, false);
    for (const uint64_t takes : {uint64_t{1} << 32, uint64_t{1} << 2}) {
        twice.dma_to_local[0].commands = takes;
        const auto by_copy = run(copied, twice, false), by_base = run(plain, twice, false);
        CHECK(!by_copy.faults && !by_base.faults && by_copy.memory != stock.memory);
        CHECK((by_base.memory == stock.memory) == (takes >> 32 != 0));
        CHECK(std::count(by_copy.seen.names.begin(), by_copy.seen.names.end(), "MVIN_COPY") == 1);
    }

    refused([](auto &d) { d.encodings[0].copy = 1; });
    refused([](auto &d) { d.encodings[0].funct = 3; });
    refused([](auto &d) { d.encodings.push_back(d.encodings[0]); });
    refused([](auto &d) { d.encodings[0].parts[0].base = 126; });
    refused([](auto &d) { d.encodings[0].parts[0].fields[2].low = 20; });
    refused([](auto &d) { d.encodings[0].parts[0].fields[3].low = 60; });
    refused([](auto &d) { d.encodings[0].parts.push_back({3, -1, {}}); });
    std::cout << "command encoding: moved, renumbered, merged and fixed fields\n";
}
