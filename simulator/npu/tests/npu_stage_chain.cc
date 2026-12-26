#include "stage_rig.h"

#include <functional>
#include <map>
#include <random>
#include <tuple>

/* Two stages in a row at one place must equal, in every byte and tick, the one
 * stage that does both. The two do not commute, so their order shows. */
constexpr unsigned DIM = 16, PRODUCT = 32768, NARROW = 36864, WIDE = 40960;

static int64_t clip(int64_t v, bool wide)
{
    return wide ? int32_t(uint32_t(uint64_t(v))) : std::clamp<int64_t>(v, -128, 127);
}

static const char *add(const StageRow &row)
{
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = clip(row.payload[i] + 3, row.wide);
    return nullptr;
}

static const char *twice(const StageRow &row)
{
    for (uint32_t i = 0; i < row.lanes; ++i)
        row.payload[i] = clip(row.payload[i] * 2, row.wide);
    return nullptr;
}

static const char *both(const StageRow &row)
{
    add(row);
    return twice(row);
}

static const char *refuse(const StageRow &) { return "refused row"; }

struct Trace final : TraceSink
{
    std::vector<std::tuple<Tick, uint64_t, int>> events;
    std::map<std::string, std::vector<std::pair<Tick, Tick>>> spans;
    std::vector<Tick> puts;
    void command(const CommandEvent &e) override { events.emplace_back(e.tick, e.command_id, int(e.stage)); }
    void memory(const MemoryEvent &e) override
    {
        events.emplace_back(e.tick, e.request_id, 100 + 2 * int(e.op) + e.done);
        if (e.op == MemoryOp::Write && !e.done)
            puts.push_back(e.tick);
    }
    void span(const UnitSpan &s) override { spans[s.unit].emplace_back(s.begin, s.end); }
};

struct Result
{
    Trace trace;
    std::vector<uint8_t> product, narrow, wide;
    std::vector<StandaloneHost::Fault> faults;
    bool same(const Result &o) const
    {
        return product == o.product && narrow == o.narrow && wide == o.wide;
    }
};

static std::vector<uint8_t> input(unsigned seed, unsigned size)
{
    std::mt19937 rng(seed);
    std::vector<uint8_t> bytes(size);
    for (auto &b : bytes)
        b = uint8_t(rng());
    return bytes;
}

/* A * B + D to ACC and out at both widths, and an int32 tile through ACC. */
static Result run(const GeneratedProfile &design, bool ws, bool functional = false)
{
    StandaloneHost host(65536, 5);
    auto device = DeviceFactory::instance().create(registered(design), HostInterface::RoCC, host, geometry(),
                                                   timing(0, functional));
    host.attach(*device);
    Result r;
    device->set_trace(&r.trace);
    for (unsigned i = 0; i < 3; ++i)
        host.write_bytes(4096 * (i + 1), input(i + 1, DIM * DIM));
    host.write_bytes(16384, input(9, DIM * DIM * 4));
    auto tile = [](uint32_t address) { return uint64_t(DIM) << 48 | uint64_t(DIM) << 32 | address; };
    Issuer issue{host};
    issue(0, ONE | uint64_t(DIM) << 16 | 1 << 8 | 1, DIM);
    for (unsigned i = 0; i < 3; ++i)
        issue(2, 4096 * (i + 1), tile(i * DIM));
    issue(0, ONE | uint64_t(DIM) << 16 | 1 << 8 | 1 << 3 | 1, DIM * 4);
    issue(1, 16384, tile(ACC | 64));
    issue(0, ONE | 1 << 16 | (ws ? 4 : 1 << 8), 1ull << 48);
    const uint32_t a = 0, b = DIM, d = 2 * DIM;
    issue(6, tile(ws ? b : d), tile(ACC));
    issue(4, tile(a), tile(ws ? d : b));
    issue(0, 2, ONE | DIM * 4);
    issue(3, PRODUCT, tile(ACC | FULL));
    issue(3, NARROW, tile(ACC));
    issue(3, WIDE, tile(ACC | FULL | 64));
    host.run();
    r.faults = host.faults;
    CHECK(device->quiescent() && host.accepts.size() == issue.id);
    r.product = host.read_bytes(PRODUCT, DIM * DIM * 4);
    r.narrow = host.read_bytes(NARROW, DIM * DIM * 4);
    r.wide = host.read_bytes(WIDE, DIM * DIM * 4);
    return r;
}

struct Place
{
    const char *name;
    std::function<Stages &(GeneratedProfile &)> at;
    bool array;
};

static GeneratedProfile with(const Place &place, Stages stages)
{
    GeneratedProfile design;
    for (const auto &stage : stages)
        design.units.insert(stage.unit);
    place.at(design) = std::move(stages);
    return design;
}

static void refused(const char *what, const GeneratedProfile &design)
{
    try {
        register_generated(DeviceFactory::instance(), std::string("refused-") + what, design);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error(std::string("accepted ") + what);
}

int main()
{
    std::vector<Place> places = {
        {"mesh_to_acc", [](auto &p) -> Stages & { return p.mesh_to_acc; }, true},
        {"dma_to_local", [](auto &p) -> Stages & { return p.dma_to_local; }, false},
        {"acc_to_store", [](auto &p) -> Stages & { return p.acc_to_store; }, false},
        {"store_to_dma", [](auto &p) -> Stages & { return p.store_to_dma; }, false}};
    for (unsigned port = 0; port < 3; ++port)
        places.push_back({"spad_to_mesh", [port](auto &p) -> Stages & { return p.spad_to_mesh[port]; }, true});

    for (bool ws : {true, false}) {
        const auto stock = run({}, ws);
        CHECK(stock.faults.empty());
        for (const auto &place : places) {
            const auto any = RowStage::Any;
            std::vector<RowStage::Flow> flows{RowStage::Both};
            if (place.array)
                flows.push_back(ws ? RowStage::WS : RowStage::OS);
            for (auto flow : flows) {
                const RowStage first{"First", 2, 0, add, true, any, flow}, second{"Second", 5, 0, twice, true, any, flow};
                const auto chain = run(with(place, {first, second}), ws);
                const auto single = run(with(place, {{"Both", 7, 0, both, true, any, flow}}), ws);
                CHECK(chain.faults.empty() && single.faults.empty());
                CHECK(chain.same(single) && !chain.same(stock));
                CHECK(chain.trace.events == single.trace.events);
                CHECK(run(with(place, {first, second}), ws, true).same(chain));
                /* Each stage has a lane of its own, end to end. */
                const auto &f = chain.trace.spans.at("First"), &s = chain.trace.spans.at("Second");
                const auto &b = single.trace.spans.at("Both");
                CHECK(f.size() == b.size() && s.size() == b.size() && chain.trace.spans.size() == 2);
                for (unsigned i = 0; i < b.size(); ++i)
                    CHECK(f[i].first == b[i].first && f[i].second == s[i].first && s[i].second == b[i].second);
                CHECK(!run(with(place, {second, first}), ws).same(chain));
            }
            if (place.array) {
                /* A stage for the other dataflow stands aside; the rest of the chain does not. */
                const auto other = ws ? RowStage::OS : RowStage::WS;
                const auto mixed = run(with(place, {{"First", 2, 0, add, true, any, other}, {"Second", 5, 0, twice, true}}), ws);
                const auto alone = run(with(place, {{"Second", 5, 0, twice, true}}), ws);
                CHECK(mixed.same(alone) && mixed.trace.events == alone.trace.events && !mixed.trace.spans.count("First"));
            }
            const auto bad = run(with(place, {{"First", 2, 0, refuse, true}, {"Second", 5, 0, twice, true}}), ws);
            CHECK(!bad.faults.empty() && bad.faults[0].reason == "refused row");
        }
    }

    /* The slower stage paces the rows, whichever end of the chain it is at. */
    for (const auto &place : {places[2], places[3]})
        for (auto [one, two] : {std::pair{2u, 8u}, std::pair{8u, 2u}, std::pair{0u, 2u}}) {
            const auto r = run(with(place, {{"First", 2, one, add, true, RowStage::Wide},
                                            {"Second", 5, two, twice, true, RowStage::Wide}}), true);
            const auto &puts = r.trace.puts;
            CHECK(r.faults.empty() && puts.size() == 3 * DIM);
            for (unsigned i = 8; i < DIM; ++i)
                CHECK(puts[i] - puts[i - 1] == DIM / 2);
            /* A row that waits for the second stage fills the first, which takes no more. */
            const auto &f = r.trace.spans.at("First"), &s = r.trace.spans.at("Second");
            for (unsigned i = 1; i < f.size(); ++i)
                CHECK(f[i].first + 2 >= s[i - 1].first);
        }

    /* Loads: a module for SPAD and one for ACC, each on its own width. */
    const auto &loads = places[1];
    const RowStage narrow{"Narrow", 1, 0, add, true, RowStage::Narrow}, wide{"Wide", 4, 0, twice, true, RowStage::Wide};
    const auto two = run(with(loads, {narrow, wide}), true);
    CHECK(two.product == run(with(loads, {narrow}), true).product && two.wide == run(with(loads, {wide}), true).wide);
    CHECK(two.product != run({}, true).product && two.wide != run({}, true).wide);
    CHECK(two.trace.spans.at("Narrow").size() == 3 * DIM && two.trace.spans.at("Wide").size() == DIM);

    refused("a rate on an array wire", with(places[0], {{"First", 0, 4, add, true}}));
    refused("an array stage that waits to be asked", with(places[0], {{"First", 0, 0, add}}));
    refused("a dataflow on a store", with(places[2], {{"First", 0, 0, add, true, RowStage::Any, RowStage::WS}}));
    refused("too many stages", with(places[2], Stages(33, {"First", 0, 0, add, true})));
    std::cout << "stage chains: order, latency, rate, widths, dataflows, faults\n";
}
