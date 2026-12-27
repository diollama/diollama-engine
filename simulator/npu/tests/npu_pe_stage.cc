#include "stage_rig.h"

#include <array>
#include <map>
#include <random>

constexpr unsigned OUTPUT = 32768;

static int64_t wrap(int64_t v, unsigned bits)
{
    return int64_t(uint64_t(v) << (64 - bits)) >> (64 - bits);
}

static int64_t wrap20(int64_t v) { return wrap(v, 20); }

/* The reference of one PE: 1 the base operation, 2 a saturating sum,
 * 3 a maximum of products too wide for the register behind the PE. */
static int64_t reference(unsigned operation, int64_t a, int64_t b, int64_t partial)
{
    switch (operation) {
    case 0:
    case 1:  return wrap20(partial + a * b);
    case 2:  return std::clamp<int64_t>(partial + a * b, -3000, 3000);
    default: return wrap20(std::max(partial, a * b * 64));
    }
}

static bool told_ws;

static void operation(const PeRow &row)
{
    told_ws = row.ws;
    const unsigned chosen = row.setting ? row.setting : 2;   /* what `always` runs unasked */
    for (uint32_t j = 0; j < row.lanes; ++j) {
        const int64_t product = row.a * row.b[j];
        if (chosen == 1)
            row.partial[j] += product;
        else if (chosen == 2)
            row.partial[j] = std::min<int64_t>(std::max<int64_t>(row.partial[j] + product, -3000), 3000);
        else if (chosen == 3)
            row.partial[j] = std::max(row.partial[j], 64 * product);
        else
            row.partial[j] += (row.row + j) % 2 ? -product : product;   /* a checkerboard of PEs */
    }
}

struct Trace final : TraceSink
{
    std::map<uint64_t, Tick> retired;
    std::vector<std::array<uint64_t, 3>> events;
    unsigned spans = 0;
    void command(const CommandEvent &e) override
    {
        events.push_back({e.tick, e.command_id, uint64_t(e.stage)});
        if (e.stage == Stage::Retired)
            retired[e.command_id] = e.tick;
    }
    void memory(const MemoryEvent &e) override { events.push_back({e.tick, e.request_id, e.done ? 101u : 100u}); }
    void span(const UnitSpan &s) override { spans += s.unit == "Pe"; }
};

struct Case
{
    uint32_t dim = 16;
    bool ws = true, functional = false, stage = true, always = false;
    unsigned operation = 1, latency = 0;
    int extra = 0;
    unsigned chains = 1, in_flight = 0, bits = 0, passes = 1;
};

struct Result
{
    Trace trace;
    std::vector<int32_t> out;
    unsigned compute = 0;
};

static std::vector<int8_t> operand(unsigned seed, uint32_t dim)
{
    std::mt19937 rng(seed);
    std::vector<int8_t> v(dim * dim);
    for (auto &x : v)
        x = int8_t(rng());
    v[0] = -128;
    return v;
}

static Result run(const Case &c)
{
    GeneratedProfile design;
    design.units = {"Pe"};
    design.pe = PeStage{"Pe", c.latency, operation, c.always, c.extra, c.chains, c.in_flight};
    design.array_output_bits = c.bits;
    StandaloneHost host(65536, 5);
    auto times = timing(0, c.functional);
    times.rs_entries_execute = c.passes > 1 ? 32 : times.rs_entries_execute;   /* the array's tags are the limit */
    auto device = DeviceFactory::instance().create(c.stage ? registered(design) : "gemmini", HostInterface::RoCC,
                                                   host, geometry(c.dim), times);
    host.attach(*device);
    Result r;
    device->set_trace(&r.trace);
    const uint32_t dim = c.dim;
    for (unsigned i = 0; i < 3; ++i) {
        const auto v = operand(i + 1, dim);
        host.write_bytes(4096 * (i + 1), {v.begin(), v.end()});
    }
    auto tile = [&](uint32_t address) { return uint64_t(dim) << 48 | uint64_t(dim) << 32 | address; };
    Issuer issue{host};
    issue(0, ONE | uint64_t(dim) << 16 | 1 << 8 | 1, dim);
    for (unsigned i = 0; i < 3; ++i)
        issue(2, 4096 * (i + 1), tile(i * dim));
    /* OS has one transposer, on A: its product is the transpose of A by B. */
    issue(0, ONE | 1 << 16 | c.operation << 10 | (c.ws ? 4 : 1 << 8), 1ull << 48);
    const uint32_t a = 0, b = dim, d = 2 * dim;
    for (unsigned i = 0; i < c.passes; ++i) {
        issue(6, tile(c.ws ? b : d), tile(ACC + i * dim));
        issue(4, tile(a), tile(c.ws ? d : b));
    }
    r.compute = issue.id;
    issue(0, 2, ONE | dim * 4);
    issue(3, OUTPUT, tile(ACC | FULL));
    host.run();
    CHECK(device->quiescent() && host.accepts.size() == issue.id && host.faults.empty());
    const auto bytes = host.read_bytes(OUTPUT, dim * dim * 4);
    r.out.resize(dim * dim);
    std::memcpy(r.out.data(), bytes.data(), bytes.size());
    return r;
}

int main()
{
    for (uint32_t dim : {4u, 16u})
        for (bool ws : {true, false}) {
            Case base;
            base.dim = dim;
            base.ws = ws;
            base.stage = false;
            base.operation = 0;
            const auto stock = run(base);
            Case idle = base;
            idle.stage = true;
            const auto unused = run(idle);
            CHECK(unused.out == stock.out && unused.trace.events == stock.trace.events && !unused.trace.spans);

            const auto a = operand(1, dim), b = operand(2, dim), d = operand(3, dim);
            for (unsigned op : {0u, 1u, 2u, 3u})
                for (bool functional : {false, true}) {
                    Case c = base;
                    c.stage = op != 0;
                    c.operation = op;
                    c.functional = functional;
                    const auto r = run(c);
                    for (uint32_t i = 0; i < dim; ++i)
                        for (uint32_t j = 0; j < dim; ++j) {
                            int64_t partial = d[i * dim + j];
                            for (uint32_t k = 0; k < dim; ++k)
                                partial = reference(op, ws ? a[i * dim + k] : a[k * dim + i], b[k * dim + j], partial);
                            CHECK(r.out[i * dim + j] == partial);
                        }
                    CHECK(!op || told_ws == ws);
                    if (op == 1 && !functional)
                        CHECK(r.trace.events == stock.trace.events && r.trace.spans);
                }

            Case asked = base, unasked = base;
            asked.stage = unasked.stage = unasked.always = true;
            asked.operation = 2;
            CHECK(run(asked).out == run(unasked).out && run(unasked).trace.events == stock.trace.events);

            /* Each PE knows its place: under WS a sum passes the rows, under OS it stays in one. */
            Case placed = base;
            placed.stage = true;
            placed.operation = 4;
            const auto board = run(placed);
            for (uint32_t i = 0; i < dim; ++i)
                for (uint32_t j = 0; j < dim; ++j) {
                    int64_t sum = d[i * dim + j];
                    for (uint32_t k = 0; k < dim; ++k) {
                        const int64_t product = int64_t(ws ? a[i * dim + k] : a[k * dim + i]) * b[k * dim + j];
                        sum = wrap20(sum + (((ws ? k : i) + j) % 2 ? -product : product));
                    }
                    CHECK(board.out[i * dim + j] == sum);
                }

            /* Registers between PEs delay the result by the hops a pass crosses. */
            for (unsigned latency : {1u, 3u})
                for (unsigned op : {0u, 2u}) {
                    Case c = base;
                    c.stage = true;
                    c.operation = op;
                    c.latency = latency;
                    const auto r = run(c);
                    CHECK(r.trace.retired.at(r.compute) ==
                          stock.trace.retired.at(stock.compute) + (2 * dim - 1) * latency);
                }
            /* Sums side by side in a column, each PE's operation in its own, added at the bottom. */
            for (unsigned chains : {2u, dim}) {
                Case c = base;
                c.stage = true;
                c.operation = 2;
                c.chains = chains;
                const auto r = run(c);
                const unsigned apart = ws ? chains : 1;   /* under OS a sum stays in its PE */
                for (uint32_t i = 0; i < dim; ++i)
                    for (uint32_t j = 0; j < dim; ++j) {
                        std::vector<int64_t> sums(apart);
                        sums[0] = d[i * dim + j];
                        for (uint32_t k = 0; k < dim; ++k)
                            sums[k % apart] = reference(2, ws ? a[i * dim + k] : a[k * dim + i], b[k * dim + j], sums[k % apart]);
                        int64_t sum = 0;
                        for (const int64_t one : sums)
                            sum = wrap20(sum + one);
                        CHECK(r.out[i * dim + j] == sum);
                    }
                CHECK(r.trace.events == stock.trace.events);
            }
            /* The sums between PEs are as wide as the design says, with an operation of its own or without. */
            for (const unsigned bits : {12u, 18u, 32u})
                for (const unsigned op : {0u, 1u}) {
                    Case c = base;
                    c.stage = true;
                    c.operation = op;
                    c.bits = bits;
                    const auto r = run(c);
                    for (uint32_t i = 0; i < dim; ++i)
                        for (uint32_t j = 0; j < dim; ++j) {
                            int64_t sum = d[i * dim + j];
                            for (uint32_t k = 0; k < dim; ++k)
                                sum = wrap(sum + int64_t(ws ? a[i * dim + k] : a[k * dim + i]) * b[k * dim + j], bits);
                            CHECK(r.out[i * dim + j] == sum);
                        }
                    CHECK(r.trace.events == stock.trace.events);
                }
            /* More passes at once: a deep array waits less for its tags. */
            if (dim == 16 && ws) {
                Case deep = base;
                deep.stage = true;
                deep.extra = 200;
                deep.passes = 12;
                const auto few = run(deep);
                deep.in_flight = 5;
                CHECK(run(deep).trace.events == few.trace.events);   /* what the base has */
                deep.in_flight = 10;
                const auto more = run(deep);
                CHECK(more.out == few.out && more.trace.retired.at(more.compute) < few.trace.retired.at(few.compute));
            }
            /* A depth of its own is added once, whatever the size, and may be less than the base's. */
            for (int extra : {-1, 5}) {
                Case c = base;
                c.stage = true;
                c.extra = extra;
                const auto r = run(c);
                CHECK(r.trace.retired.at(r.compute) == stock.trace.retired.at(stock.compute) + extra);
            }
        }

    Case wide;
    wide.bits = 40;   /* the accumulator has 32 */
    try {
        run(wide);
        CHECK(false && "accepted sums wider than the accumulator");
    } catch (const std::invalid_argument &) {}

    GeneratedProfile unnamed;
    unnamed.pe = PeStage{"Pe", 0, operation};
    try {
        registered(unnamed);
        CHECK(false && "accepted an operation of no unit");
    } catch (const std::invalid_argument &) {}
    std::cout << "PE operation: WS and OS values, wrapping per hop, hop latency\n";
}
