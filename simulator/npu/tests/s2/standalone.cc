// The checked-in profile is Studio's output for round_shift.json. Link another
// generated profile instead and pass its name and shift to test other constants.
#include "npu/StandaloneHost.h"
#include "npu/Trace.h"
#include "npu/profiles/gemmini/GemminiDevice.h"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)

constexpr Tick latency = 3;
constexpr uint32_t acc = 0x80000000, garbage = UINT32_MAX;
constexpr uint64_t scale = 0x3f800000ull << 32;
constexpr std::array<int8_t, 16> values{-128,-127,-9,-7,-5,-3,-1,0,1,2,3,5,7,9,126,127};

// Every i32 divided by a power of two is exact in binary64. The default
// environment rounds ties to even, independently of the integer emitter.
static int64_t reference(int64_t value, int shift)
{
    return int64_t(std::nearbyint(std::ldexp(double(value), -shift)));
}

struct Trace final : TraceSink
{
    std::vector<Tick> writes;
    Tick retired = 0;
    void span(const UnitSpan &s) override
    {
        CHECK(s.unit == "RoundShift" && s.end - s.begin == latency);
        writes.push_back(s.end);
    }
    void command(const CommandEvent &e) override
    {
        if (e.stage == Stage::Retired)
            retired = e.tick;
    }
    void memory(const MemoryEvent &) override {}
};

enum class Path { Compute, Accumulate, Preload, OS, Short };

static Tick exercise(const std::string &profile, int shift, Path path)
{
    const bool os = path == Path::OS;
    const bool active = !os && profile != "gemmini";
    const bool preload = path == Path::Preload;
    const bool add = path == Path::Accumulate;
    const unsigned rows = path == Path::Short ? 1 : 16;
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
    GemminiTiming timing;
    timing.clock = Clock{1};
    timing.rs_entries_load = timing.rs_entries_execute = timing.rs_entries_store = 8;
    timing.dma_requests_in_flight = 16;
    timing.ex_in_flight = 5;
    timing.ex_min_rows = 4;
    timing.ex_latency_cycles = 10;
    StandaloneHost host(65536, 1);
    Trace trace;
    auto device = DeviceFactory::instance().create(profile, HostInterface::RoCC, host, config, timing);
    auto &gemmini = dynamic_cast<GemminiDevice &>(*device);
    host.attach(gemmini);
    gemmini.set_trace(&trace);
    if (active && path == Path::Compute) {
        // The D16 dot product cannot reach the i32 limits. Exercise them
        // directly at the registered stage's full-width input.
        int64_t limits[] = {INT32_MIN, INT32_MAX};
        gemmini.extensions()->mesh_to_acc.front().apply({limits, 2, true, 0, 0});
        CHECK(limits[0] == reference(INT32_MIN, shift));
        CHECK(limits[1] == reference(INT32_MAX, shift));
    }

    std::vector<uint8_t> input(256), identity(256);
    for (unsigned i = 0; i < 16; ++i) {
        input[i * 17] = uint8_t(values[i]);
        identity[i * 17] = 1;
    }
    host.write_bytes(4096, input);
    host.write_bytes(8192, identity);
    uint64_t id = 0;
    auto issue = [&](uint32_t word, uint64_t a, uint64_t b) {
        RawCommand cmd{};
        cmd.command_id = ++id;
        cmd.instruction = word;
        cmd.rs1 = a;
        cmd.rs2 = b;
        host.issue(cmd, 0);
    };
    auto tile = [](uint32_t address, uint64_t count = 16) {
        return count << 48 | 16ull << 32 | address;
    };
    // Class A: Studio isa.instruction(0,2,4,6) words, unchanged base fields.
    issue(0x00b5307b, scale | 16 << 16 | 1 << 8 | 1, 16);
    issue(0x04b5307b, 4096, tile(0));
    issue(0x04b5307b, 8192, tile(16));
    issue(0x00b5307b, scale | 1 << 16 | (preload ? 256 : 0) | (os ? 0 : 4), 1ull << 48);
    if (preload) {
        issue(0x0cb5307b, tile(16), garbage);
        issue(0x08b5307b, tile(0), garbage);
        issue(0x0cb5307b, garbage, tile(acc));
        issue(0x0cb5307b, tile(0), garbage);
        issue(0x08b5307b, tile(0), garbage);
    } else {
        issue(0x0cb5307b, os ? garbage : tile(16), tile(acc, rows));
        issue(0x08b5307b, tile(0, rows), os ? tile(16) : garbage);
        if (add) {
            issue(0x0cb5307b, tile(16), tile(acc | 0x40000000));
            issue(0x08b5307b, tile(0), garbage);
        }
    }
    const auto &mem = gemmini.local_memory();
    std::vector<Tick> commits;
    for (Tick t = 0; t < 2000; ++t) {
        host.run(t);
        while (commits.size() < mem.accesses().acc_writes)
            commits.push_back(t);
        if (host.accepts.size() == id && device->quiescent())
            break;
    }
    CHECK(host.faults.empty() && device->quiescent());
    CHECK(commits.size() == rows * (add ? 2 : 1));
    const auto pass = trace.writes.size() / (add ? 2 : 1);   /* a short tile still takes the least pass */
    for (unsigned i = 0; i < rows; ++i) {
        int64_t row[16];
        mem.read_acc(i, row, LocalMemory::Cells);
        const auto expected = reference(values[i], active ? shift : 0);
        for (unsigned j = 0; j < 16; ++j)
            CHECK(row[j] == (i == j ? expected * (add ? 2 : 1) : 0));
        if (active) {
            // The tile lands with its last row, as without a stage; the rows come out one a cycle before.
            CHECK(commits[i] == commits.front());
            CHECK(trace.writes.at(i) == commits[i] - (pass - 1 - i));
        }
    }
    if (!active)
        CHECK(trace.writes.empty());
    if (path == Path::Compute || path == Path::Short)
        CHECK(trace.retired == (active ? trace.writes.back() : commits.back()));
    return commits.front();
}

int main(int argc, char **argv)
{
    const std::string profile = argc == 3 ? argv[1] :
        "gemmini@c0ebb5d9a9ec83692c51a8c242225b3ae869f90942648e432ee1b462ecc4ada4";
    const int shift = argc == 3 ? std::stoi(argv[2]) : 1;
    for (auto path : {Path::Compute, Path::Short, Path::OS, Path::Preload, Path::Accumulate}) {
        const Tick base = exercise("gemmini", 0, path);
        const Tick first = exercise(profile, shift, path);
        std::cout << "shift=" << shift << " path=" << int(path) << " base=" << base
                  << " first=" << first << std::endl;
        CHECK(first == base + (path == Path::OS ? 0 : latency));
    }
}
