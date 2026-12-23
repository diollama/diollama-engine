#include "diollama_npu_config.h"
#include "npu/StandaloneHost.h"
#include "npu/profiles/gemmini/GemminiDevice.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

constexpr uint32_t acc = 0x80000000, garbage = UINT32_MAX;
constexpr uint64_t one = 0x3f800000ull << 32;
constexpr auto profile = "gemmini@0bfe58f13a7920b02531fbfb2738dd9888240b067058785f25cdb5d6b95e36de";

struct Trace final : TraceSink
{
    std::array<Tick, 32> issued{}, retired{};
    std::vector<Tick> writes;
    void command(const CommandEvent &e) override
    {
        if (e.stage == Stage::Issued)
            issued.at(e.command_id) = e.tick;
        if (e.stage == Stage::Retired)
            retired.at(e.command_id) = e.tick;
    }
    void span(const UnitSpan &s) override
    {
        CHECK(s.unit == "Requant" && s.end == s.begin + 3);
        writes.push_back(s.end);
    }
    void memory(const MemoryEvent &) override {}
};

static uint64_t tile(uint32_t address, uint64_t rows = 16)
{
    return rows << 48 | 16ull << 32 | address;
}

// Independent native binary32 operations, including the conversion before
// multiplication. Clamp before narrowing to avoid out-of-range casts.
static int expected(int32_t value, uint32_t bits, bool relu)
{
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    const float product = float(value) * scale;
    return int(std::clamp(std::nearbyint(product), relu ? 0.f : -128.f, 127.f));
}

static void exercise(bool compute, bool relu, bool functional, uint32_t invalid = 0)
{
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
    GemminiTiming t;
    t.clock = Clock{1};
    t.rs_entries_load = t.rs_entries_execute = t.rs_entries_store = 8;
    t.dma_requests_in_flight = 16;
    t.ex_in_flight = 5;
    t.ex_min_rows = 4;
    t.ex_latency_cycles = 10;
    t.functional = functional;
    StandaloneHost host(65536, 50);
    Trace trace;
    auto device = DeviceFactory::instance().create(profile, HostInterface::RoCC, host, config, t);
    host.attach(*device);
    device->set_trace(&trace);
    int32_t values[16] = {-128,127,-5,-7,5,7,90,-90,3,-3,-1,1,0,10,-100,100};
    uint32_t scale[16] = {0x40000000,0x40000000,0x3f000000,0x3f000000,0x3f000000,
        0x3f000000,0,1,0xbf800000,0xbf800000,0x3f800000,0x3f800000,0,0x3e800000,1,0};
    if (!compute) {
        values[0] = values[14] = INT32_MIN;
        values[1] = values[15] = INT32_MAX;
    }
    if (invalid)
        scale[15] = invalid;
    std::vector<uint8_t> input(256), identity(256);
    for (unsigned i = 0; i < 256; ++i) {
        input[i] = uint8_t(values[i % 16]);
        identity[i] = i % 17 == 0;
    }
    host.write_bytes(4096, input);
    host.write_bytes(8192, identity);
    auto raw = [&](uint64_t address, const void *data) {
        const auto *bytes = static_cast<const uint8_t *>(data);
        host.write_bytes(address, {bytes, bytes + 64});
    };
    raw(12288, scale);
    raw(16384, values);
    unsigned id = 0;
    auto issue = [&](uint32_t funct, uint64_t a, uint64_t b) {
        RawCommand cmd{};
        cmd.command_id = ++id;
        cmd.instruction = funct << 25 | 0xb5307b;
        cmd.rs1 = a;
        cmd.rs2 = b;
        host.issue(cmd, 0);
        return id;
    };
    auto load = [&](uint64_t stride) { issue(0, one | 16 << 16 | 1 << 8 | 1, stride); };
    auto multiply = [&](uint32_t src, uint32_t dst) {
        issue(6, tile(16), tile(acc | dst));
        return issue(4, tile(src), garbage);
    };
    const unsigned count = compute ? 16 : 1;
    load(64);
    issue(0, 2, one | 16);
    const auto scale_id = issue(2, 12288, tile(acc | 64, 1));
    unsigned producer = 0;
    if (compute) {
        load(16);
        issue(2, 4096, tile(0));
        issue(2, 8192, tile(16));
        issue(0, one | 1 << 16 | 4, 1ull << 48);
        producer = multiply(0, 0);
    } else if (!invalid) {
        producer = issue(2, 16384, tile(acc, 1));
    }
    const auto op = dio_npu_encode_requant(0, 64, 32, count, relu);
    const auto rq = issue(DIO_NPU_CMD_REQUANT, op.rs1, op.rs2);
    const auto overwrite = issue(2, 16384, tile(acc, 1));
    const auto store = issue(3, 20480, tile(32, count));
    if (compute) {
        multiply(32, 96);
        issue(3, 24576, tile(acc | 96));
    }
    host.run();
    CHECK(host.accepts.size() == id && device->quiescent());
    if (!functional) {
        CHECK(trace.issued[rq] >= trace.retired[scale_id]);
        CHECK(trace.issued[rq] >= trace.retired[producer]);
        CHECK(trace.issued[overwrite] >= trace.retired[rq]);
        CHECK(trace.issued[store] >= trace.retired[rq]);
    }
    if (invalid) {
        CHECK(host.faults.size() == 1 && host.faults.front().reason == "REQUANT non-finite scale");
        CHECK(trace.writes.empty());
        return;
    }
    CHECK(host.faults.empty());
    if (!functional) {
        CHECK(trace.writes.size() == count);
        CHECK(trace.issued[rq] == (compute ? 208 : 67));
        CHECK(trace.writes.front() == (compute ? 212 : 72));
        for (unsigned i = 0; i < count; ++i)
            CHECK(trace.writes[i] == trace.writes.front() + i);
        CHECK(trace.retired[rq] == trace.writes.back());
        std::cout << "rows=" << count << " issue=" << trace.issued[rq]
                  << " first=" << trace.writes.front() << " last=" << trace.retired[rq] << '\n';
    }
    const auto bytes = host.read_bytes(20480, count * 16);
    for (unsigned i = 0; i < bytes.size(); ++i)
        CHECK(bytes[i] == uint8_t(expected(values[i % 16], scale[i % 16], relu)));
    if (compute)
        CHECK(bytes == host.read_bytes(24576, 256));
}

int main()
{
    for (bool functional : {false, true}) {
        for (bool relu : {false, true}) {
            exercise(true, relu, functional);
            exercise(false, relu, functional);
        }
        for (auto bits : {0x7fc00000u, 0xff800000u})
            exercise(false, false, functional, bits);
    }
}
