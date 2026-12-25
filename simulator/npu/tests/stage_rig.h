#pragma once

/* What the tests of user stages share: one small Gemmini and a command issuer. */
#include "npu/StandaloneHost.h"
#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/GeneratedProfile.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x " line " + std::to_string(__LINE__)); } while (0)

constexpr uint32_t ACC = 0x80000000, FULL = 0x20000000;
constexpr uint64_t ONE = 0x3f800000ull << 32;

inline ProfileConfig geometry(uint32_t dim = 16)
{
    ProfileConfig config;
    auto &c = config.geometry;
    c.input_bits = 8;
    c.array_output_bits = 20;
    c.accumulator_bits = 32;
    c.dim = dim;
    c.spad_banks = 4;
    c.spad_bank_rows = 4096;
    c.acc_banks = 2;
    c.acc_rows = 1024;
    c.dma_max_bytes = 64;
    c.dma_bus_bits = 128;
    return config;
}

inline GemminiTiming timing(uint32_t scalers, bool functional)
{
    GemminiTiming t;
    t.clock = Clock{1};
    t.rs_entries_load = t.rs_entries_execute = t.rs_entries_store = 8;
    t.dma_requests_in_flight = 32;
    t.ex_in_flight = 5;
    t.ex_min_rows = 4;
    t.ex_latency_cycles = 10;
    t.acc_scale_units = scalers;
    t.functional = functional;
    return t;
}

struct Issuer
{
    StandaloneHost &host;
    unsigned id = 0;
    void operator()(uint32_t funct, uint64_t rs1, uint64_t rs2)
    {
        RawCommand cmd{};
        cmd.command_id = ++id;
        cmd.instruction = funct << 25 | 0xb5307b;
        cmd.rs1 = rs1;
        cmd.rs2 = rs2;
        host.issue(cmd, 0);
    }
};

/* Register @design under a name of its own and return the profile's name. */
inline std::string registered(const GeneratedProfile &design)
{
    static unsigned serial = 0;
    const auto digest = "test" + std::to_string(serial++);
    register_generated(DeviceFactory::instance(), digest, design);
    return "gemmini@" + digest;
}
