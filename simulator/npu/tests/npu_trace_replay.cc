/*
 * npu_trace_replay.cc - replay command streams and fingerprint everything the
 * Gemmini model does with them.
 *
 * Purpose: a refactor of the model must not change simulated behaviour at
 * all. Each case runs a command stream on GemminiDevice under StandaloneHost
 * and prints a canonical text record of every trace event (command stages
 * with ticks and work counters, memory requests, the tracks and spans of
 * generated units), every host callback
 * (accepts, unstalls, responses, faults), the final tick, quiescence and the
 * bytes of every DRAM range the device wrote. The SHA-256 of that record is
 * the case's fingerprint.
 *
 * Streams:
 *   golden  llama.cpp-gemmini ggml-gemmini/tests/golden/<geometry>.golden
 *           (tiler output of the legacy SDK; DRAM operands "<buffer>+<off>"),
 *           one case per CASE block, on that file's geometry
 *   builtin hand-written programs covering MVIN/MVIN2/MVIN3, PRELOAD,
 *           COMPUTE (both flips, WS and OS), MVOUT from SPAD and ACC,
 *           accumulation and LOOP_CONV_WS
 *   fixture <name>.fixture, the golden format plus DATAFLOW=both|ws|os on
 *           its GEOMETRY line, WRITE <operand> <hex> (DRAM bytes after the
 *           fill) and an optional at=<tick> after a CMD's operands (that
 *           command and the ones after it are offered no earlier): the
 *           command-level quick checks of a design build, read with
 *           --dump fixture/<name>/<case>@timed. A token a fixture adds is
 *           an error when it is not understood, never ignored.
 * Every stream runs timed, serial (reference order) and functional.
 *
 * Usage:
 *   npu_trace_replay --write <digests> [golden...]   record fingerprints
 *   npu_trace_replay --check <digests> [golden...]   exit 1 on any difference
 *   npu_trace_replay --dump <case> [golden...]       print one case's record
 * Prefix any action with --profile <name> to select a registered profile,
 * or --order for inline callbacks (W before END is a
 * wakeup, P a memory notification), sparse arrivals, FP and counter cases.
 */
#include "npu/StandaloneHost.h"
#include "npu/Trace.h"
#include "npu/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/GeneratedProfile.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;

/* ---- SHA-256 (FIPS 180-4) ------------------------------------------------- */

static std::string sha256(const std::string &data)
{
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    auto rotr = [](uint32_t x, int n) { return x >> n | x << (32 - n); };

    std::string msg = data;
    const uint64_t bits = uint64_t(data.size()) * 8;
    msg.push_back(char(0x80));
    while (msg.size() % 64 != 56)
        msg.push_back(0);
    for (int i = 7; i >= 0; --i)
        msg.push_back(char(bits >> (8 * i)));

    for (std::size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = uint32_t(uint8_t(msg[off + 4 * i])) << 24 |
                   uint32_t(uint8_t(msg[off + 4 * i + 1])) << 16 |
                   uint32_t(uint8_t(msg[off + 4 * i + 2])) << 8 |
                   uint32_t(uint8_t(msg[off + 4 * i + 3]));
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    char out[65];
    for (int i = 0; i < 8; ++i)
        std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
}

/* ---- canonical recording -------------------------------------------------- */

class Recorder final : public TraceSink, public DeviceHost
{
    StandaloneHost &host;
    bool            ordered;
    std::size_t     accepted = 0;

public:
    Recorder(StandaloneHost &h, bool order) : host(h), ordered(order) {}

    std::ostringstream text;
    std::vector<std::pair<uint64_t, uint32_t>> written_ranges;

    /* offer_head appends the accept after try_accept returns. Drain it
     * before the next observable event, including the final END. */
    std::ostream &event()
    {
        while (ordered && accepted < host.accepts.size())
            text << "A " << host.accepts[accepted++] << '\n';
        return text;
    }

    void schedule_wakeup(Tick when) override
    {
        event() << "W " << when << '\n';
        host.schedule_wakeup(when);
    }

    void memory_requests_pending(Tick now) override
    {
        event() << "P " << now << '\n';
        host.memory_requests_pending(now);
    }

    void command_unstalled(Tick now) override
    {
        event() << "U " << now << '\n';
        host.command_unstalled(now);
    }

    void response_ready(Tick now, uint64_t id, uint64_t value) override
    {
        event() << "R " << now << ' ' << id << ' ' << value << '\n';
        host.response_ready(now, id, value);
    }

    void model_fault(Tick now, uint64_t id, const char *reason) override
    {
        event() << "F " << now << ' ' << id << ' ' << reason << '\n';
        host.model_fault(now, id, reason);
    }

    void command(const CommandEvent &e) override
    {
        event() << "C " << e.tick << ' ' << e.command_id << ' ' << e.hart_id << ' ' << e.name << ' '
             << unsigned(e.unit) << ' ' << unsigned(e.stage) << ' ' << e.faulted << ' '
             << e.parent_id << ' ' << e.post_tick << ' ' << e.macs << ' ' << e.spad_reads << ' '
             << e.spad_writes << ' ' << e.acc_reads << ' ' << e.acc_writes << ' ' << e.conv << ' '
             << e.has_loop << ' ' << e.i << ' ' << e.j << ' ' << e.k << ' ' << e.pad_i << ' '
             << e.pad_j << ' ' << e.pad_k << ' ' << e.c_base << ' ' << e.c_stride << ' '
             << e.full_c << ' ' << e.resadd << ' ' << (e.df ? e.df : "-") << '\n';
    }

    void memory(const MemoryEvent &e) override
    {
        event() << "M " << e.tick << ' ' << e.request_id << ' ' << e.command_id << ' '
             << unsigned(e.op) << ' ' << e.address << ' ' << e.size << ' ' << e.done << '\n';
        if (e.op == MemoryOp::Write && e.done)
            written_ranges.emplace_back(e.address, e.size);
    }

    /* Only generated units have tracks, so the default profiles record none. */
    void track(const UnitTrack &u) override
    {
        event() << "T " << u.unit_id << ' ' << u.tid << ' ' << u.name << ' ' << u.stage << '\n';
    }

    void span(const UnitSpan &s) override
    {
        event() << "S " << s.unit << ' ' << s.begin << ' ' << s.end << ' ' << s.command_id << ' '
                << s.parent_id << '\n';
    }
};

/* ---- programs ------------------------------------------------------------- */

struct Command
{
    uint32_t funct;
    uint64_t rs1, rs2;
    uint32_t rd = 0;
    std::optional<Tick> at{};             /* fixtures: offered no earlier, as are later commands */
};

struct Program
{
    std::string          name;
    NpuConfig            config;
    std::vector<Command> commands;
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> writes{}; /* fixtures */
};

constexpr uint64_t MEMORY_BYTES  = 64ull << 20;
constexpr uint64_t BUFFER_STRIDE = 8ull << 20;   /* golden buffer A at 8 MiB, B at 16 MiB, ... */
constexpr uint64_t FP32_ONE      = 0x3f800000u;
constexpr uint32_t GARBAGE       = 0xffffffffu;

static NpuConfig int8_config(uint32_t dim, uint32_t banks, uint32_t bank_rows,
                             uint32_t acc_rows, uint32_t max_bytes)
{
    NpuConfig c;
    c.isa_revision      = IsaRevision::GemminiAisaV1;
    c.input_bits        = 8;
    c.array_output_bits = 20;
    c.accumulator_bits  = 32;
    c.dim               = dim;
    c.spad_banks        = banks;
    c.spad_bank_rows    = bank_rows;
    c.acc_banks         = 2;
    c.acc_rows          = acc_rows;
    c.dma_max_bytes     = max_bytes;
    c.dma_bus_bits      = 128;
    c.dataflow          = Dataflow::Both;
    c.precision         = Precision::Int8;
    return c;
}

/* gem5 NpuBridge defaults (simulator/bridge/gem5/NpuBridge.py). */
static GemminiTiming gem5_timing(const char *mode)
{
    GemminiTiming t;
    t.clock                  = Clock{2000};          /* 500 MHz in ps */
    t.rs_entries_load        = 8;
    t.rs_entries_execute     = 16;
    t.rs_entries_store       = 4;
    t.dma_requests_in_flight = 32;
    t.xacts_per_stream       = 16;
    t.sp_read_delay          = 4;
    t.acc_scale_latency      = 8;
    t.config_cycles          = 1;
    t.ex_in_flight           = 5;
    t.ex_min_rows            = 4;
    t.ex_latency_cycles      = 37;
    t.serial                 = std::strcmp(mode, "serial") == 0;
    t.functional             = std::strcmp(mode, "functional") == 0;
    return t;
}

static uint64_t T(uint32_t local, uint64_t cols, uint64_t rows)
{
    return rows << 48 | cols << 32 | local;
}

static uint32_t acc_addr(uint32_t row, bool accumulate = false, bool full = false)
{
    return 1u << 31 | uint32_t(accumulate) << 30 | uint32_t(full) << 29 | row;
}

/* "0x12" -> 0x12; "B+64" -> base of buffer B + 64. */
static uint64_t operand(const std::string &text)
{
    const auto plus = text.find('+');
    if (plus != std::string::npos)
        return BUFFER_STRIDE * uint64_t(text[0] - 'A' + 1) + std::stoull(text.substr(plus + 1));
    return std::stoull(text, nullptr, 0);
}

static std::vector<Program> golden_programs(const std::string &path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);

    const auto slash = path.find_last_of('/');
    std::string stem = path.substr(slash == std::string::npos ? 0 : slash + 1);
    const bool fixture = stem.size() > 8 && stem.compare(stem.size() - 8, 8, ".fixture") == 0;
    stem = stem.substr(0, stem.find('.'));

    std::vector<Program> programs;
    NpuConfig            config;
    std::string          line;
    auto field = [](const std::string &line, const char *key) -> uint32_t {
        const auto at = line.find(key);
        if (at == std::string::npos)
            throw std::runtime_error(std::string("missing ") + key + " in: " + line);
        return uint32_t(std::stoul(line.substr(at + std::strlen(key))));
    };

    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::string        head;
        words >> head;
        if (head == "GEOMETRY") {
            config = int8_config(field(line, "DIM="), field(line, "BANK_NUM="),
                                 field(line, "BANK_ROWS="), field(line, "ACC_ROWS="),
                                 field(line, "MAX_BYTES="));
            for (std::string word; fixture && words >> word;) {
                if (word.rfind("DATAFLOW=", 0) != 0)
                    continue;
                if (word == "DATAFLOW=ws")
                    config.dataflow = Dataflow::WeightStationary;
                else if (word == "DATAFLOW=os")
                    config.dataflow = Dataflow::OutputStationary;
                else if (word != "DATAFLOW=both")
                    throw std::runtime_error(path + ": unknown " + word);
            }
        } else if (head == "CASE") {
            std::string name;
            words >> name;
            programs.push_back({(fixture ? "fixture/" : "golden/") + stem + "/" + name, config, {}});
        } else if (head == "CMD") {
            if (programs.empty())
                throw std::runtime_error(path + ": CMD before CASE");
            std::string f, a, b, at;
            words >> f >> a >> b >> at;
            programs.back().commands.push_back(
                {uint32_t(std::stoul(f.substr(2))), operand(a.substr(4)), operand(b.substr(4))});
            if (fixture && !at.empty()) {
                std::size_t used = 0;
                const Tick tick = at.rfind("at=", 0) == 0 && std::isdigit(static_cast<unsigned char>(at[3]))
                                      ? std::stoull(at.substr(3), &used) : 0;
                if (used == 0 || used + 3 != at.size())
                    throw std::runtime_error(path + ": expected at=<tick> in: " + line);
                programs.back().commands.back().at = tick;
            }
        } else if (fixture && head == "WRITE") {
            if (programs.empty())
                throw std::runtime_error(path + ": WRITE before CASE");
            std::string address, hex;
            words >> address >> hex;
            if (hex.empty() || hex.size() % 2 ||
                !std::all_of(hex.begin(), hex.end(), [](unsigned char c) { return std::isxdigit(c); }))
                throw std::runtime_error(path + ": expected whole hex bytes in: " + line);
            std::vector<uint8_t> bytes(hex.size() / 2);
            for (std::size_t i = 0; i < bytes.size(); ++i)
                bytes[i] = uint8_t(std::stoul(hex.substr(2 * i, 2), nullptr, 16));
            programs.back().writes.emplace_back(operand(address), std::move(bytes));
        }
    }
    return programs;
}

/* Hand-written programs; addresses are in the low 8 MiB of memory. */
/* A Gemmini with the element types after the last _ of builtin/tiles_ws_: fp16, fp5_11:fp8_16:fp32, or
 * i16:i36:i64 for integers. */
static NpuConfig with_types(const NpuConfig &base, const std::string &types)
{
    ProfileConfig options;
    options.geometry = base;
    options.geometry.dataflow = Dataflow::WeightStationary;
    if (types[0] != 'i') {
        options.precision = types;
    } else if (unsigned in, out, acc; std::sscanf(types.c_str(), "i%u:i%u:i%u", &in, &out, &acc) == 3) {
        options.geometry.input_bits = in;
        options.geometry.array_output_bits = out;
        options.geometry.accumulator_bits = acc;
    }
    options.geometry.dma_max_bytes = 128;   /* a row of the widest accumulator */
    return DeviceFactory::instance().profile("gemmini").configure(options);
}

/* @types: of one more program of tiles, for a Gemmini that has them. */
static std::vector<Program> builtin_programs(bool order, const std::string &types)
{
    std::vector<Program> out;
    const NpuConfig d16 = int8_config(16, 4, 4096, 1024, 64);

    auto config_ex = [](bool ws, uint16_t a_stride = 1) -> Command {
        return {0, uint64_t(ws ? 1 : 0) << 2 | uint64_t(a_stride) << 16 | FP32_ONE << 32,
                uint64_t(1) << 48};
    };
    auto config_ld = [](uint32_t state, uint64_t stride, uint64_t one = FP32_ONE) -> Command {
        return {0, 1 | uint64_t(state) << 3 | 1u << 8 | one << 32, stride};
    };
    auto config_st = [](uint32_t stride, uint32_t activation = 0) -> Command {
        return {0, 2 | uint64_t(activation) << 2, stride | FP32_ONE << 32};
    };

    /* WS and OS tiles: A, B, D in SPAD, results to SPAD and ACC, both flips. */
    auto tiles = [&](const std::string &name, bool ws, Precision fmt, const NpuConfig *own = nullptr) {
        Program p{name, own ? *own : d16, {}};
        if (!own && fmt != Precision::Int8) {
            p.config.dataflow = Dataflow::WeightStationary;
            p.config.precision = fmt;
            p.config.input_bits = p.config.array_output_bits = fmt == Precision::Fp32 ? 32 : 16;
        }
        const uint32_t stride = 16 * (p.config.input_bits / 8), wide = 16 * (p.config.accumulator_bits / 8);
        const uint64_t one = fmt == Precision::Fp16 ? 0x3c00 : FP32_ONE;
        auto &c = p.commands;
        c.push_back(config_ex(ws));
        c.push_back(config_ld(0, stride, one));
        c.push_back(config_ld(1, stride, one));
        c.push_back(config_ld(2, wide, one));
        c.push_back(config_st(stride));
        for (uint32_t t = 0; t < 6; ++t) {
            const uint32_t a = 0x100 + 64 * t, b = 0x2000 + 64 * t, d = 0x4000 + 16 * t;
            const uint64_t offset = 16ull * stride * t;
            c.push_back({2, 0x100000 + offset, T(a, 16, 16)});
            c.push_back({1, 0x200000 + offset, T(b, 16, 16 - t)});
            c.push_back({14, 0x300000 + 16ull * wide * t, T(acc_addr(16 * t), 16, 16)});
            c.push_back({6, T(b, 16, 16 - t), T(t % 2 ? d : acc_addr(16 * t, t % 3 == 0), 16, 16)});
            /* Nonzero FP inputs need defined weights on the first pass. */
            const bool flip = t % 2 || (t == 0 && p.config.is_float());
            c.push_back({flip ? 4u : 5u, T(a, 16, 16), T(t % 2 ? GARBAGE : d, 16, 16)});
            c.push_back({3, 0x400000 + offset, T(t % 2 ? d : acc_addr(16 * t), 16, 16)});
        }
        out.push_back(std::move(p));
    };
    tiles("builtin/tiles_ws", true, Precision::Int8);
    tiles("builtin/tiles_os", false, Precision::Int8);
    if (order) {
        tiles("builtin/tiles_ws_fp16", true, Precision::Fp16);
        tiles("builtin/tiles_ws_bf16", true, Precision::Bf16);
        tiles("builtin/tiles_ws_fp32", true, Precision::Fp32);
        if (!types.empty()) {
            const NpuConfig own = with_types(d16, types);
            tiles("builtin/tiles_ws_" + types, true, own.precision, &own);
        }
        /* Select LD occupancy, then read it with a load outstanding. */
        out.push_back({"builtin/counter", d16,
                       {{126, 1ull << 31 | 1u << 12 | 8, 0, 5}, config_ld(0, 16),
                        {2, 0x1000, T(0, 16, 16)}, {126, 4, 0, 5}, {126, 0, 0, 5}}});
    }

    /* Accumulation into ACC with repeated COMPUTE_ACCUMULATE and a ReLU store. */
    {
        Program p{"builtin/accumulate_relu", d16, {}};
        auto &c = p.commands;
        c.push_back(config_ex(true));
        c.push_back(config_ld(0, 16));
        c.push_back(config_ld(1, 16));
        c.push_back(config_st(16, 1));
        c.push_back({2, 0x100000, T(0x0, 16, 16)});
        for (uint32_t k = 0; k < 4; ++k) {
            c.push_back({1, 0x200000 + 256ull * k, T(0x800 + 16 * k, 16, 16)});
            c.push_back({6, T(0x800 + 16 * k, 16, 16), T(acc_addr(0, k > 0), 16, 16)});
            c.push_back({5, T(0x0, 16, 16), T(GARBAGE, 16, 16)});
        }
        c.push_back({3, 0x500000, T(acc_addr(0), 16, 16)});
        out.push_back(std::move(p));
    }

    /* LOOP_CONV_WS: the first case of npu_gemmini_smoke's convolution tests. */
    {
        Program p{"builtin/loop_conv", d16, {}};
        p.commands = {{7, 0, 0},
                      {0, 0x2, 0x3f80000000000014},
                      {0, 0x20004, 0x1000000000000},
                      {16, 0x120010000e0002, 0x1000200070007},
                      {17, 0x3000100010000, 0x2000700070012},
                      {18, 0x3000300100001, 0x1000100010000},
                      {19, 0x7000000000001, 0x16002000140007},
                      {20, 0x20000, 0x40000},
                      {21, 0x30000, 0x10000},
                      {15, 0x50100, 0x1}};
        if (order) {
            /* Fill the four store slots behind the loop. Its last MVOUT
             * must unstall the host before the parent retirement trace. */
            p.commands.insert(p.commands.end(), 4, config_st(16));
        }
        out.push_back(std::move(p));
    }
    return out;
}

/* ---- running one case ----------------------------------------------------- */

static std::string run(const Program &program, const char *mode, bool order,
                       const std::string &profile)
{
    StandaloneHost host(MEMORY_BYTES, 100);
    Recorder       recorder(host, order);
    DeviceHost    &callbacks = order ? static_cast<DeviceHost &>(recorder) : host;
    ProfileConfig config;
    config.geometry = program.config;
    auto device = DeviceFactory::instance().create(profile, HostInterface::RoCC, callbacks,
                                                   config, gem5_timing(mode));

    host.attach(*device);
    device->set_trace(&recorder);

    /* Deterministic DRAM contents: small signed values in the first MiB of
     * the low region and of every golden buffer. */
    std::vector<uint8_t> fill(1 << 20);
    uint32_t             x = 0x9e3779b9u;
    for (auto &byte : fill) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        byte = uint8_t(int8_t(int(x % 7) - 3));
    }
    for (uint64_t base = 0; base < MEMORY_BYTES; base += BUFFER_STRIDE)
        host.write_bytes(base, fill);

    if (program.config.is_float()) {
        /* The integer fill stops just before the tile operands. Seed both
         * inputs with 1.0 so the FP stores fingerprint nonzero results. */
        const auto fmt = program.config.precision;
        const uint32_t bits = ((1u << (fmt.exponent - 1)) - 1) << (fmt.significand - 1);
        const unsigned width = program.config.input_bits / 8;
        std::vector<uint8_t> data(6 * 16 * 16 * width);
        for (std::size_t i = 0; i < data.size(); ++i)
            data[i] = uint8_t(bits >> (8 * (i % width)));
        host.write_bytes(0x100000, data);
        host.write_bytes(0x200000, data);
    }
    else if (program.config.input_bits != 8) {
        /* As wide as the inputs are, and small: -3 to 3. */
        const unsigned width = program.config.input_bits / 8;
        std::vector<uint8_t> data(6 * 16 * 16 * width);
        for (std::size_t i = 0; i < data.size(); ++i)
            data[i] = uint8_t((int64_t(i / width * 5 % 7) - 3) >> (8 * (i % width)));
        host.write_bytes(0x100000, data);
        host.write_bytes(0x200000, data);
    }
    for (const auto &[address, bytes] : program.writes)
        host.write_bytes(address, bytes);

    const bool sparse = std::strcmp(mode, "sparse") == 0;
    uint64_t id = 1;
    Tick     at = 0;
    for (const Command &c : program.commands) {
        RawCommand raw;
        raw.command_id  = id++;
        raw.instruction = c.funct << 25 | 1u << 13 | 1u << 12 | 0x7b;
        if (c.rd)
            raw.instruction |= 1u << 14 | c.rd << 7;
        raw.rs1         = c.rs1;
        raw.rs2         = c.rs2;
        if (c.at)
            at = *c.at;   /* the host refuses a tick before the previous command's */
        host.issue(raw, sparse ? 1000 * (raw.command_id - 1) + 137 : at);
    }
    host.run();

    std::ostringstream &t = recorder.text;
    if (!order) {
        for (Tick a : host.accepts)
            t << "A " << a << '\n';
        for (Tick u : host.unstalls)
            t << "U " << u << '\n';
        for (const auto &r : host.responses)
            t << "R " << r.when << ' ' << r.command_id << ' ' << r.value << '\n';
        for (const auto &f : host.faults)
            t << "F " << f.when << ' ' << f.command_id << ' ' << f.reason << '\n';
    }
    recorder.event() << "END " << host.now() << ' ' << device->quiescent() << '\n';
    for (const auto &[address, size] : recorder.written_ranges) {
        const auto bytes = host.read_bytes(address, size);
        t << "W " << address << ' ' << size << ' ';
        for (uint8_t b : bytes) {
            static const char hex[] = "0123456789abcdef";
            t << hex[b >> 4] << hex[b & 15];
        }
        t << '\n';
    }
    return t.str();
}

/* ---- main ----------------------------------------------------------------- */

int main(int argc, char **argv)
{
    bool order = false;
    std::string profile = "gemmini";
    while (argc > 1) {
        if (std::strcmp(argv[1], "--order") == 0) {
            order = true;
        } else if (argc > 2 && std::strcmp(argv[1], "--profile") == 0) {
            profile = argv[2];
            --argc;
            ++argv;
        } else {
            break;
        }
        --argc;
        ++argv;
    }
    if (argc < 3) {
        std::cerr << "usage: npu_trace_replay [--profile <name>] [--order] "
                     "--write|--check <digests> | --dump <case> "
                     "[golden...]\n";
        return 2;
    }
    const std::string action = argv[1], target = argv[2];

    try {
        register_generated(DeviceFactory::instance(), "empty", {});
        const std::string made = "builtin/tiles_ws_";
        std::string types;
        if (action == "--dump" && target.rfind(made, 0) == 0)
            types = target.substr(made.size(), target.find('@') - made.size());
        if (types == "fp16" || types == "bf16" || types == "fp32")
            types.clear();   /* among the programs there are */
        std::vector<Program> programs = builtin_programs(order, types);
        const bool with_golden = argc > 3;
        for (int i = 3; i < argc; ++i)
            for (auto &p : golden_programs(argv[i]))
                programs.push_back(std::move(p));

        // --check remains the full raw fingerprint (including T and S).
        // --check-base additionally verifies a command-only design against
        // the base on every supported geometry. Out-of-domain FP and other
        // DIM cases still run against the original base digests.
        const auto &track = DeviceFactory::instance().profile(profile).capabilities.additive_track;
        const bool additive = action == "--check-base" && track.has_value();
        size_t compared = 0;
        std::map<std::string, std::string> digests;
        std::vector<const char *> modes{"timed", "serial", "functional"};
        if (order)
            modes.push_back("sparse");
        for (const auto &p : programs)
            for (const char *mode : modes) {
                const std::string name = p.name + "@" + mode;
                if (action == "--dump") {
                    if (name == target) {
                        std::cout << run(p, mode, order, profile);
                        return 0;
                    }
                    continue;
                }
                const auto base = run(p, mode, order, additive ? "gemmini" : profile);
                if (additive && !p.config.is_float() && p.config.dim == track->dim) {
                    const auto expected = "T 0 6 " + track->name + " 0\n" + base;
                    if (run(p, mode, order, profile) != expected)
                        throw std::runtime_error("additive profile differs: " + name);
                    ++compared;
                }
                digests[name] = sha256(base);
            }
        if (action == "--dump") {
            std::cerr << "no case " << target << "\n";
            return 2;
        }

        if (action == "--write") {
            std::ofstream out(target);
            for (const auto &[name, digest] : digests)
                out << digest << "  " << name << '\n';
            std::cout << "REPLAY_WRITTEN " << digests.size() << "\n";
            return 0;
        }
        if (additive) {
            if (!compared)
                throw std::runtime_error("no replay cases for this command geometry");
            std::cout << "ADDITIVE_MATCH " << compared << " DIM " << track->dim << " int8\n";
        }
        if (action != "--check" && action != "--check-base")
            throw std::runtime_error("unknown action " + action);

        std::ifstream in(target);
        if (!in)
            throw std::runtime_error("cannot open " + target);
        std::map<std::string, std::string> want;
        std::string digest, name;
        while (in >> digest >> name)
            want[name] = digest;

        /* Without golden files (llama.cpp-gemmini not checked out) only the
         * builtin cases can be compared; the golden rows are reported skipped. */
        std::size_t skipped = 0;
        if (!with_golden)
            for (auto it = want.begin(); it != want.end();)
                it = it->first.rfind("golden/", 0) == 0 ? (++skipped, want.erase(it)) : ++it;

        int bad = 0;
        for (const auto &[n, d] : want) {
            const auto got = digests.find(n);
            if (got == digests.end()) {
                std::cerr << "MISSING " << n << "\n";
                ++bad;
            } else if (got->second != d) {
                std::cerr << "DIFFERS " << n << "\n";
                ++bad;
            }
        }
        for (const auto &[n, d] : digests)
            if (!want.count(n)) {
                std::cerr << "UNEXPECTED " << n << "\n";
                ++bad;
            }
        if (bad) {
            std::cerr << "REPLAY_FAIL " << bad << " of " << want.size() << "\n";
            return 1;
        }
        std::cout << "REPLAY_PASS " << want.size() << " SKIPPED " << skipped << "\n";
    } catch (const std::exception &e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
    return 0;
}
