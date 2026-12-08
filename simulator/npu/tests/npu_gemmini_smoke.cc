/*
 * npu_gemmini_smoke.cc - Gemmini model end to end under StandaloneHost.
 *
 * Commands are encoded by hand from the RTL bit layout (isa-contract.md),
 * data moves through real DRAM bytes, and every matrix result is compared
 * with an independent triple-loop integer oracle written here.
 */
#include "npu/ChromeTrace.h"
#include "npu/StandaloneHost.h"
#include "npu/TogsimTrace.h"
#include "npu/gemmini/GemminiDevice.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;

[[noreturn]] static void fail(int line, const char *expr)
{
    std::cerr << "FAIL line " << line << ": " << expr << "\n";
    std::exit(1);
}

#define CHECK(cond) \
    do { if (!(cond)) fail(__LINE__, #cond); } while (0)

/* ---- hand encoding of local addresses and operands ------------------------ */

constexpr uint32_t GARBAGE  = 0xffffffffu;
constexpr uint64_t FP32_ONE = 0x3f800000u;

static uint32_t spad(uint32_t row) { return row; }

static uint32_t acc(uint32_t row, bool accumulate = false, bool full = false)
{
    return 1u << 31 | uint32_t(accumulate) << 30 | uint32_t(full) << 29 | row;
}

/* T(local, cols, rows): rows [63:48], cols [47:32], local [31:0]. */
static uint64_t T(uint32_t local, uint64_t cols, uint64_t rows)
{
    return rows << 48 | cols << 32 | local;
}

/* ---- a Gemmini D16 INT8 device under a standalone host ------------------- */

static NpuConfig gemmini_d16()
{
    NpuConfig c;
    c.isa_revision      = IsaRevision::GemminiAisaV1;
    c.input_bits        = 8;
    c.array_output_bits = 20;
    c.accumulator_bits  = 32;
    c.dim               = 16;
    c.spad_banks        = 4;
    c.spad_bank_rows    = 4096;
    c.acc_banks         = 2;
    c.acc_rows          = 1024;
    c.dma_max_bytes     = 64;
    c.dma_bus_bits      = 128;
    return c;
}

static GemminiTiming timing(uint32_t dma_in_flight, bool serial = false)
{
    GemminiTiming t;
    t.clock                  = Clock{1000};
    t.rs_entries_load        = 8;
    t.rs_entries_execute     = 16;
    t.rs_entries_store       = 4;
    t.serial                 = serial;
    t.dma_requests_in_flight = dma_in_flight;
    t.config_cycles          = 1;
    t.load_commands_in_flight  = 2;
    t.store_commands_in_flight = 2;
    t.ex_in_flight             = 5;
    t.ex_min_rows              = 4;
    t.ex_latency_cycles        = 10;
    return t;
}

struct Rig
{
    StandaloneHost host;
    GemminiDevice  device;
    uint64_t       next_id = 1;

    explicit Rig(uint32_t dma_in_flight = 16, const NpuConfig &config = gemmini_d16(),
                 bool serial = false, std::size_t memory_bytes = 1 << 20,
                 Tick memory_latency = 100)
        : Rig(config, timing(dma_in_flight, serial), memory_bytes, memory_latency)
    {}

    Rig(const NpuConfig &config, const GemminiTiming &t, std::size_t memory_bytes,
        Tick memory_latency)
        : host(memory_bytes, memory_latency), device(host, config, t)
    {
        host.attach(device);
    }

    /* Issue one command at t=0 (program order; Stall is handled by the host). */
    void cmd(uint32_t funct, uint64_t rs1, uint64_t rs2, bool xd = false, uint32_t rd = 0)
    {
        RawCommand c;
        c.command_id  = next_id++;
        c.instruction = funct << 25 | uint32_t(xd) << 14 | 1u << 13 | 1u << 12 | rd << 7 | 0x7b;
        c.rs1         = rs1;
        c.rs2         = rs2;
        host.issue(c, 0);
    }

    void config_ex(uint16_t a_stride = 1, uint16_t c_stride = 1,
                   bool a_transpose = false, bool b_transpose = false)
    {
        cmd(0, 0 | 1u << 2 | uint64_t(a_transpose) << 8 | uint64_t(b_transpose) << 9 |
                   uint64_t(a_stride) << 16 | FP32_ONE << 32,
            uint64_t(c_stride) << 48);
    }
    void config_ld(uint32_t state, uint64_t stride, uint16_t block_stride = 0, bool shrink = false)
    {
        cmd(0, 1 | uint64_t(shrink) << 2 | uint64_t(state) << 3 | 1u << 8 |
                   uint64_t(block_stride) << 16 | FP32_ONE << 32,
            stride);
    }
    void config_st(uint32_t stride, uint32_t activation = 0, uint32_t scale_bits = FP32_ONE)
    {
        cmd(0, 2 | uint64_t(activation) << 2, stride | uint64_t(scale_bits) << 32);
    }
    void mvin(uint64_t dram, uint32_t local, uint16_t cols, uint16_t rows, uint32_t funct = 2)
    {
        cmd(funct, dram, T(local, cols, rows));
    }
    void mvout(uint64_t dram, uint32_t local, uint16_t cols, uint16_t rows)
    {
        cmd(3, dram, T(local, cols, rows));
    }
    void preload(uint32_t b, uint16_t b_cols, uint16_t b_rows,
                 uint32_t c, uint16_t c_cols, uint16_t c_rows)
    {
        cmd(6, T(b, b_cols, b_rows), T(c, c_cols, c_rows));
    }
    void compute(bool flip, uint32_t a, uint16_t a_cols, uint16_t a_rows,
                 uint32_t d = GARBAGE, uint16_t d_cols = 0, uint16_t d_rows = 0)
    {
        cmd(flip ? 4 : 5, T(a, a_cols, a_rows), T(d, d_cols, d_rows));
    }

    void run_clean()
    {
        host.run();
        for (const auto &f : host.faults)
            std::cerr << "unexpected fault: " << f.reason << "\n";
        CHECK(host.faults.empty());
        CHECK(device.quiescent());
    }
};

/* ---- data helpers ---------------------------------------------------------- */

using Matrix = std::vector<std::vector<int64_t>>;

static Matrix random_matrix(uint32_t rows, uint32_t cols, uint32_t seed, int64_t lo, int64_t hi)
{
    Matrix   m(rows, std::vector<int64_t>(cols));
    uint32_t x = seed * 2654435761u + 1u;
    for (auto &row : m)
        for (auto &v : row) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            v = lo + int64_t(x % uint32_t(hi - lo + 1));
        }
    return m;
}

/* Little-endian elements of @bytes_per bytes, row r at @addr + r * @stride. */
static void store(StandaloneHost &host, uint64_t addr, uint64_t stride, const Matrix &m,
                  uint32_t bytes_per)
{
    for (std::size_t r = 0; r < m.size(); ++r) {
        std::vector<uint8_t> bytes;
        for (int64_t v : m[r])
            for (uint32_t b = 0; b < bytes_per; ++b)
                bytes.push_back(uint8_t(uint64_t(v) >> (8 * b)));
        host.write_bytes(addr + r * stride, bytes);
    }
}

static Matrix load(const StandaloneHost &host, uint64_t addr, uint64_t stride,
                   uint32_t rows, uint32_t cols, uint32_t bytes_per)
{
    Matrix m(rows, std::vector<int64_t>(cols));
    for (uint32_t r = 0; r < rows; ++r) {
        const auto bytes = host.read_bytes(addr + r * stride, std::size_t(cols) * bytes_per);
        for (uint32_t c = 0; c < cols; ++c) {
            uint64_t raw = 0;
            for (uint32_t b = 0; b < bytes_per; ++b)
                raw |= uint64_t(bytes[c * bytes_per + b]) << (8 * b);
            m[r][c] = wrap_signed(int64_t(raw), 8 * bytes_per);
        }
    }
    return m;
}

/* Independent oracle: C = A x B with plain integers. */
static Matrix gemm(const Matrix &a, const Matrix &b)
{
    Matrix c(a.size(), std::vector<int64_t>(b[0].size(), 0));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b[0].size(); ++j)
            for (std::size_t k = 0; k < b.size(); ++k)
                c[i][j] += a[i][k] * b[k][j];
    return c;
}

static Matrix transpose(const Matrix &m)
{
    Matrix t(m[0].size(), std::vector<int64_t>(m.size()));
    for (std::size_t r = 0; r < m.size(); ++r)
        for (std::size_t c = 0; c < m[r].size(); ++c)
            t[c][r] = m[r][c];
    return t;
}

/* Raw and loop commands encode logical sizes even for physically transposed tiles. */
static void transposed_operands_match_oracle()
{
    for (const bool serial : {true, false})
        for (const bool ta : {true, false})
            for (const bool loop : {false, true}) {
                const uint64_t m = loop ? 27 : 3, n = loop ? 29 : 5, k = loop ? 41 : 7;
                const Matrix a = random_matrix(m, k, 91, -3, 3);
                const Matrix b = random_matrix(k, n, 92, -3, 3);
                const Matrix ap = ta ? transpose(a) : a;
                const Matrix bp = ta ? b : transpose(b);
                const uint64_t as = ap[0].size() + 3, bs = bp[0].size() + 5;
                Rig rig(16, gemmini_d16(), serial);
                store(rig.host, 0x10000, as, ap, 1);
                store(rig.host, 0x20000, bs, bp, 1);
                const uint64_t a_stride = loop ? 1 : 2;
                rig.config_ex(a_stride, 1, ta, !ta);
                /* Strides-only must preserve both transpose registers. */
                rig.cmd(0, 1u << 7 | a_stride << 16, 1ull << 48);
                rig.config_ld(0, as, 16);
                rig.config_ld(1, bs, 16);
                rig.config_st(n * 4);
                if (loop) {
                    rig.cmd(9, 7ull << 32 | 3ull << 16 | 5, 3ull << 32 | 2ull << 16 | 2);
                    rig.cmd(10, 0x10000, 0x20000);
                    rig.cmd(11, 0, 0x40000);
                    rig.cmd(12, as, bs);
                    rig.cmd(13, n, n);
                    rig.cmd(8, 2, ta ? 1 : 2);
                } else {
                    for (std::size_t row = 0; row < ap.size(); ++row)
                        rig.mvin(0x10000 + row * as, spad(row * a_stride), ap[0].size(), 1);
                    rig.mvin(0x20000, spad(32), bp[0].size(), bp.size(), 1);
                    rig.preload(spad(32), n, k, acc(0), n, m);
                    rig.compute(true, spad(0), k, m);
                    rig.mvout(0x40000, acc(0, false, true), n, m);
                }
                rig.run_clean();
                CHECK(load(rig.host, 0x40000, n * 4, m, n, 4) == gemm(a, b));
            }
    Rig bad;
    bad.config_ex(1, 1, true, true);
    bad.host.run();
    CHECK(bad.host.faults.size() == 1);
    CHECK(bad.host.faults[0].reason == "WS has only one transposer");
}

/* ---- tests ------------------------------------------------------------------- */

/*
 * Clock 1000, memory latency 100, DMA beat 16 B: each 16-byte row is one
 * request and the next request may go one cycle later.
 *
 * Times below are relative to controller arrival (six pipelined edges
 * from raw command acceptance: four queues, RS issue, controller FIFO).
 * Serial (reference order):
 *   CONFIG_LD  0 -> 1000;  CONFIG_ST 1000 -> 2000
 *   MVIN       Gets 3000 .. 18000; last response aligns to 19000, then
 *              four local pipeline stages and one write edge -> 24000
 *   MVOUT      first read at 24000, writer captures at 29000, Puts
 *              at 30000 .. 45000, last ack 45100
 *
 * Parallel (RS + units):
 *   CONFIG_LD  LD 0 -> 1000;  CONFIG_ST  ST 0 -> 1000 (overlap)
 *   MVIN       first row at 1000, Gets 2000 .. 17000, finish 23000
 *   MVOUT      reads spad 0 = MVIN's dst (RAW): waits for MVIN to
 *              complete, Puts 29000 .. 44000, last ack 44100
 */
static void round_trip_and_timing()
{
    for (const bool serial : {true, false}) {
        Rig rig(16, gemmini_d16(), serial);
        const Matrix a = random_matrix(16, 16, 1, -128, 127);
        store(rig.host, 0x1000, 16, a, 1);

        rig.config_ld(0, 16);
        rig.config_st(16);
        rig.mvin(0x1000, spad(0), 16, 16);
        rig.mvout(0x8000, spad(0), 16, 16);
        rig.run_clean();

        CHECK(load(rig.host, 0x8000, 16, 16, 16, 1) == a);
        CHECK(rig.host.now() == 6000 + (serial ? 45100 : 44100));
    }

    Rig rig;
    const Matrix a = random_matrix(16, 16, 1, -128, 127);
    store(rig.host, 0x1000, 16, a, 1);
    rig.config_ld(0, 16);
    rig.config_st(16);
    rig.mvin(0x1000, spad(0), 16, 16);
    rig.run_clean();

    /* Partial MVOUT writes only 7 columns of 5 rows; other bytes untouched. */
    rig.host.write_bytes(0x9000, std::vector<uint8_t>(16 * 16, 0xee));
    rig.mvout(0x9000, spad(0), 7, 5);
    rig.run_clean();
    const auto out = rig.host.read_bytes(0x9000, 16 * 16);
    for (uint32_t r = 0; r < 16; ++r)
        for (uint32_t c = 0; c < 16; ++c) {
            const bool written = r < 5 && c < 7;
            CHECK(out[r * 16 + c] == (written ? uint8_t(a[r][c]) : 0xee));
        }
}

/* 40 columns -> blocks of 16, 16, 8 at local rows base, base+16, base+32. */
static void multi_block_mvin()
{
    Rig rig;
    const Matrix b = random_matrix(16, 40, 2, -128, 127);
    store(rig.host, 0x2000, 40, b, 1);

    rig.config_ld(0, 40, 16);
    rig.mvin(0x2000, spad(100), 40, 16);
    rig.run_clean();

    std::vector<int64_t> row(16);
    for (uint32_t r = 0; r < 16; ++r)
        for (uint32_t blk = 0; blk < 3; ++blk) {
            rig.device.local_memory().read_spad(100 + blk * 16 + r, row.data());
            const uint32_t count = blk < 2 ? 16 : 8;
            for (uint32_t c = 0; c < count; ++c)
                CHECK(row[c] == b[r][blk * 16 + c]);
        }
}

static void mvin_scale_rounds_and_routes_by_input_width()
{
    Rig rig(16, gemmini_d16(), false, 1 << 20, 10000);
    const Matrix input = {{-128, -85, -5, -3, -1, 1, 3, 5, 85, 127}};
    const Matrix half = {{-64, -42, -2, -2, 0, 0, 2, 2, 42, 64}};
    const Matrix one_and_half = {{-128, -128, -8, -4, -2, 2, 4, 8, 127, 127}};
    const Matrix negative_double = {{127, 127, 10, 6, 2, -2, -6, -10, -128, -128}};
    const Matrix wide = {{-301, 301}};
    store(rig.host, 0x1000, 10, input, 1);
    store(rig.host, 0x1100, 8, wide, 4);
    store(rig.host, 0x1200, 2, {{3, -5}}, 1);
    rig.cmd(0, 0x3f000000ull << 32 | 1u << 8 | 1, 10);           /* MVIN: 0.5 */
    rig.cmd(0, 0x3fc00000ull << 32 | 1u << 8 | 1u << 3 | 1, 8); /* MVIN2: 1.5 */
    rig.cmd(0, 0xc0000000ull << 32 | 1u << 8 | 2u << 3 | 5, 10); /* MVIN3: -2, shrink */
    rig.mvin(0x1000, spad(0), 10, 1);
    rig.mvin(0x1000, spad(16), 10, 1, 1);
    rig.mvin(0x1000, acc(0), 10, 1, 14);
    rig.mvin(0x1100, acc(1), 2, 1, 1);

    /* State 0 changes while its earlier read is in flight. The repeater
     * shifts the already-scaled pixel into the preceding SPAD row. */
    /* 3 * 0x3f555556 is just above 2.5 in exact arithmetic, but rounds
     * to 2.5 in FP32 before the FP-to-int conversion. */
    rig.cmd(0, 0x3f555556ull << 32 | 2u << 8 | 1, 2);
    rig.mvin(0x1200, spad(33), 2, 1);
    rig.cmd(0, 0x7f800000ull << 32 | 1u << 8 | 1, 2);            /* +Inf */
    rig.mvin(0x1200, spad(48), 2, 1);
    rig.mvin(0, spad(49), 2, 1);                                 /* zero writer */
    rig.config_st(40);
    rig.mvout(0x2000, spad(0), 10, 1);
    rig.mvout(0x2100, spad(16), 10, 1);
    rig.mvout(0x2200, acc(0, false, true), 10, 1);
    rig.mvout(0x2300, acc(1, false, true), 2, 1);
    rig.mvout(0x2400, spad(32), 4, 2);
    rig.mvout(0x2500, spad(48), 2, 2);
    rig.run_clean();

    CHECK(load(rig.host, 0x2000, 40, 1, 10, 1) == half);
    CHECK(load(rig.host, 0x2100, 40, 1, 10, 1) == one_and_half);
    CHECK(load(rig.host, 0x2200, 40, 1, 10, 4) == negative_double);
    CHECK(load(rig.host, 0x2300, 40, 1, 2, 4) == wide);
    CHECK(load(rig.host, 0x2400, 40, 2, 4, 1) == Matrix({{0, 0, 2, -4}, {2, -4, 0, 0}}));
    CHECK(load(rig.host, 0x2500, 40, 2, 2, 1) == Matrix({{127, -128}, {0, 0}}));
}

/* ACC: 32-bit MVIN, accumulate, full-width and narrowed (clip, ReLU) MVOUT. */
static void accumulator_paths()
{
    Rig rig;
    Matrix v = random_matrix(16, 16, 3, -1000, 1000);
    v[0][0] = 300;  v[0][1] = -300;  v[0][2] = 127;  v[0][3] = -128;
    store(rig.host, 0x3000, 64, v, 4);

    rig.config_ld(0, 64);                       /* shrink = 0: 32-bit elements */
    rig.mvin(0x3000, acc(0), 16, 16);
    rig.config_st(64);
    rig.mvout(0x4000, acc(0, false, true), 16, 16);
    rig.config_st(16, 1);                       /* ReLU */
    rig.mvout(0x5000, acc(0), 16, 16);
    rig.config_st(16, 0);
    rig.mvout(0x6000, acc(0), 16, 16);
    rig.mvin(0x3000, acc(0, true), 16, 16);     /* add the same values again */
    rig.run_clean();

    CHECK(load(rig.host, 0x4000, 64, 16, 16, 4) == v);

    const Matrix relu = load(rig.host, 0x5000, 16, 16, 16, 1);
    const Matrix none = load(rig.host, 0x6000, 16, 16, 16, 1);
    for (uint32_t r = 0; r < 16; ++r)
        for (uint32_t c = 0; c < 16; ++c) {
            CHECK(none[r][c] == saturate_signed(v[r][c], 8));
            CHECK(relu[r][c] == saturate_signed(std::max<int64_t>(v[r][c], 0), 8));
        }
    CHECK(none[0][0] == 127 && none[0][1] == -128 && relu[0][1] == 0);

    std::vector<int64_t> row(16);
    rig.device.local_memory().read_acc(5, row.data());
    for (uint32_t c = 0; c < 16; ++c)
        CHECK(row[c] == 2 * v[5][c]);
}

/* One 16x16x16 tile, with a DMA port of 2 so requests must wait their turn. */
static void gemm_single_tile()
{
    Rig rig(2);
    const Matrix a = random_matrix(16, 16, 4, -128, 127);
    const Matrix b = random_matrix(16, 16, 5, -128, 127);
    store(rig.host, 0x1000, 16, a, 1);
    store(rig.host, 0x1100, 16, b, 1);

    rig.config_ex();
    rig.config_ld(0, 16);
    rig.config_st(64);
    rig.mvin(0x1000, spad(0), 16, 16);
    rig.mvin(0x1100, spad(16), 16, 16);
    rig.preload(spad(16), 16, 16, acc(0), 16, 16);
    rig.compute(true, spad(0), 16, 16);
    rig.mvout(0x7000, acc(0, false, true), 16, 16);
    rig.run_clean();

    CHECK(load(rig.host, 0x7000, 64, 16, 16, 4) == gemm(a, b));
    CHECK(rig.host.accepts.size() == 8);
}

/* One tile issued with CONFIG_EX requesting WS (ws_bit) or OS. */
static std::pair<Matrix, uint64_t> single_tile(Dataflow dataflow, bool ws_bit)
{
    NpuConfig c = gemmini_d16();
    c.dataflow = dataflow;
    Rig rig(2, c);
    store(rig.host, 0x1000, 16, random_matrix(16, 16, 4, -128, 127), 1);
    store(rig.host, 0x1100, 16, random_matrix(16, 16, 5, -128, 127), 1);
    store(rig.host, 0x1200, 16, random_matrix(16, 16, 6, -128, 127), 1);
    rig.cmd(0, uint64_t(ws_bit) << 2 | 1u << 16 | FP32_ONE << 32, 1ull << 48);
    rig.config_ld(0, 16);
    rig.config_st(64);
    rig.mvin(0x1000, spad(0), 16, 16);
    rig.mvin(0x1100, spad(16), 16, 16);
    rig.mvin(0x1200, spad(32), 16, 16);
    rig.preload(spad(16), 16, 16, acc(0), 16, 16);
    rig.compute(true, spad(0), 16, 16, spad(32), 16, 16);
    rig.mvout(0x7000, acc(0, false, true), 16, 16);
    rig.run_clean();
    return {load(rig.host, 0x7000, 64, 16, 16, 4), rig.device.ignored_dataflow_requests()};
}

/* A fixed dataflow (Configs.scala dataflow = WS or OS) ignores the CONFIG_EX
 * bit (ExecuteController.scala:77,559): the array computes its own dataflow
 * whatever the program asks for. BOTH follows the bit. */
static void fixed_dataflow_ignores_config_ex()
{
    const auto ws = single_tile(Dataflow::Both, true);
    const auto os = single_tile(Dataflow::Both, false);
    CHECK(ws.second == 0 && os.second == 0);
    CHECK(ws.first != os.first);
    for (bool bit : {true, false}) {
        const auto fixed_ws = single_tile(Dataflow::WeightStationary, bit);
        const auto fixed_os = single_tile(Dataflow::OutputStationary, bit);
        CHECK(fixed_ws.first == ws.first);
        CHECK(fixed_os.first == os.first);
        CHECK(fixed_ws.second == (bit ? 0u : 1u));
        CHECK(fixed_os.second == (bit ? 1u : 0u));
    }
}

/*
 * The store queue has 4 RS entries and an entry stays until its MVOUT is
 * acked: CONFIG_ST plus 6 MVOUTs must Stall and later be unstalled, and
 * every MVOUT still lands.
 */
static void store_queue_backpressure()
{
    Rig rig;
    const Matrix a = random_matrix(16, 16, 41, -128, 127);
    store(rig.host, 0x1000, 16, a, 1);
    rig.config_ld(0, 16);
    rig.config_st(16);
    rig.mvin(0x1000, spad(0), 16, 16);
    for (uint64_t n = 0; n < 6; ++n)
        rig.mvout(0x10000 + n * 0x1000, spad(0), 16, 16);
    rig.run_clean();

    CHECK(!rig.host.unstalls.empty());
    for (uint64_t n = 0; n < 6; ++n)
        CHECK(load(rig.host, 0x10000 + n * 0x1000, 16, 16, 16, 1) == a);
}

/*
 * K = 32 in two K tiles, accumulated in ACC:
 *   A (16x32) arrives as two 16-column blocks at SPAD 0 and 16 (one MVIN);
 *   B (32x16) arrives as two 16-row tiles at SPAD 32 and 48 (MVIN2, own stride).
 */
static void gemm_multi_k()
{
    Rig rig;
    const Matrix a = random_matrix(16, 32, 6, -128, 127);
    const Matrix b = random_matrix(32, 16, 7, -128, 127);
    store(rig.host, 0x10000, 32, a, 1);
    store(rig.host, 0x11000, 16, b, 1);

    rig.config_ex();
    rig.config_ld(0, 32, 16);
    rig.config_ld(1, 16);
    rig.config_st(64);
    rig.mvin(0x10000, spad(0), 32, 16);
    rig.mvin(0x11000, spad(32), 16, 16, 1);
    rig.mvin(0x11000 + 16 * 16, spad(48), 16, 16, 1);
    rig.preload(spad(32), 16, 16, acc(0), 16, 16);
    rig.compute(true, spad(0), 16, 16);
    rig.preload(spad(48), 16, 16, acc(0, true), 16, 16);
    rig.compute(true, spad(16), 16, 16);
    rig.mvout(0x12000, acc(0, false, true), 16, 16);
    rig.run_clean();

    CHECK(load(rig.host, 0x12000, 64, 16, 16, 4) == gemm(a, b));
}

/* Weight reuse: PRELOAD garbage + COMPUTE_ACCUMULATE keeps B in the array. */
static void gemm_weight_reuse()
{
    Rig rig;
    const Matrix a0 = random_matrix(16, 16, 8, -128, 127);
    const Matrix a1 = random_matrix(16, 16, 9, -128, 127);
    const Matrix b  = random_matrix(16, 16, 10, -128, 127);
    store(rig.host, 0x1000, 16, a0, 1);
    store(rig.host, 0x1100, 16, a1, 1);
    store(rig.host, 0x1200, 16, b, 1);

    rig.config_ex();
    rig.config_ld(0, 16);
    rig.config_st(64);
    rig.mvin(0x1000, spad(0), 16, 16);
    rig.mvin(0x1100, spad(16), 16, 16);
    rig.mvin(0x1200, spad(32), 16, 16);
    rig.preload(spad(32), 16, 16, acc(0), 16, 16);
    rig.compute(true, spad(0), 16, 16);
    rig.preload(GARBAGE, 0, 0, acc(16), 16, 16);
    rig.compute(false, spad(16), 16, 16);
    rig.mvout(0x2000, acc(0, false, true), 16, 16);
    rig.mvout(0x3000, acc(16, false, true), 16, 16);
    rig.run_clean();

    CHECK(load(rig.host, 0x2000, 64, 16, 16, 4) == gemm(a0, b));
    CHECK(load(rig.host, 0x3000, 64, 16, 16, 4) == gemm(a1, b));
}

/*
 * I=3, K=7, J=5 on DIM 16, over SPAD rows first filled with junk and with
 * junk weights already in the array: only the stated rows/columns may take
 * part (weights past B rows/cols count as 0, not as the previous weights).
 */
static void gemm_sub_dim()
{
    Rig rig;
    const Matrix junk = random_matrix(16, 16, 11, -128, 127);
    const Matrix a    = random_matrix(3, 7, 12, -128, 127);
    const Matrix b    = random_matrix(7, 5, 13, -128, 127);
    store(rig.host, 0x1000, 16, junk, 1);
    store(rig.host, 0x2000, 7, a, 1);
    store(rig.host, 0x3000, 5, b, 1);

    rig.config_ex();
    rig.config_ld(0, 16);
    rig.config_ld(1, 7);
    rig.config_ld(2, 5);
    rig.config_st(20);
    rig.mvin(0x1000, spad(0), 16, 16);
    rig.mvin(0x1000, spad(16), 16, 16);
    rig.preload(spad(16), 16, 16, acc(100), 16, 16);   /* junk weights in the array */
    rig.compute(true, spad(0), 16, 16);
    rig.mvin(0x2000, spad(0), 7, 3, 1);
    rig.mvin(0x3000, spad(16), 5, 7, 14);
    rig.preload(spad(16), 5, 7, acc(0), 5, 3);
    rig.compute(true, spad(0), 7, 3);
    rig.mvout(0x4000, acc(0, false, true), 5, 3);

    /* A read as 16 columns (junk past column 7): weight rows 7..15 must be 0. */
    rig.preload(spad(16), 5, 7, acc(200), 5, 3);
    rig.compute(true, spad(0), 16, 3);
    rig.mvout(0x5000, acc(200, false, true), 5, 3);
    rig.run_clean();

    CHECK(load(rig.host, 0x4000, 20, 3, 5, 4) == gemm(a, b));
    CHECK(load(rig.host, 0x5000, 20, 3, 5, 4) == gemm(a, b));
}

/* Unmodeled or malformed commands fault and are dropped; the rest still runs. */
static void faults_do_not_stop_the_model()
{
    Rig rig;
    const Matrix a = random_matrix(4, 16, 14, -128, 127);
    store(rig.host, 0x1000, 16, a, 1);

    rig.cmd(22, 0, 0);                         /* unsupported clock gating   */
    rig.mvin(0x1000, spad(0), 16, 4);           /* before any CONFIG_LD       */
    rig.cmd(8, 0, 3);                           /* two WS transposes          */
    rig.cmd(2, 0x1000, T(0, 16, 4), true, 5);   /* MVIN framed with xd=1      */
    rig.config_ld(0, 16);
    rig.config_st(16);
    rig.mvin(0x1000, spad(0), 16, 4);
    rig.mvout(0x8000, spad(0), 16, 4);
    rig.host.run();

    CHECK(rig.host.faults.size() == 4);
    // Loop decode and framing reject at acceptance. Commands 1 and 2
    // fault at controller arrival, in RS order on the same clock edge.
    CHECK(rig.host.faults[0].command_id == 3);
    CHECK(rig.host.faults[1].command_id == 4);
    CHECK(rig.host.faults[1].reason == std::string("non-canonical xd/xs1/xs2/rd framing"));
    CHECK(rig.host.faults[2].command_id == 1);
    CHECK(rig.host.faults[3].command_id == 2);
    CHECK(rig.host.faults[3].reason == std::string("MVIN before its CONFIG_LD"));
    CHECK(load(rig.host, 0x8000, 16, 4, 16, 1) == a);
    CHECK(rig.device.quiescent());
}

/* Counter reads use pre-write state; snapshots freeze every slot, not execution. */
static void counters_respond_and_snapshot()
{
    Rig rig;
    const Matrix a = random_matrix(4, 7, 121, -3, 3);
    store(rig.host, 0x1000, 7, a, 1);
    rig.config_ld(0, 7);
    rig.config_st(7);
    rig.run_clean();

    std::vector<std::pair<uint64_t, uint64_t>> expected;
    auto counter = [&](uint64_t options, uint64_t value) {
        expected.emplace_back(rig.next_id, value);
        rig.cmd(126, options, 0, true, 5);
    };
    const uint64_t ext = 1ull << 31;
    counter(ext | 1u << 12 | 8, 0);              /* slot 0: LD occupancy */
    counter(ext | 2u << 12 | 1u << 4 | 8, 0);   /* slot 1: ST occupancy */
    counter(ext | 3u << 12 | 2u << 4 | 8, 0);   /* slot 2: EX occupancy */
    counter(24u << 12 | 3u << 4 | 8, 0);        /* unsupported RTL event */
    rig.run_clean();

    rig.mvin(0x1000, spad(0), 7, 4);
    rig.mvin(0x1000, spad(16), 7, 4);
    rig.mvout(0x2000, spad(0), 7, 4);
    counter(4, 2);                              /* take all snapshots */
    rig.mvin(0x1000, spad(32), 7, 4);
    counter(0, 2);
    counter(1u << 4, 1);
    counter(2u << 4, 0);
    counter(2, 2);                              /* clear returns old snapshot */
    counter(0, 3);
    counter(1 | 4, 3);                          /* reset wins over take */
    counter(0, 3);                              /* selectors and RS survive */
    counter(3u << 4, 0);
    rig.run_clean();
    CHECK(load(rig.host, 0x2000, 7, 4, 7, 1) == a);
    counter(0, 0);
    counter(1u << 4, 0);
    rig.run_clean();
    CHECK(rig.host.responses.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        CHECK(rig.host.responses[i].command_id == expected[i].first);
        CHECK(rig.host.responses[i].value == expected[i].second);
    }
}

/* Records every trace event; replays them into another sink. */
struct Recorder final : TraceSink
{
    std::vector<CommandEvent> commands;
    std::vector<MemoryEvent>  memory_events;

    void command(const CommandEvent &e) override { commands.push_back(e); }
    void memory(const MemoryEvent &e) override { memory_events.push_back(e); }
};

/* While the host holds every Get, LD may launch exactly nCmds single-row
 * MVINs. Run both the RTL default and an explicit override. Check bytes
 * across the SPAD bank boundary using the smaller bus and row geometry. */
static void nondefault_dma_geometry_and_tracker()
{
    auto cfg = gemmini_d16();
    cfg.dim = 8;
    cfg.spad_banks = 2;
    cfg.spad_bank_rows = 32;
    cfg.acc_rows = 32;
    cfg.dma_bus_bits = 32;
    cfg.dma_max_bytes = 32;
    const uint32_t cols = cfg.dim;
    const uint32_t base = cfg.spad_bank_rows - 1;

    for (uint32_t override_slots : {0u, 2u}) {
        auto t = timing(16);
        t.xacts_per_stream = 24;
        t.load_commands_in_flight = override_slots;
        const uint32_t slots = override_slots ? override_slots : 24 / cfg.dim + 1;
        const uint32_t rows = slots + 1;
        const Matrix input = random_matrix(rows, cols, 101, -128, 127);
        Rig rig(cfg, t, 1 << 16, 40000);
        Recorder rec;
        rig.device.set_trace(&rec);
        store(rig.host, 0x1000, cols, input, 1);
        rig.config_ld(0, cols);
        for (uint32_t r = 0; r < rows; ++r)
            rig.mvin(0x1000 + r * cols, spad(base + r), cols, 1);
        rig.run_clean();

        uint32_t launched = 0;
        for (const auto &event : rec.memory_events) {
            if (event.done)
                break;
            ++launched;
        }
        CHECK(launched == slots);
        std::vector<int64_t> row(cols);
        for (uint32_t r = 0; r < rows; ++r) {
            rig.device.local_memory().read_spad(base + r, row.data());
            CHECK(row == input[r]);
        }
    }
}

/* NHWC inputs and HWIO kernels. CPU oracle indexes original image coordinates;
 * it never constructs the padded scratchpad representation used by the model. */
enum class ConvCase { Ordinary, Pooled, Dilated, Downsample };

static void convolution_matches_oracle(ConvCase mode = ConvCase::Ordinary)
{
    for (const auto &t : {timing(16, true), timing(16), [] {
             auto t = timing(16);
             t.functional = true;
             return t;
         }()})
        for (const uint64_t stride : {1, 2})
            for (const uint64_t flags : {0, 1, 0x200, 0x201, 0x300, 0x301}) {
                const bool ds = mode == ConvCase::Downsample;
                const uint64_t batches = 2, in_dim = ds ? 8 : 5, och = ds ? 20 : 21, kernel = ds ? 1 : 3;
                const uint64_t inch = flags >> 8 ? 3 : 19;
                const bool no_bias = flags & 1;
                const bool pool = mode == ConvCase::Pooled;
                const uint64_t dilation = mode == ConvCase::Dilated ? 2 : 1;
                if (mode != ConvCase::Ordinary && (stride != 2 || flags != (pool ? 0x300 : 0)))
                    continue; /* gemmini.h disables first-layer packing for dilation */
                constexpr uint64_t is = 23, ws = 25, os = 27;
                const uint64_t pad = ds ? 0 : dilation, span = (kernel - 1) * dilation + 1;
                const uint64_t od = (in_dim + 2 * pad - span) / stride + 1;
                const uint64_t trailing = od * stride + span - 1 - pad - in_dim;
                const uint64_t pd = pool ? (od + 2 - 3) / 2 + 1 : od;
                const Matrix input = random_matrix(batches * in_dim * in_dim, inch, 141, -1, 1);
                const Matrix weights = random_matrix(kernel * kernel * inch, och, 142, -1, 1);
                const Matrix bias = random_matrix(1, och, 143, -5, 5);
                Matrix want(batches * od * od, std::vector<int64_t>(och));
                for (uint64_t b = 0; b < batches; ++b)
                    for (uint64_t y = 0; y < od; ++y)
                        for (uint64_t x = 0; x < od; ++x)
                            for (uint64_t oc = 0; oc < och; ++oc) {
                                int64_t sum = no_bias ? 0 : bias[0][oc];
                                for (uint64_t ky = 0; ky < kernel; ++ky)
                                    for (uint64_t kx = 0; kx < kernel; ++kx) {
                                         const int64_t iy = int64_t(y * stride + ky * dilation) - int64_t(pad);
                                         const int64_t ix = int64_t(x * stride + kx * dilation) - int64_t(pad);
                                        if (iy < 0 || ix < 0 || iy >= int64_t(in_dim) || ix >= int64_t(in_dim))
                                            continue;
                                        for (uint64_t ic = 0; ic < inch; ++ic)
                                            sum += input[(b * in_dim + iy) * in_dim + ix][ic] *
                                                   weights[(ky * kernel + kx) * inch + ic][oc];
                                    }
                                 if (pool)
                                     sum = int64_t(std::nearbyint(sum * 0.5));
                                 want[(b * od + y) * od + x][oc] = std::clamp<int64_t>(sum, -128, 127);
                            }
                const auto first_pixel = want.front();
                if (pool) {
                    /* conv_with_pool.c: pool the already converted NHWC output.
                     * Include zeros outside the image; never seed an interior
                     * window with zero. */
                    Matrix pooled(batches * pd * pd, std::vector<int64_t>(och, -128));
                    for (uint64_t b = 0; b < batches; ++b)
                        for (uint64_t y = 0; y < pd; ++y)
                            for (uint64_t x = 0; x < pd; ++x)
                                for (int wy = -1; wy <= 1; ++wy)
                                    for (int wx = -1; wx <= 1; ++wx) {
                                        const int iy = int(y * 2) + wy, ix = int(x * 2) + wx;
                                        auto &dst = pooled[(b * pd + y) * pd + x];
                                        for (uint64_t ch = 0; ch < och; ++ch) {
                                            int64_t v = 0;
                                            if (iy >= 0 && ix >= 0 && iy < int(od) && ix < int(od))
                                                v = want[(b * od + iy) * od + ix][ch];
                                            dst[ch] = std::max(dst[ch], v);
                                        }
                                    }
                    want = std::move(pooled);
                }

                Rig rig(gemmini_d16(), t, 1 << 20, 100);
                Recorder rec;
                rig.device.set_trace(&rec);
                store(rig.host, 0x10000, is, input, 1);
                store(rig.host, 0x20000, ws, weights, 1);
                store(rig.host, 0x30000, och * 4, bias, 4);
                rig.config_st(os, 0, pool ? 0x3f000000u : FP32_ONE);
                if (ds) /* gemmini.h:2313: WS, zero EX scale, A stride = stride >> 1 */
                    rig.cmd(0, (stride >> 1) << 16 | 4, 1ull << 48);
                else
                    rig.config_ex(stride);
                rig.cmd(16, och << 48 | inch << 32 | in_dim << 16 | batches,
                        pad << 48 | stride << 32 | pd << 16 | od);
                rig.cmd(17, kernel << 48 | (pool ? 3ull << 32 | 2ull << 16 | 1 : 1ull << 32 | 1ull << 16),
                        batches << 48 | pd << 32 | pd << 16 | och);
                rig.cmd(18, kernel << 48 | kernel << 32 | inch << 16 | pad,
                        trailing << 48 | pad << 32 | trailing << 16 | pool);
                rig.cmd(19, od << 48 | (pool ? 2ull << 32 | 1ull << 21 | 2ull << 10 : 0) | dilation,
                        is << 48 | ws << 32 | os << 16 | od);
                rig.cmd(20, 0x20000, 0x40000);
                rig.cmd(21, 0x30000, 0x10000);
                rig.cmd(15, ds ? (1u << 18 | 1u << 16 | 1u << 8) : flags,
                        uint64_t(ds) << 1 | !pool);
                const uint64_t loop_id = rig.next_id - 1;
                rig.run_clean();
                CHECK(load(rig.host, 0x40000, os, batches * pd * pd, och, 1) == want);
                Tick loop_done = 0, last_child = 0;
                for (const auto &event : rec.commands) {
                    if (event.stage != Stage::Retired)
                        continue;
                    if (event.command_id == loop_id)
                        loop_done = event.tick;
                    if (event.parent_id == loop_id)
                        last_child = std::max(last_child, event.tick);
                }
                CHECK(loop_done == last_child && loop_done > 0);
                if (pool) {
                    /* LoopConvSt's post-config disables pooling but preserves
                     * the conversion scale. A raw store must now emit one pixel. */
                    rig.host.write_bytes(0x50000 + os, {0x55});
                    rig.mvout(0x50000, acc(0), 16, 1);
                    rig.run_clean();
                    CHECK(load(rig.host, 0x50000, os, 1, 16, 1)[0] ==
                          std::vector<int64_t>(first_pixel.begin(), first_pixel.begin() + 16));
                    CHECK(rig.host.read_bytes(0x50000 + os, 1)[0] == 0x55);
                }
            }
}

/* conv_stride.cmds, changing only the four DRAM pointer operands.
 * Input is NHWC, flattened weights HWIO, and bias is 32-bit acc_t. */
static void convolution_captured_strides_match_oracle()
{
    constexpr uint64_t batches = 2, in_dim = 14, inch = 16, och = 18;
    constexpr uint64_t kernel = 3, od = 7, is = 22, ws = 32, os = 20;
    const Matrix input = random_matrix(batches * in_dim * in_dim, inch, 181, -2, 2);
    const Matrix weights = random_matrix(kernel * kernel * inch, och, 182, -2, 2);
    const Matrix bias = random_matrix(1, och, 183, -300, 300);
    Matrix want(batches * od * od, std::vector<int64_t>(os, 0));
    for (uint64_t b = 0; b < batches; ++b)
        for (uint64_t y = 0; y < od; ++y)
            for (uint64_t x = 0; x < od; ++x)
                for (uint64_t oc = 0; oc < och; ++oc) {
                    int32_t sum = int32_t(bias[0][oc]);
                    for (uint64_t ky = 0; ky < kernel; ++ky)
                        for (uint64_t kx = 0; kx < kernel; ++kx) {
                            const int64_t iy = int64_t(y * 2 + ky) - 1;
                            const int64_t ix = int64_t(x * 2 + kx) - 1;
                            if (iy < 0 || ix < 0 || iy >= int64_t(in_dim) || ix >= int64_t(in_dim))
                                continue;
                            for (uint64_t ic = 0; ic < inch; ++ic)
                                sum += int32_t(input[(b * in_dim + iy) * in_dim + ix][ic] *
                                               weights[(ky * kernel + kx) * inch + ic][oc]);
                        }
                    want[(b * od + y) * od + x][oc] =
                        sum > 127 ? 127 : (sum < -128 ? -128 : sum);
                }

    Rig rig;
    store(rig.host, 0x10000, is, input, 1);
    store(rig.host, 0x20000, ws, weights, 1);
    store(rig.host, 0x30000, och * 4, bias, 4);
    rig.cmd(7, 0, 0);
    rig.cmd(0, 0x2, 0x3f80000000000014);
    rig.cmd(0, 0x20004, 0x1000000000000);
    rig.cmd(16, 0x120010000e0002, 0x1000200070007);
    rig.cmd(17, 0x3000100010000, 0x2000700070012);
    rig.cmd(18, 0x3000300100001, 0x1000100010000);
    rig.cmd(19, 0x7000000000001, 0x16002000140007);
    rig.cmd(20, 0x20000, 0x40000);
    rig.cmd(21, 0x30000, 0x10000);
    rig.cmd(15, 0x50100, 0x1);
    CHECK(rig.next_id == 11);
    rig.run_clean();
    CHECK(load(rig.host, 0x40000, os, batches * od * od, os, 1) == want);
}

/* conv.cmds encodes the first tile of the non-BAREMETAL 224x224 conv.c:
 * four batches, 8x16 output pixels, and the first 16 of 32 channels. */
static void convolution_captured_pixel_packing_matches_oracle()
{
    constexpr uint64_t batches = 4, in_dim = 224, inch = 3, och = 32;
    constexpr uint64_t kernel = 3, od = 112, orows = 8, ocols = 16, ochs = 16;
    const Matrix input = random_matrix(batches * in_dim * in_dim, inch, 191, -2, 2);
    const Matrix weights = random_matrix(kernel * kernel * inch, och, 192, -2, 2);
    const Matrix bias = random_matrix(1, och, 193, -300, 300);
    std::vector<uint8_t> want(batches * od * od * och, 0);
    for (uint64_t b = 0; b < batches; ++b)
        for (uint64_t y = 0; y < orows; ++y)
            for (uint64_t x = 0; x < ocols; ++x)
                for (uint64_t oc = 0; oc < ochs; ++oc) {
                    int32_t sum = int32_t(bias[0][oc]);
                    for (uint64_t ky = 0; ky < kernel; ++ky)
                        for (uint64_t kx = 0; kx < kernel; ++kx) {
                            const int64_t iy = int64_t(y * 2 + ky) - 1;
                            const int64_t ix = int64_t(x * 2 + kx) - 1;
                            if (iy < 0 || ix < 0 || iy >= int64_t(in_dim) || ix >= int64_t(in_dim))
                                continue;
                            for (uint64_t ic = 0; ic < inch; ++ic)
                                sum += int32_t(input[(b * in_dim + iy) * in_dim + ix][ic] *
                                               weights[(ky * kernel + kx) * inch + ic][oc]);
                        }
                    const int32_t clipped = sum > 127 ? 127 : (sum < -128 ? -128 : sum);
                    want[((b * od + y) * od + x) * och + oc] = uint8_t(clipped);
                }

    for (const bool serial : {true, false}) {
        Rig rig(16, gemmini_d16(), serial, 4 << 20);
        store(rig.host, 0x1000, inch, input, 1);
        store(rig.host, 0xa0000, och, weights, 1);
        store(rig.host, 0xa1000, och * 4, bias, 4);
        rig.cmd(7, 0, 0);
        rig.cmd(0, 0x2, 0x3f80000000000020);
        rig.cmd(0, 0x20004, 0x1000000000000);
        rig.cmd(16, 0x20000300e00004, 0x1000200700070);
        rig.cmd(17, 0x3000100010000, 0x4000800100010);
        rig.cmd(18, 0x3000300030001, 0x100000000);
        rig.cmd(19, 0x8000000000001, 0x3002000200010);
        rig.cmd(20, 0xa0000, 0x100000);
        rig.cmd(21, 0xa1000, 0x1000);
        rig.cmd(15, 0x10300, 0x1);
        CHECK(rig.next_id == 11);
        rig.run_clean();
        CHECK(rig.host.read_bytes(0x100000, want.size()) == want);
    }
}

/* Full BAREMETAL conv.c replay: odd input width and both channel counts
 * cross DIM. Flattened weights are HWIO, bias is acc_t (32-bit). */
static void convolution_captured_baremetal_matches_oracle()
{
    constexpr uint64_t batches = 2, in_dim = 17, inch = 18, och = 19;
    constexpr uint64_t kernel = 3, od = 9;
    const Matrix input = random_matrix(batches * in_dim * in_dim, inch, 201, -2, 2);
    const Matrix weights = random_matrix(kernel * kernel * inch, och, 202, -2, 2);
    const Matrix bias = random_matrix(1, och, 203, -2, 2);
    Matrix want(batches * od * od, std::vector<int64_t>(och));
    for (uint64_t b = 0; b < batches; ++b)
        for (uint64_t y = 0; y < od; ++y)
            for (uint64_t x = 0; x < od; ++x)
                for (uint64_t oc = 0; oc < och; ++oc) {
                    int32_t sum = int32_t(bias[0][oc]);
                    for (uint64_t ky = 0; ky < kernel; ++ky)
                        for (uint64_t kx = 0; kx < kernel; ++kx) {
                            const int64_t iy = int64_t(y * 2 + ky) - 1;
                            const int64_t ix = int64_t(x * 2 + kx) - 1;
                            if (iy < 0 || ix < 0 || iy >= int64_t(in_dim) || ix >= int64_t(in_dim))
                                continue;
                            for (uint64_t ic = 0; ic < inch; ++ic)
                                sum += int32_t(input[(b * in_dim + iy) * in_dim + ix][ic] *
                                               weights[(ky * kernel + kx) * inch + ic][oc]);
                        }
                    want[(b * od + y) * od + x][oc] =
                        sum > 127 ? 127 : (sum < -128 ? -128 : sum);
                }

    for (const bool serial : {true, false})
        for (const Tick memory_latency : {0, 100, 1000, 10000, 100000}) {
            Rig rig(16, gemmini_d16(), serial, 1 << 20, memory_latency);
            store(rig.host, 0x10000, inch, input, 1);
            store(rig.host, 0x20000, och, weights, 1);
            store(rig.host, 0x30000, och * 4, bias, 4);
            rig.cmd(7, 0, 0);
            rig.cmd(0, 0x2, 0x3f80000000000013);
            rig.cmd(0, 0x20004, 0x1000000000000);
            rig.cmd(16, 0x13001200110002, 0x1000200090009);
            rig.cmd(17, 0x3000100010000, 0x2000900090013);
            rig.cmd(18, 0x3000300120001, 0x2000100020000);
            rig.cmd(19, 0x9000000000001, 0x12001300130009);
            rig.cmd(20, 0x20000, 0x40000);
            rig.cmd(21, 0x30000, 0x10000);
            rig.cmd(15, 0x50100, 0x1);
            CHECK(rig.next_id == 11);

            /* Acceptance is asynchronous, including in serial mode. A CPU
             * must wait for completion before comparing output bytes. */
            rig.host.run(0);
            CHECK(rig.host.accepts.size() == 10);
            CHECK(!rig.device.quiescent());
            CHECK(load(rig.host, 0x40000, och, batches * od * od, och, 1) != want);
            rig.run_clean();
            CHECK(load(rig.host, 0x40000, och, batches * od * od, och, 1) == want);
        }
}

/* tiled_conv_dw selects the channel in all four DRAM pointers; the packed
 * three-pixel PRELOAD consumes three consecutive taps, not an HWIO row. */
static void depthwise_channel_slices_match_oracle()
{
    constexpr uint64_t chs = 17, side = 5, od = 3, taps = 3;
    const Matrix input = random_matrix(side * side, chs, 111, -7, 7);
    const Matrix weights = random_matrix(chs, taps * taps, 112, -3, 3);
    const Matrix bias = random_matrix(1, chs, 113, -11, 11);
    Matrix want(od * od, bias.front());
    for (int y = 0; y < int(od); ++y)
        for (int x = 0; x < int(od); ++x)
            for (unsigned ch = 0; ch < chs; ++ch) {
                auto &sum = want[y * od + x][ch];
                for (int ky = 0; ky < 3; ++ky)
                    for (int kx = 0; kx < 3; ++kx) {
                        const int iy = y * 2 + ky - 1, ix = x * 2 + kx - 1;
                        if (iy >= 0 && iy < int(side) && ix >= 0 && ix < int(side))
                            sum += input[iy * side + ix][ch] * weights[ch][ky * taps + kx];
                    }
                sum = std::clamp<int64_t>(sum, -128, 127);
            }
    for (bool serial : {false, true}) {
        Rig rig(16, gemmini_d16(), serial);
        store(rig.host, 0x1000, chs, input, 1);
        store(rig.host, 0x2000, 9, weights, 1);
        store(rig.host, 0x3000, chs * 4, bias, 4);
        rig.config_ex(2);
        rig.config_st(chs);
        rig.cmd(16, chs << 48 | chs << 32 | side << 16 | 1, 1ull << 48 | 2ull << 32 | od << 16 | od);
        rig.cmd(17, taps << 48 | 1ull << 32 | 1ull << 16, 1ull << 48 | od << 32 | od << 16 | 1);
        rig.cmd(18, taps << 48 | taps << 32 | 1ull << 16 | 1, 2ull << 48 | 1ull << 32 | 2ull << 16);
        rig.cmd(19, od << 48 | 1, chs << 48 | 1ull << 32 | chs << 16 | od);
        for (uint64_t ch = 0; ch < chs; ++ch) {
            rig.cmd(20, 0x2000 + ch * 9, 0x4000 + ch);
            rig.cmd(21, 0x3000 + ch * 4, 0x1000 + ch);
            rig.cmd(15, 3 << 8 | 1 << 6, 1);
        }
        rig.run_clean();
        CHECK(load(rig.host, 0x4000, chs, od * od, chs, 1) == want);
    }
}

static void mvout_pools_converted_lanes()
{
    for (bool serial : {true, false}) {
        Rig rig(16, gemmini_d16(), serial);
        /* Negative scale distinguishes max(convert(x)) from convert(max(x)).
         * The last channel also distinguishes ReLU before/after scale. */
        const Matrix input = {{3, 513, -5}, {5, 600, -7}, {9, 300, 3},
                              {7, 301, 5}, {11, 299, 3}, {15, 513, 7}};
        store(rig.host, 0x1000, 12, input, 4);
        rig.config_ld(0, 12);
        rig.mvin(0x1000, acc(17), 3, 6);
        rig.host.write_bytes(0x2000, std::vector<uint8_t>(24, 0x55));
        /* 2x2 window, left pad 1, one row of three pooled pixels. Also
         * request a second row (bottom pad), with DRAM pitch of five pixels. */
        rig.cmd(0, 3ull << 56 | 2ull << 48 | 3ull << 40 | 2ull << 32 | 5ull << 24 |
                   1u << 10 | 2u << 6 | 1u << 4 | 6, 0xbf000000ull << 32 | 3);
        rig.mvout(0x2000, acc(17), 3, 0);
        rig.run_clean();
        CHECK(load(rig.host, 0x2000, 3, 3, 3, 1) ==
              Matrix({{0, 0, 0}, {-2, -128, 0}, {-2, -128, 0}}));
        CHECK(load(rig.host, 0x200f, 3, 3, 3, 1) == Matrix(3, std::vector<int64_t>(3, 0)));
        CHECK(rig.host.read_bytes(0x2009, 6) == std::vector<uint8_t>(6, 0x55));

        /* DMA.scala pools the low 16 signed bytes of full-width data, not
         * signed words. A trailing garbage request writes input-width length. */
        rig.cmd(0, 3ull << 56 | 2ull << 48 | 3ull << 40 | 1ull << 32 | 3ull << 24 |
                   2u << 6 | 1u << 4 | 2, FP32_ONE << 32 | 12);
        rig.host.write_bytes(0x3000, std::vector<uint8_t>(36, 0xaa));
        rig.mvout(0x3000, acc(17, false, true), 3, 0);
        rig.run_clean();
        CHECK(load(rig.host, 0x3000, 12, 1, 3, 4) == Matrix({{11, 600, 5}}));
        CHECK(rig.host.read_bytes(0x3018, 4) == std::vector<uint8_t>({15, 0, 0, 0xaa}));

        /* Zero stride and nonzero size is a 1-D store, not max pooling. */
        rig.cmd(0, 3ull << 56 | 2ull << 48 | 5ull << 24 | 1u << 6 | 2, FP32_ONE << 32 | 12);
        rig.mvout(0x4000, acc(17, false, true), 3, 0);
        rig.run_clean();
        CHECK(load(rig.host, 0x4000, 12, 3, 3, 4) == Matrix(input.begin(), input.begin() + 3));
        CHECK(load(rig.host, 0x403c, 12, 3, 3, 4) == Matrix(input.begin() + 3, input.end()));
    }
}

/* gemmini.h sp_tiled_resadd: K=0, two independently scaled narrow
 * ACC loads, and an ordinary scaled store. Include a J tail beyond the
 * 64-byte DMA block and untouched stride padding in the comparison. */
static void loop_ws_resadd_matches_oracle()
{
    constexpr unsigned rows = 19, cols = 67;
    const Matrix a = random_matrix(rows, cols, 121, -127, 127);
    const Matrix b = random_matrix(rows, cols, 122, -127, 127);
    for (bool serial : {false, true})
        for (unsigned stride : {cols, cols + 8}) {
            Rig rig(16, gemmini_d16(), serial);
            store(rig.host, 0x1000, stride, a, 1);
            store(rig.host, 0x2000, stride, b, 1);
            const bool relu = stride != cols;
            Matrix want(rows, std::vector<int64_t>(stride, -33));
            store(rig.host, 0x3000, stride, want, 1);
            rig.config_st(stride, relu, 0x3f000000u);
            rig.config_ex();
            rig.cmd(0, 0x40000000ull << 32 | 16u << 16 | 1u << 8 | 5, stride);
            rig.cmd(0, 0xbf800000ull << 32 | 16u << 16 | 1u << 8 | 13, stride);
            rig.cmd(9, 13u << 16 | 13, 5u << 16 | 2);
            rig.cmd(10, 0x1000, 0x2000);
            rig.cmd(11, 0, 0x3000);
            rig.cmd(12, stride, stride);
            rig.cmd(13, 0, stride);
            rig.cmd(8, uint64_t(relu) << 8, 4);
            rig.run_clean();
            for (unsigned y = 0; y < rows; ++y)
                for (unsigned x = 0; x < cols; ++x) {
                    auto sum = std::clamp<int64_t>(2 * a[y][x], -128, 127) - b[y][x];
                    want[y][x] = std::max<int64_t>(relu ? 0 : -128, int64_t(std::nearbyint(sum * 0.5)));
                }
            CHECK(load(rig.host, 0x3000, stride, rows, stride, 1) == want);
        }
}

static void convolution_unsupported_flags_fault()
{
    for (const auto &flags : std::vector<std::pair<uint64_t, uint64_t>>{
             {0, 0x21}, {0, 0x11}, {3u << 16, 1}, {3u << 18, 1}, {1u << 20, 1}}) {
        Rig rig;
        rig.cmd(19, 1, 0);
        rig.cmd(15, flags.first, flags.second);
        rig.host.run();
        CHECK(rig.host.faults.size() == 1);
        CHECK(rig.host.faults[0].reason == "LOOP_CONV unsupported layout/flags");
        CHECK(rig.device.quiescent());
    }
}

static void convolution_training_flags_are_ignored()
{
    Rig rig;
    store(rig.host, 0x1000, 1, {{-3}, {1}, {4}, {7}}, 1);
    store(rig.host, 0x2000, 1, {{3}}, 1);
    rig.config_ex();
    rig.config_st(1);
    rig.cmd(16, 1ull << 48 | 1ull << 32 | 2ull << 16 | 1, 1ull << 32 | 2ull << 16 | 2);
    rig.cmd(17, 1ull << 48 | 1ull << 32 | 1ull << 16, 1ull << 48 | 2ull << 32 | 2ull << 16 | 1);
    rig.cmd(18, 1ull << 48 | 1ull << 32 | 1ull << 16, 0);
    rig.cmd(19, 2ull << 48 | 1, 1ull << 48 | 1ull << 32 | 1ull << 16 | 2);
    rig.cmd(21, 0x3000, 0x1000);

    uint64_t output = 0x4000;
    uint64_t ignored = 0;
    for (const auto &flags : std::vector<std::pair<uint64_t, uint64_t>>{
             {0, 1}, {2, 1}, {4, 1}, {8, 1}, {16, 1}, {32, 1}, {0, 5}, {0x3e, 5}}) {
        rig.cmd(20, 0x2000, output);
        rig.cmd(15, flags.first | 1, flags.second); /* no bias */
        rig.run_clean();
        CHECK(load(rig.host, output, 1, 4, 1, 1) == Matrix({{-9}, {3}, {12}, {21}}));
        ignored += flags.first != 0 || flags.second != 1;
        CHECK(rig.device.ignored_training_conv_commands() == ignored);
        output += 0x100;
    }
    rig.cmd(19, 2ull << 48 | 2, 1ull << 48 | 1ull << 32 | 1ull << 16 | 2);
    rig.cmd(15, 1, 1);                             /* kernel_dilation = 2, not masked */
    rig.run_clean();                               /* 1x1 dilation cannot change any tap */
    CHECK(load(rig.host, output - 0x100, 1, 4, 1, 1) == Matrix({{-9}, {3}, {12}, {21}}));
    CHECK(rig.device.ignored_training_conv_commands() == ignored);
}

/* Width crosses DIM; three queued loops reuse both local-memory halves.
 * The kernel is 1x1, so an independent matrix oracle owns the pixel results. */
static void convolution_spatial_tiles_and_partitions()
{
    constexpr uint64_t d = 17, ci = 3, co = 5;
    const Matrix weights = random_matrix(ci, co, 152, -2, 2);
    const Matrix bias = random_matrix(1, co, 153, -10, 10);
    for (const uint64_t stride : {1, 2})
        for (const bool serial : {true, false}) {
        const uint64_t ind = (d - 1) * stride + 1;
        const Matrix input = random_matrix(ind * ind, ci, 151, -2, 2);
        Matrix pixels(d * d);
        for (uint64_t y = 0; y < d; ++y)
            for (uint64_t x = 0; x < d; ++x)
                pixels[y * d + x] = input[y * stride * ind + x * stride];
        Matrix want = gemm(pixels, weights);
        for (auto &row : want)
            for (uint64_t c = 0; c < co; ++c)
                row[c] = saturate_signed(row[c] + bias[0][c], 8);
        Rig rig(16, gemmini_d16(), serial);
        store(rig.host, 0x10000, ci, input, 1);
        store(rig.host, 0x20000, co, weights, 1);
        store(rig.host, 0x30000, co * 4, bias, 4);
        rig.config_ex(stride);
        rig.config_st(co);
        rig.cmd(16, co << 48 | ci << 32 | ind << 16 | 1, stride << 32 | d << 16 | d);
        rig.cmd(17, 1ull << 48 | 1ull << 32 | 1ull << 16,
                1ull << 48 | d << 32 | d << 16 | co);
        rig.cmd(18, 1ull << 48 | 1ull << 32 | ci << 16, (stride - 1) << 48 | (stride - 1) << 16);
        rig.cmd(19, d << 48 | 1, ci << 48 | co << 32 | co << 16 | d);
        rig.cmd(21, 0x30000, 0x10000);
        for (uint64_t i = 0; i < 3; ++i) {
            rig.cmd(20, 0x20000, 0x40000 + i * 0x10000);
            rig.cmd(15, 0, 1);
        }
        rig.run_clean();
        for (uint64_t i = 0; i < 3; ++i)
            CHECK(load(rig.host, 0x40000 + i * 0x10000, co, d * d, co, 1) == want);
    }
}

/* Output=0 retains C for the next channel slice; bias=0 then skips clearing it. */
static void convolution_channel_slices_accumulate()
{
    constexpr uint64_t d = 3, ci = 7, co = 5;
    const Matrix input = random_matrix(d * d, ci, 161, -2, 2);
    const Matrix weights = random_matrix(ci, co, 162, -2, 2);
    const Matrix bias = random_matrix(1, co, 163, -10, 10);
    Matrix want = gemm(input, weights);
    for (auto &row : want)
        for (uint64_t c = 0; c < co; ++c)
            row[c] = saturate_signed(row[c] + bias[0][c], 8);
    for (const bool serial : {true, false}) {
        Rig rig(16, gemmini_d16(), serial);
        store(rig.host, 0x10000, ci, input, 1);
        store(rig.host, 0x20000, co, weights, 1);
        store(rig.host, 0x30000, co * 4, bias, 4);
        rig.config_ex();
        rig.config_st(co);
        rig.cmd(16, co << 48 | ci << 32 | d << 16 | 1, 1ull << 32 | d << 16 | d);
        rig.cmd(17, 1ull << 48 | 1ull << 32 | 1ull << 16,
                1ull << 48 | d << 32 | d << 16 | co);
        rig.cmd(19, d << 48 | 1, ci << 48 | co << 32 | co << 16 | d);
        rig.cmd(18, 1ull << 48 | 1ull << 32 | 4ull << 16, 0);
        rig.cmd(20, 0x20000, 0);
        rig.cmd(21, 0x30000, 0x10000);
        rig.cmd(15, 0, 1);
        rig.cmd(18, 1ull << 48 | 1ull << 32 | 3ull << 16, 0);
        rig.cmd(20, 0x20000 + 4 * co, 0x40000);
        rig.cmd(21, 0, 0x10000 + 4);
        rig.cmd(15, 0, 1);
        rig.run_clean();
        CHECK(load(rig.host, 0x40000, co, d * d, co, 1) == want);
    }
}

/*
 * Widest legal precision: INT32 inputs, 64-bit array output, DIM 2. Each
 * product is 2^62 and their sum 2^63, which wraps to INT64_MIN. Signed
 * int64 accumulation would overflow here (caught by UBSan).
 */
static void wide_precision_wraps()
{
    NpuConfig c         = gemmini_d16();
    c.input_bits        = 32;
    c.array_output_bits = 64;
    c.accumulator_bits  = 64;
    c.dim               = 2;
    c.spad_banks        = 2;
    c.spad_bank_rows    = 2;
    c.acc_banks         = 2;
    c.acc_rows          = 4;
    c.dma_bus_bits      = 64;
    Rig rig(16, c);

    const Matrix m(2, std::vector<int64_t>(2, INT32_MIN));
    store(rig.host, 0x1000, 8, m, 4);
    store(rig.host, 0x1100, 8, m, 4);

    rig.config_ex();
    rig.config_ld(0, 8);
    rig.config_st(16);
    rig.mvin(0x1000, spad(0), 2, 2);
    rig.mvin(0x1100, spad(2), 2, 2);
    rig.preload(spad(2), 2, 2, acc(0), 2, 2);
    rig.compute(true, spad(0), 2, 2);
    rig.mvout(0x2000, acc(0, false, true), 2, 2);
    rig.run_clean();

    const Matrix out = load(rig.host, 0x2000, 16, 2, 2, 8);
    for (const auto &row : out)
        for (int64_t v : row)
            CHECK(v == INT64_MIN);
}

/* A DMA range that crosses 2^64 is rejected, not wrapped to address 0. */
static void dma_range_wrap_faults()
{
    Rig rig;
    rig.config_ld(0, 4096);
    rig.mvin(0xfffffffffffff000ull, spad(0), 16, 2);   /* row 1 would be 0 */
    rig.host.run();

    CHECK(rig.host.faults.size() == 1);
    CHECK(rig.host.faults[0].reason == std::string("MVIN DRAM range wraps past 2^64"));
    CHECK(rig.device.quiescent());
}

/* D16 keeps 14 block-stride bits: 0x4010 behaves as 16 (bit 14 dropped). */
static void block_stride_narrowed()
{
    Rig rig;
    const Matrix b = random_matrix(16, 32, 15, -128, 127);
    store(rig.host, 0x2000, 32, b, 1);

    rig.config_ld(0, 32, 0x4000 | 16);
    rig.mvin(0x2000, spad(100), 32, 16);
    rig.run_clean();

    std::vector<int64_t> row(16);
    for (uint32_t r = 0; r < 16; ++r) {
        rig.device.local_memory().read_spad(116 + r, row.data());
        for (uint32_t c = 0; c < 16; ++c)
            CHECK(row[c] == b[r][16 + c]);
    }
}

/*
 * MVOUT from ACC with scale 0.5: float multiply, round half to even
 * (1.5 -> 2, 2.5 -> 2, -1.5 -> -2), then int8 saturation.
 */
static void acc_scale_rounds_half_even()
{
    Rig rig;
    const std::vector<int64_t> in  = {1, 3, 5, -1, -3, 255, -255, 7};
    const std::vector<int64_t> out = {0, 2, 2,  0, -2, 127, -128, 4};
    Matrix m(1, std::vector<int64_t>(16, 0));
    std::copy(in.begin(), in.end(), m[0].begin());
    store(rig.host, 0x1000, 64, m, 4);

    rig.config_ld(0, 64);
    rig.config_st(16, 0, 0x3f000000u);                 /* 0.5f */
    rig.mvin(0x1000, acc(0), 16, 1);
    rig.mvout(0x2000, acc(0), 16, 1);
    rig.run_clean();

    const Matrix got = load(rig.host, 0x2000, 16, 1, 16, 1);
    for (uint32_t c = 0; c < 16; ++c)
        CHECK(got[0][c] == (c < out.size() ? out[c] : 0));
}

static void mvout_baseline_activations_only_scale_and_clip()
{
    Rig rig;
    const Matrix in = {{-301, -5, -3, -1, 0, 1, 3, 5, 301}};
    const Matrix want = {{-128, -2, -2, 0, 0, 0, 2, 2, 127}};
    store(rig.host, 0x1000, 36, in, 4);
    rig.config_ld(0, 36);
    rig.mvin(0x1000, acc(0), 9, 1);
    uint64_t ignored = 0;
    for (const uint32_t act : {0, 2, 3}) {
        rig.config_st(9, act, 0x3f000000u);
        rig.mvout(0x2000 + 16 * act, acc(0), 9, 1);
        rig.run_clean();
        CHECK(load(rig.host, 0x2000 + 16 * act, 9, 1, 9, 1) == want);
        ignored += act != 0;
        CHECK(rig.device.ignored_activation_commands() == ignored);
    }
    rig.mvout(0x3000, acc(0, false, true), 9, 1);
    rig.run_clean();
    CHECK(load(rig.host, 0x3000, 9, 1, 9, 4) == in);
    CHECK(rig.device.ignored_activation_commands() == ignored);
    rig.cmd(0, 3u | 1u << 16, 0);                   /* CONFIG_NORM cannot select act 4 */
    rig.host.run();
    CHECK(rig.host.faults.size() == 1);
}

static void loop_ws_igelu_uses_baseline_store()
{
    Rig rig;
    store(rig.host, 0x1000, 1, {{3}}, 1);
    store(rig.host, 0x2000, 4, {{-100, -1, 1, 100}}, 1);
    rig.config_ex();
    rig.config_ld(0, 1, 16);
    rig.config_ld(1, 4, 16);
    rig.cmd(9, 15ull << 32 | 12ull << 16 | 15, 1ull << 32 | 1ull << 16 | 1);
    rig.cmd(10, 0x1000, 0x2000);
    rig.cmd(12, 1, 4);
    rig.cmd(13, 4, 4);
    for (const uint32_t act : {0, 3}) {
        rig.config_st(4, act, 0x3f000000u);
        rig.cmd(11, 0, 0x4000 + 16 * act);
        rig.cmd(8, act << 8, 0);
        rig.run_clean();
        CHECK(load(rig.host, 0x4000 + 16 * act, 4, 1, 4, 1) == Matrix({{-128, -2, 2, 127}}));
        CHECK(rig.device.ignored_activation_commands() == (act == 3 ? 1u : 0u));
    }
    rig.cmd(8, 2u << 8, 0);
    rig.cmd(8, 4u << 8, 0);
    rig.host.run();
    CHECK(rig.host.faults.size() == 2);
    CHECK(rig.device.ignored_activation_commands() == 1);
}

/*
 * WS bias: C = A * B + D, where D covers only 2 rows x 3 cols; the rest of
 * C gets no bias even though the SPAD rows around D hold nonzero data.
 * The ACC bias path is checked separately with non-identity execute scale.
 */
static void compute_adds_partial_bias()
{
    Rig rig;
    const Matrix a = random_matrix(4, 4, 21, -3, 3);
    const Matrix b = random_matrix(4, 4, 22, -3, 3);
    const Matrix d = random_matrix(4, 4, 23, 1, 5);
    store(rig.host, 0x1000, 16, a, 1);
    store(rig.host, 0x1100, 16, b, 1);
    store(rig.host, 0x1200, 16, d, 1);

    rig.config_ex();
    rig.config_ld(0, 16);
    rig.config_st(16);
    rig.mvin(0x1000, spad(0), 4, 4);
    rig.mvin(0x1100, spad(16), 4, 4);
    rig.mvin(0x1200, spad(32), 4, 4);
    rig.preload(spad(16), 4, 4, acc(0), 4, 4);
    rig.compute(true, spad(0), 4, 4, spad(32), 3, 2);
    rig.mvout(0x2000, acc(0), 4, 4);
    rig.run_clean();

    const Matrix got = load(rig.host, 0x2000, 16, 4, 4, 1);
    for (uint32_t i = 0; i < 4; ++i)
        for (uint32_t j = 0; j < 4; ++j) {
            int64_t want = (i < 2 && j < 3) ? d[i][j] : 0;
            for (uint32_t k = 0; k < 4; ++k)
                want += a[i][k] * b[k][j];
            CHECK(got[i][j] == want);
        }

}

static std::size_t count(const std::string &text, const std::string &what)
{
    std::size_t n = 0;
    for (auto at = text.find(what); at != std::string::npos; at = text.find(what, at + 1))
        ++n;
    return n;
}

/*
 * Every command goes Accepted -> Issued -> Retired in tick order on the
 * right unit; every DMA request is issued once and handled once, and the
 * bytes add up. The Chrome writer turns them into one slice per command
 * and one async pair per request.
 */
static void trace_lifecycle_and_dma()
{
    Rig      rig;
    Recorder rec;
    rig.device.set_trace(&rec);

    const Matrix a = random_matrix(16, 16, 31, -128, 127);
    store(rig.host, 0x1000, 16, a, 1);
    rig.config_ld(0, 16);
    rig.config_st(16);
    rig.mvin(0x1000, spad(0), 16, 16);
    rig.mvout(0x2000, spad(0), 16, 16);
    rig.run_clean();

    const uint64_t n_commands = rig.next_id - 1;
    CHECK(rec.commands.size() == 3 * n_commands);
    for (uint64_t id = 1; id <= n_commands; ++id) {
        std::vector<CommandEvent> life;
        for (const auto &e : rec.commands)
            if (e.command_id == id)
                life.push_back(e);
        CHECK(life.size() == 3);
        CHECK(life[0].stage == Stage::Accepted && life[1].stage == Stage::Issued &&
              life[2].stage == Stage::Retired);
        CHECK(life[0].tick <= life[1].tick && life[1].tick <= life[2].tick);
        CHECK(!life[2].faulted);
        CHECK(life[0].unit == (id == 3 ? Unit::Load : id == 4 ? Unit::Store : Unit::Config));
    }

    std::map<uint64_t, Tick> issued;
    uint64_t read_bytes = 0, write_bytes = 0, handled = 0;
    for (const auto &m : rec.memory_events) {
        if (!m.done) {
            CHECK(issued.emplace(m.request_id, m.tick).second);
            continue;
        }
        CHECK(issued.count(m.request_id) == 1 && issued[m.request_id] <= m.tick);
        (m.op == MemoryOp::Read ? read_bytes : write_bytes) += m.size;
        ++handled;
    }
    CHECK(handled == issued.size());
    CHECK(read_bytes == 256 && write_bytes == 256);

    /* Per-request mode: one async slice per memory request. */
    std::ostringstream json;
    {
        ChromeTraceWriter writer(json, 1000.0, true);
        for (const auto &e : rec.commands)
            writer.command(e);
        for (const auto &m : rec.memory_events)
            writer.memory(m);
    }
    const std::string text = json.str();
    CHECK(text.front() == '[' && text.substr(text.size() - 2) == "]\n");
    CHECK(count(text, "\"ph\":\"X\"") == n_commands);
    CHECK(count(text, "\"ph\":\"b\"") == handled);
    CHECK(count(text, "\"ph\":\"e\"") == handled);

    /*
     * Summary mode, with events in simulation order: one slice per command
     * and direction, whose bytes and requests add up to the requests'.
     */
    std::vector<std::pair<Tick, int>> order;
    for (size_t i = 0; i < rec.commands.size(); ++i)
        order.emplace_back(rec.commands[i].tick, int(i));
    for (size_t i = 0; i < rec.memory_events.size(); ++i)
        order.emplace_back(rec.memory_events[i].tick, -1 - int(i));
    std::stable_sort(order.begin(), order.end(),
                     [](const auto &a, const auto &b) { return a.first < b.first; });
    std::set<std::pair<uint64_t, int>> spans;
    for (const auto &m : rec.memory_events)
        spans.emplace(m.command_id, int(m.op));
    std::ostringstream summary;
    {
        ChromeTraceWriter writer(summary, 1000.0);
        for (const auto &[tick, i] : order) {
            if (i >= 0)
                writer.command(rec.commands[size_t(i)]);
            else
                writer.memory(rec.memory_events[size_t(-1 - i)]);
        }
    }
    const std::string brief = summary.str();
    CHECK(brief.front() == '[' && brief.substr(brief.size() - 2) == "]\n");
    CHECK(count(brief, "\"ph\":\"X\"") == n_commands);
    CHECK(count(brief, "\"ph\":\"b\"") == spans.size());
    CHECK(count(brief, "\"ph\":\"e\"") == spans.size());
    uint64_t span_bytes = 0, span_requests = 0;
    for (size_t at = brief.find("\"bytes\":"); at != std::string::npos;
         at = brief.find("\"bytes\":", at + 1))
        span_bytes += std::stoull(brief.substr(at + 8));
    for (size_t at = brief.find("\"requests\":"); at != std::string::npos;
         at = brief.find("\"requests\":", at + 1))
        span_requests += std::stoull(brief.substr(at + 11));
    CHECK(span_bytes == read_bytes + write_bytes);
    CHECK(span_requests == handled);

    /* TOGSim lines: one INST_ISSUED and one INST_FINISHED per command. */
    std::ostringstream log;
    TogsimTraceWriter togsim(log, 100);
    TraceFanout fanout;
    fanout.add(&togsim);
    for (const auto &e : rec.commands)
        fanout.command(e);
    const std::string lines = log.str();
    CHECK(count(lines, "][INST_ISSUED][INST_ID=") == n_commands);
    CHECK(count(lines, "][INST_FINISHED][INST_ID=") == n_commands);
    CHECK(count(lines, "\n") == 2 * n_commands);
    CHECK(lines.find("[Core 0][INST_ISSUED][INST_ID=3] MVIN\n") != std::string::npos);
}

/*
 * The same program in serial and parallel mode: identical DRAM bytes, the
 * parallel run finishes sooner (an independent MVIN/MVOUT pair overlaps
 * the GEMM), and the MVOUT of C retires only after the COMPUTE that
 * writes C (PRELOAD completes with its COMPUTE).
 */
static void parallel_matches_serial()
{
    const Matrix a = random_matrix(16, 16, 51, -128, 127);
    const Matrix b = random_matrix(16, 16, 52, -128, 127);
    const Matrix e = random_matrix(16, 16, 53, -128, 127);
    Tick end[2] = {0, 0};

    for (const bool serial : {true, false}) {
        Rig      rig(16, gemmini_d16(), serial);
        Recorder rec;
        rig.device.set_trace(&rec);
        store(rig.host, 0x1000, 16, a, 1);
        store(rig.host, 0x1100, 16, b, 1);
        store(rig.host, 0x1200, 16, e, 1);

        rig.config_ex();
        rig.config_ld(0, 16);
        rig.config_st(64);
        rig.mvin(0x1000, spad(0), 16, 16);
        rig.mvin(0x1100, spad(16), 16, 16);
        rig.preload(spad(16), 16, 16, acc(0), 16, 16);
        rig.compute(true, spad(0), 16, 16);                    /* id 7 */
        rig.mvout(0x7000, acc(0, false, true), 16, 16);        /* id 8 */
        rig.mvin(0x1200, spad(64), 16, 16);                    /* independent */
        rig.config_st(16);
        rig.mvout(0x9000, spad(64), 16, 16);
        rig.run_clean();

        CHECK(load(rig.host, 0x7000, 64, 16, 16, 4) == gemm(a, b));
        CHECK(load(rig.host, 0x9000, 16, 16, 16, 1) == e);
        end[serial ? 0 : 1] = rig.host.now();

        Tick compute_done = 0, mvout_done = 0;
        for (const auto &ev : rec.commands) {
            if (ev.stage != Stage::Retired)
                continue;
            if (ev.command_id == 7) compute_done = ev.tick;
            if (ev.command_id == 8) mvout_done = ev.tick;
        }
        CHECK(compute_done > 0 && mvout_done > compute_done);
    }
    CHECK(end[1] < end[0]);
}

/*
 * LOOP_WS, set up as gemmini.h tiled_matmul_outer does: C = A * B + D with
 * I x J x K = 2 x 2 x 3 tiles, padding on every dimension (27 x 29 x 41),
 * int32 bias D and full-width C. Checked against the CPU oracle in serial
 * and parallel mode; LOOP_WS itself retires after its last MVOUT.
 */
static void loop_ws_matches_oracle()
{
    constexpr uint64_t M = 27, N = 29, KD = 41;            /* real sizes   */
    constexpr uint64_t A_S = 48, B_S = 32, D_S = 32, C_S = 32;  /* elements */
    const Matrix a = random_matrix(M, KD, 61, -3, 3);
    const Matrix b = random_matrix(KD, N, 62, -3, 3);
    const Matrix d = random_matrix(M, N, 63, -50, 50);
    Matrix want = gemm(a, b);
    for (uint64_t i = 0; i < M; ++i)
        for (uint64_t j = 0; j < N; ++j)
            want[i][j] += d[i][j];

    for (int mode : {0, 1, 2}) {
        auto t = timing(16, mode == 1);
        t.functional = mode == 2;
        Rig rig(gemmini_d16(), t, 1 << 20, 100);
        Recorder rec;
        rig.device.set_trace(&rec);
        store(rig.host, 0x10000, A_S, a, 1);
        store(rig.host, 0x20000, B_S, b, 1);
        store(rig.host, 0x30000, D_S * 4, d, 4);

        rig.config_ex();
        rig.config_st(C_S * 4);
        rig.config_ld(0, A_S, 16);
        rig.config_ld(1, B_S, 16);
        rig.config_ld(2, D_S * 4, 16);
        rig.cmd(9, 7ull << 32 | 3ull << 16 | 5, 3ull << 32 | 2ull << 16 | 2);  /* pads, bounds */
        rig.cmd(10, 0x10000, 0x20000);                    /* A, B          */
        rig.cmd(11, 0x30000, 0x40000);                    /* D, C          */
        rig.cmd(12, A_S, B_S);
        rig.cmd(13, D_S, C_S);
        rig.cmd(8, 1u << 1 | 1u, 0);                      /* full_C, ex_accumulate */
        const uint64_t loop_id = rig.next_id - 1;
        rig.run_clean();

        CHECK(load(rig.host, 0x40000, C_S * 4, M, N, 4) == want);

        Tick loop_done = 0, last_generated = 0;
        for (const auto &e : rec.commands)
            if (e.stage == Stage::Retired) {
                if (e.command_id == loop_id)
                    loop_done = e.tick;
                if (e.parent_id == loop_id)
                    last_generated = std::max(last_generated, e.tick);
            }
        CHECK(last_generated > 0 && loop_done == last_generated);
    }
}

/*
 * EX timing (clock 1000, ex_latency 10, ex_min_rows 4), operands zero-filled:
 *   parallel: same-bank A and following real D require 32 read edges;
 *             garbage D with a 2-row A uses the 4-row WS floor.
 *   serial:   two separate 16-row passes, each with a 10-cycle tail.
 */
static void ex_pipeline_timing()
{
    for (const bool serial : {true, false}) {
        Rig      rig(16, gemmini_d16(), serial);
        Recorder rec;
        rig.device.set_trace(&rec);

        rig.config_ex();                                            /* 1 */
        rig.config_ld(0, 16);                                       /* 2 */
        rig.mvin(0, spad(0), 16, 16);                               /* 3 */
        rig.mvin(0, spad(16), 16, 16);                              /* 4 */
        for (uint32_t n = 0; n < 2; ++n) {                          /* 5..8 */
            rig.preload(spad(16), 16, 16, acc(16 * n), 16, 16);
            rig.compute(true, spad(0), 16, 16);
        }
        for (uint32_t n = 0; n < 2; ++n) {                          /* 9..12 */
            rig.preload(GARBAGE, 16, 2, acc(32 + 16 * n), 16, 2);
            rig.compute(false, spad(0), 16, 2);
        }
        rig.run_clean();

        std::map<uint64_t, Tick> retired, issued;
        for (const auto &e : rec.commands)
            if (e.stage == Stage::Retired)
                retired[e.command_id] = e.tick;
            else if (e.stage == Stage::Issued)
                issued[e.command_id] = e.tick;
        CHECK(issued[8] - issued[6] == (serial ? 52000u : 32000u));
        if (!serial)
            CHECK(retired[12] - retired[10] == 4000);
    }
}

// ZeroWriter drives 16 consecutive write edges. A PRELOAD which reads
// different rows of the same single-port bank must lose all 16 edges;
// switching only the load destination bank removes the contention.
static void mesh_vs_spad_write_port()
{
    auto compute_start = [](uint32_t dst) {
        Rig rig;
        Recorder rec;
        rig.device.set_trace(&rec);
        rig.config_ld(0, 16);
        rig.config_ex();
        rig.mvin(0, spad(dst), 16, 16);
        rig.preload(spad(0), 16, 16, acc(0), 16, 16);
        rig.compute(true, spad(32), 16, 16);
        rig.run_clean();
        for (const auto &e : rec.commands)
            if (e.command_id == 5 && e.stage == Stage::Issued)
                return e.tick;
        throw std::logic_error("missing mesh issue");
    };
    CHECK(compute_start(128) == compute_start(4096 + 128) + 16 * 1000);
}

/*
 * Internal counter events, clock 1000, 16-byte DMA beat:
 *   CONFIG_LD  LD busy 0 -> 1000
 *   MVIN 16x16 LD busy 1000 -> 23000 (through final local write)
 * so LOAD_ACTIVE_CYCLE (9) = 15 (first row fires in waiting_for_command),
 * MAIN_LD_CYCLES (1, LD alone busy) = 23 and MAIN_LD_ST_CYCLES (4) = 0.
 */
static void counters_count_internal_events()
{
    Rig rig;
    const Matrix a = random_matrix(16, 16, 131, -128, 127);
    store(rig.host, 0x1000, 16, a, 1);

    auto counter = [&](uint64_t options) {
        rig.cmd(126, options, 0, true, 5);
        rig.run_clean();
        return rig.host.responses.back().value;
    };
    auto config = [](uint64_t slot, uint64_t event) { return event << 12 | slot << 4 | 8; };

    counter(config(0, 9));
    counter(config(1, 1));
    counter(config(2, 4));
    rig.config_ld(0, 16);
    rig.mvin(0x1000, spad(0), 16, 16);
    rig.run_clean();

    CHECK(counter(0u << 4) == 15);
    CHECK(counter(1u << 4) == 23);
    CHECK(counter(2u << 4) == 0);
    CHECK(counter(config(1, 1)) == 23);          /* read old value, then zero */
    CHECK(counter(1u << 4) == 0);
    CHECK(counter(1) == 15);                     /* reset: slot 0 read first */
    CHECK(counter(0u << 4) == 0);
}

static void counter_cmd(Rig &r, uint64_t options)
{
    r.cmd(126, options, 0, true, 5);
}

static void select_event(Rig &r, unsigned slot, unsigned event, bool external = false)
{
    counter_cmd(r, uint64_t(external) << 31 | event << 12 | slot << 4 | 8);
}

/* D32 permits a single 32-row command. Run each direction alone to
 * saturate its IDs: sharing A would interleave the streams instead.
 * First row at edge 1; IDs at 2..17. Row 17 is buffered. At 18..22 full (the
 * response at 22 follows device advancement); resume on 23. Port capacity
 * 64 cannot cause this stall. Splitting after row 17 puts the same five
 * reader stalls on the FIRST row of command 2 (DMA_WAIT). The writer has
 * five metadata slots, so command 2 has already entered ACTIVE when full. */
static void bounded_stream_timelines()
{
    for (bool split : {false, true})
        for (bool observe_writes : {false, true}) {
            auto cfg = gemmini_d16();
            cfg.dim = 32;
            Rig rig(64, cfg, false, 1 << 20, 20000);
            select_event(rig, 0, observe_writes ? 12 : 9);
            select_event(rig, 1, observe_writes ? 11 : 8);
            select_event(rig, 2, observe_writes ? 14 : 10);
            select_event(rig, 3, observe_writes ? 21 : 18);
            select_event(rig, 4, observe_writes ? 5 : 4, true);
            select_event(rig, 5, observe_writes ? 7 : 6, true);
            rig.config_ld(0, 16, 32);
            rig.config_st(16);
            auto pair = [&](unsigned start, unsigned rows) {
                if (observe_writes)
                    rig.mvout(0x2000 + start * 16, spad(64 + start), 16, rows);
                else
                    rig.mvin(0x1000 + start * 16, spad(start), 16, rows);
            };
            pair(0, split ? 17 : 32);
            if (split)
                pair(17, 15);
            rig.run_clean();
            for (unsigned i = 0; i < 6; ++i)
                counter_cmd(rig, i << 4);
            rig.run_clean();
            const auto &v = rig.host.responses;
            CHECK(v[6].value == (split ? (observe_writes ? 35u : 30u) : 36u));
            CHECK(v[7].value == (split && !observe_writes ? 5u : 0u));
            CHECK(v[8].value == 5);
            CHECK(v[9].value == 32 + 5);
            CHECK(v[10].value == 32 * 16);
            CHECK(v[11].value == 32 * 20);
        }

    auto cfg = gemmini_d16();
    cfg.dim = 32;
    Rig mixed(64, cfg, false, 1 << 20, 20000);
    Recorder rec;
    mixed.device.set_trace(&rec);
    mixed.config_ld(0, 16, 32);
    mixed.config_st(16);
    mixed.mvin(0x1000, spad(0), 16, 32);
    mixed.mvout(0x2000, spad(64), 16, 32);
    mixed.run_clean();
    // 32 one-beat messages per stream, one shared A and one shared D.
    // Fixed 20-edge host service, no write scaling or multi-beat reads.
    std::set<Tick> launches, returns;
    for (const auto &e : rec.memory_events)
        CHECK((e.done ? returns : launches).insert(e.tick).second);
    CHECK(launches.size() == 64 && returns.size() == 64);
    for (const auto t : launches)
        CHECK(returns.count(t + 20000) == 1);
}

/* Nonzero stride-zero MVIN: one 64-byte Get, broadcast to all 16 rows.
 * Four 16-byte D beats each contribute 64 (not 16) to the RTL byte event.
 * Store reads four blocks per row, writes one four-beat Put per row. */
static void wide_dma_counters()
{
    Rig rig(64, gemmini_d16(), false, 1 << 20, 10000);
    const Matrix one = random_matrix(1, 64, 927, -128, 127);
    store(rig.host, 0x1000, 64, one, 1);
    select_event(rig, 0, 9);
    select_event(rig, 1, 12);
    select_event(rig, 2, 18);
    select_event(rig, 3, 21);
    for (unsigned i = 4; i < 8; ++i)
        select_event(rig, i, i, true);
    rig.config_ld(0, 0, 16);
    rig.config_st(64);
    rig.mvin(0x1000, spad(0), 64, 16);
    rig.mvout(0x2000, spad(0), 64, 16);
    rig.run_clean();
    CHECK(load(rig.host, 0x2000, 64, 16, 64, 1) == Matrix(16, one[0]));
    for (unsigned i = 0; i < 8; ++i)
        counter_cmd(rig, i << 4);
    rig.run_clean();
    const auto &v = rig.host.responses;
    CHECK(v[8].value == 1);                 /* single-row sending tail */
    CHECK(v[9].value == 63 + 14 * 3);      /* final stall hidden by 5 metadata slots */
    CHECK(v[10].value == 1 && v[11].value == 64);
    CHECK(v[12].value == 256 && v[13].value == 16 * 64);
    CHECK(v[14].value == 10 + 3 && v[15].value == 16 * (3 + 10));
}

/* bareMetalC/gemmini_counter.c: commands queued in program order, including
 * RS stalls. run_clean after snapshot/read is the fence, not before them. */
static void gemmini_counter_replay()
{
    Rig rig(16, gemmini_d16(), false, 1 << 20, 40000);
    std::vector<uint8_t> input(8 * 256);
    for (unsigned i = 0; i < input.size(); ++i)
        input[i] = uint8_t(i % 256 + i / 256);
    rig.host.write_bytes(0x1000, input);
    rig.cmd(7, 0, 0);
    select_event(rig, 0, 9);
    counter_cmd(rig, 0);
    rig.config_ld(0, 16, 16);
    rig.config_st(16);
    auto moves = [&] {
        for (unsigned i = 0; i < 8; ++i) {
            rig.mvin(0x1000 + 256 * i, spad(i * 16), 16, 16);
            rig.mvout(0x2000 + 256 * i, spad(i * 16), 16, 16);
        }
    };
    moves();
    counter_cmd(rig, 0);
    counter_cmd(rig, 4);
    counter_cmd(rig, 0);
    rig.run_clean();
    counter_cmd(rig, 0);
    counter_cmd(rig, 2);
    counter_cmd(rig, 0);
    counter_cmd(rig, 1);
    counter_cmd(rig, 0);
    select_event(rig, 7, 1, true);
    moves();
    counter_cmd(rig, 7 << 4 | 4);
    counter_cmd(rig, 7 << 4);
    rig.run_clean();
    const auto &v = rig.host.responses;
    CHECK(v.size() == 13 && v[1].value == 0 && v[2].value > 0);
    CHECK(v[4].value == v[5].value);
    CHECK(v[7].value >= v[4].value + 10 && v[9].value == 0);
    CHECK(v[11].value >= 2 && v[12].value == v[11].value);
    CHECK(rig.host.read_bytes(0x2000, input.size()) == input);
    std::cout << "gemmini_counter replay: init/live/snapshot/fenced/unfrozen/reset/RS/snapshot =";
    for (auto i : {1, 2, 4, 5, 7, 9, 11, 12})
        std::cout << ' ' << v[i].value;
    std::cout << '\n';
}

/* matmul_os.c's garbage C keeps the sum in the array until the last K
 * block. Padded D has an extra row and column not covered by the product. */
static void os_padded_chain()
{
    for (bool serial : {false, true})
        for (int mode = 0; mode < 3; ++mode)
            for (bool to_acc : {false, true}) {
                const bool ta = mode != 0, tb = mode == 2;
                const Matrix a = {{3, -5, 2}, {-9, 1, 4}};
                const Matrix b = {{1, 76, -87}, {0, -51, 43}, {-2, 25, -62}};
                const Matrix d = {{2, 1, -5, 5}, {4, -3, 1, -3}, {-7, 3, -1, 9}};
                const Matrix ap = ta ? transpose(a) : a, bp = tb ? transpose(b) : b;
                Rig rig(16, gemmini_d16(), serial);
                rig.config_ld(0, 16);
                for (const auto &[row, m] : std::map<int, Matrix>{{0, ap}, {16, bp}, {32, d}}) {
                    store(rig.host, 0x1000 + row * 16, 16, m, 1);
                    rig.mvin(0x1000 + row * 16, spad(row), m[0].size(), m.size());
                }
                rig.cmd(0, FP32_ONE << 32 | 1u << 16 | unsigned(tb) << 9 |
                           unsigned(ta) << 8 | 1u << 3, 1ull << 48 | 1);
                rig.cmd(0, 1u << 16 | 1u << 7, 1ull << 48);   /* only strides */
                rig.preload(spad(32), 4, 3, GARBAGE, 4, 3);
                rig.compute(true, spad(0), 3, 2, spad(16), 3, 3);
                rig.preload(GARBAGE, 0, 0, to_acc ? acc(64) : spad(64), 4, 3);
                rig.compute(false, spad(0), 3, 2, spad(16), 3, 3);
                if (to_acc) {
                    rig.preload(spad(32), 4, 3, acc(64, true), 4, 3);
                    rig.compute(true, spad(0), 3, 2, GARBAGE, 3, 3);
                }
                const unsigned bytes = to_acc ? 4 : 1;
                rig.config_st(4 * bytes);
                rig.mvout(0x4000, to_acc ? acc(64, false, true) : spad(64), 4, 3);
                rig.run_clean();
                const Matrix ab = gemm(a, b);
                Matrix want = d;
                for (unsigned i = 0; i < 3; ++i)
                    for (unsigned j = 0; j < 4; ++j) {
                        const double half_d = d[i][j] / 2.0;
                        const int64_t v = std::llrint(half_d + (i < 2 && j < 3 ? ab[i][j] : 0));
                        want[i][j] = to_acc ? v + std::llrint(half_d) :
                                              std::clamp<int64_t>(v, 0, 127);
                    }
                CHECK(load(rig.host, 0x4000, 4 * bytes, 3, 4, bytes) == want);
            }
}

/* Two 16-term blocks of (-128)^2 give exactly +2^19. The MAC output
 * wire is SInt20 even in BOTH/OS. It wraps BEFORE the rounded shift. */
static void os_spatial_width()
{
    for (bool serial : {false, true}) {
        Rig rig(16, gemmini_d16(), serial);
        const Matrix m(16, std::vector<int64_t>(16, -128));
        store(rig.host, 0x1000, 16, m, 1);
        rig.config_ld(0, 16);
        rig.mvin(0x1000, spad(0), 16, 16);
        rig.cmd(0, FP32_ONE << 32 | 1u << 16, 1ull << 48 | 33); /* 5-bit shift = 1 */
        for (int k = 0; k < 2; ++k) {
            rig.preload(GARBAGE, 16, 16, k ? acc(0) : GARBAGE, 1, 1);
            rig.compute(!k, spad(0), 48, 1, spad(0), 1, 16); /* 5-bit column field: 16 */
        }
        rig.config_st(4);
        rig.mvout(0x2000, acc(0, false, true), 1, 1);
        rig.run_clean();
        CHECK(load(rig.host, 0x2000, 4, 1, 1, 4)[0][0] == -262144);

        /* Two real tags around a STAY: the first sees the propagating
         * D, without a shift; the second drains the still-active sum.
         * OS stride 2 places logical row zero at base + 15 - 2*15. */
        store(rig.host, 0x3000, 1, {{3}, {-7}}, 1);
        rig.config_ld(0, 1);
        rig.mvin(0x3000, spad(32), 1, 2);
        rig.cmd(0, FP32_ONE << 32 | 1u << 16, 2ull << 48 | 1);
        rig.preload(GARBAGE, 0, 0, acc(64), 1, 1);
        rig.compute(true, spad(32), 1, 1, spad(32), 1, 1);
        rig.preload(spad(33), 1, 1, acc(96), 1, 1);
        rig.compute(false, spad(32), 1, 1, spad(32), 1, 1);
        rig.mvout(0x4000, acc(49, false, true), 1, 1);
        rig.mvout(0x5000, acc(81, false, true), 1, 1);
        rig.run_clean();
        CHECK(load(rig.host, 0x4000, 4, 1, 1, 4)[0][0] == -7);
        CHECK(load(rig.host, 0x5000, 4, 1, 1, 4)[0][0] == 9);
    }
}

static void os_transposer_conflict()
{
    Rig rig;
    rig.cmd(0, FP32_ONE << 32 | 1u << 16 | 1u << 9, 1ull << 48);
    rig.host.run();
    CHECK(rig.host.faults.size() == 1);
}

/* CONFIG_EX, not CONFIG_ST, scales ACC reads. Negative scale distinguishes
 * ReLU before scaling on reads from ReLU after clipping on SPAD writes. */
static void ws_acc_operands()
{
    for (bool serial : {false, true}) {
        Rig rig(16, gemmini_d16(), serial);
        const Matrix x = {{3, -40, 999}, {5, 255, 1}, {-70, 7, 12}};
        store(rig.host, 0x1000, 12, x, 4);
        rig.config_ld(0, 12);
        rig.mvin(0x1000, acc(0), 3, 3);
        rig.cmd(0, 0xbf000000ull << 32 | 1u << 16 | 1u << 3 | 4, 1ull << 48 | 9);
        rig.preload(acc(0, false, true), 3, 3, acc(16), 3, 3);
        rig.compute(true, acc(0), 3, 3, acc(0), 3, 3);
        rig.config_st(12);
        rig.mvout(0x2000, acc(16, false, true), 3, 3);
        rig.run_clean();
        const Matrix scaled = {{-2, 0, -128}, {-2, -128, 0}, {0, -4, -6}};
        Matrix want = gemm(scaled, scaled);
        for (unsigned i = 0; i < 3; ++i)
            for (unsigned j = 0; j < 3; ++j)
                want[i][j] += scaled[i][j];
        CHECK(load(rig.host, 0x2000, 12, 3, 3, 4) == want);
    }
}

static void ws_stay_and_spad()
{
    for (bool serial : {false, true}) {
        Rig rig(16, gemmini_d16(), serial);
        const Matrix a = {{-9, 7}}, b = {{15, -13}, {-3, 21}}, d = {{1, 2}, {5, -7}};
        store(rig.host, 0x1000, 2, a, 1);
        store(rig.host, 0x1100, 2, b, 1);
        store(rig.host, 0x1200, 2, d, 1);
        rig.config_ld(0, 2);
        rig.mvin(0x1000, spad(0), 2, 1);
        rig.mvin(0x1100, spad(16), 2, 2);
        rig.mvin(0x1200, spad(32), 2, 2);
        rig.cmd(0, FP32_ONE << 32 | 1u << 16 | 1u << 3 | 4, 1ull << 48 | 4);
        rig.preload(spad(16), 2, 2, GARBAGE, 2, 1);
        rig.compute(true, spad(0), 2, 1);
        rig.compute(false, spad(0), 2, 1);     /* single mul: no output tag */
        rig.preload(spad(32), 2, 2, spad(0), 2, 2);
        rig.compute(false, spad(0), 2, 1, spad(32), 2, 2);
        rig.config_st(2);
        rig.mvout(0x2000, spad(0), 2, 2);
        rig.run_clean();
        const Matrix want = {{0, 127}, {5, 0}};    /* A padded on row 1; no shift in WS */
        CHECK(load(rig.host, 0x2000, 2, 2, 2, 1) == want);

        /* Consecutive single PRELOADs: the zero A/B of the second
         * pass produce zero under the first tag; the FLIP uses only
         * the second weights. Read the previous (SPAD) result as A. */
        rig.preload(spad(16), 2, 2, spad(48), 2, 1);
        rig.preload(spad(32), 2, 2, acc(0), 2, 1);
        rig.compute(true, spad(0), 2, 1);
        rig.mvout(0x3000, spad(48), 2, 1);
        rig.config_st(8);
        rig.mvout(0x4000, acc(0, false, true), 2, 1);
        rig.run_clean();
        CHECK(load(rig.host, 0x3000, 2, 1, 2, 1) == Matrix({{0, 0}}));
        CHECK(load(rig.host, 0x4000, 8, 1, 2, 4) == Matrix({{635, -889}}));
    }
}

static void functional_matches_drained_timed_commands()
{
    for (bool ws : {false, true}) {
        auto t = timing(2);
        Rig timed(gemmini_d16(), t, 1 << 16, 1000);
        t.functional = true;
        Rig fast(gemmini_d16(), t, 1 << 16, 1000);
        for (Rig *r : {&timed, &fast}) {
            auto drain = [&] { r->host.run(); };
            store(r->host, 0x1000, 16, random_matrix(16, 16, 31, -40, 40), 1);
            store(r->host, 0x2000, 16, random_matrix(16, 16, 32, -8, 8), 1);
            select_event(*r, 0, 4, true);
            select_event(*r, 1, 5, true);
            drain();
            r->cmd(0, FP32_ONE << 32 | 1u << 16 | uint64_t(ws) << 2, 1ull << 48 | 2);
            drain();
            r->cmd(0, 0x3f000000ull << 32 | 1u << 8 | 1, 16); // scale MVIN by 0.5
            drain();
            r->mvin(0x1000, spad(0), 16, 16);
            drain();
            r->mvin(0x2000, spad(16), 16, 16);
            drain();
            r->preload(ws ? spad(16) : GARBAGE, ws ? 16 : 0, ws ? 16 : 0, acc(0), 16, 16);
            drain();
            r->compute(true, spad(0), 16, 16, ws ? GARBAGE : spad(16), ws ? 0 : 16, ws ? 0 : 16);
            drain();
            r->config_st(16, 1, 0x3f000000u);
            drain();
            r->mvout(0x3000, acc(0), 16, 16);
            drain();
            r->cmd(0, 2ull << 56 | 2ull << 48 | 1ull << 40 | 1ull << 32 |
                      1ull << 24 | 2u << 6 | 1u << 4 | 6, FP32_ONE << 32 | 16);
            drain();
            r->mvout(0x4000, acc(0), 16, 0);
            drain();
            r->run_clean();
            r->mvin(0x1000, GARBAGE, 16, 1);
            drain();
            r->mvin(0xfff8, spad(0), 16, 1); // first packet OK, second packet DMA error
            drain();
            r->mvout(0x10000, acc(0), 16, 0);
            drain();
            counter_cmd(*r, 0);
            counter_cmd(*r, 1u << 4);
            drain();
            CHECK(r->device.quiescent());
            CHECK(r->host.faults.size() == 3);
            CHECK(r->host.responses.size() == 4);
        }
        CHECK(fast.host.read_bytes(0, 1 << 16) == timed.host.read_bytes(0, 1 << 16));
        const auto &f = fast.device.local_memory(), &s = timed.device.local_memory();
        int64_t a[16], b[16];
        for (uint64_t i = 0; i < f.spad_rows(); ++i) {
            f.read_spad(i, a);
            s.read_spad(i, b);
            CHECK(std::equal(a, a + 16, b));
        }
        for (uint64_t i = 0; i < f.acc_rows(); ++i) {
            f.read_acc(i, a);
            s.read_acc(i, b);
            CHECK(std::equal(a, a + 16, b));
        }
        for (unsigned i = 0; i < 3; ++i) {
            CHECK(fast.host.faults[i].command_id == timed.host.faults[i].command_id);
            CHECK(fast.host.faults[i].reason == timed.host.faults[i].reason);
        }
        for (unsigned i = 0; i < 4; ++i) {
            CHECK(fast.host.responses[i].command_id == timed.host.responses[i].command_id);
            CHECK(fast.host.responses[i].value == timed.host.responses[i].value);
        }
    }
}

static void functional_preserves_loop_ws_dma_alias_order()
{
    for (bool functional : {false, true}) {
        auto t = timing(32);
        t.functional = functional;
        Rig rig(gemmini_d16(), t, 1 << 16, 1000);
        store(rig.host, 0x1000, 16, Matrix(16, {1}), 1);
        store(rig.host, 0x1100, 16, {{2}}, 1);
        store(rig.host, 0x2000, 16, Matrix(16, {3}), 1);
        store(rig.host, 0x2100, 16, Matrix(16, {9}), 1);
        rig.config_st(16);
        rig.config_ex();
        rig.config_ld(0, 16, 16, true);
        rig.config_ld(1, 16, 16, true);
        rig.run_clean();
        rig.cmd(9, 15u << 16 | 15, 1u << 16 | 2);
        rig.cmd(10, 0x1000, 0x2000);
        rig.cmd(11, 0, 0x2100); // C[0] aliases B[1], not its local ACC rows
        rig.cmd(12, 16, 16);
        rig.cmd(13, 0, 16);
        rig.cmd(8, 0, 4);
        rig.run_clean();
        CHECK(rig.host.read_bytes(0x2100, 1)[0] == 4);
        CHECK(rig.host.read_bytes(0x2200, 1)[0] == 11);
    }
}

int main()
{
    functional_matches_drained_timed_commands();
    functional_preserves_loop_ws_dma_alias_order();
    loop_ws_resadd_matches_oracle();
    mvout_pools_converted_lanes();
    convolution_matches_oracle(ConvCase::Pooled);
    depthwise_channel_slices_match_oracle();
    convolution_matches_oracle(ConvCase::Dilated);
    convolution_matches_oracle(ConvCase::Downsample);
    os_padded_chain();
    os_spatial_width();
    os_transposer_conflict();
    ws_acc_operands();
    ws_stay_and_spad();
    transposed_operands_match_oracle();
    counters_respond_and_snapshot();
    counters_count_internal_events();
    bounded_stream_timelines();
    nondefault_dma_geometry_and_tracker();
    wide_dma_counters();
    gemmini_counter_replay();
    convolution_matches_oracle();
    convolution_captured_strides_match_oracle();
    convolution_captured_pixel_packing_matches_oracle();
    convolution_captured_baremetal_matches_oracle();
    convolution_unsupported_flags_fault();
    convolution_training_flags_are_ignored();
    convolution_spatial_tiles_and_partitions();
    convolution_channel_slices_accumulate();
    round_trip_and_timing();
    multi_block_mvin();
    mvin_scale_rounds_and_routes_by_input_width();
    accumulator_paths();
    gemm_single_tile();
    fixed_dataflow_ignores_config_ex();
    gemm_multi_k();
    gemm_weight_reuse();
    gemm_sub_dim();
    faults_do_not_stop_the_model();
    wide_precision_wraps();
    dma_range_wrap_faults();
    block_stride_narrowed();
    acc_scale_rounds_half_even();
    mvout_baseline_activations_only_scale_and_clip();
    loop_ws_igelu_uses_baseline_store();
    store_queue_backpressure();
    parallel_matches_serial();
    loop_ws_matches_oracle();
    ex_pipeline_timing();
    mesh_vs_spad_write_port();
    compute_adds_partial_bias();
    trace_lifecycle_and_dma();
    std::cout << "NPU_GEMMINI_PASS\n";
    return 0;
}
