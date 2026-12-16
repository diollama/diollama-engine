/*
 * npu_local_memory_smoke.cc - SPAD/ACC storage and the bit-packing codec.
 *
 * Byte patterns are worked out by hand from the layout in LocalMemory.h,
 * including the PoTAL W4 packing ABI 1 nibble order.
 */
#include "npu/LocalMemory.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace diollama::npu;

[[noreturn]] static void fail(int line, const char *expr)
{
    std::cerr << "FAIL line " << line << ": " << expr << "\n";
    std::exit(1);
}

#define CHECK(cond) \
    do { if (!(cond)) fail(__LINE__, #cond); } while (0)

template <class F>
static bool throws(F &&f)
{
    try {
        f();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

static NpuConfig geometry(IsaRevision revision, uint32_t input_bits, uint32_t dim,
                          uint32_t spad_bank_rows, uint32_t acc_rows)
{
    NpuConfig c;
    c.isa_revision      = revision;
    c.input_bits        = input_bits;
    c.array_output_bits = 20;
    c.accumulator_bits  = 32;
    c.dim               = dim;
    c.spad_banks        = 4;
    c.spad_bank_rows    = spad_bank_rows;
    c.acc_banks         = 2;
    c.acc_rows          = acc_rows;
    c.dma_max_bytes     = 64;
    c.dma_bus_bits      = 128;
    if (revision == IsaRevision::PoTALAisaV1)
        c.potal = PoTALMetadataConfig{256, 64, false};
    return c;
}

static void widths()
{
    CHECK(signed_min(4) == -8 && signed_max(4) == 7);
    CHECK(signed_min(32) == INT32_MIN && signed_max(32) == INT32_MAX);
    CHECK(wrap_signed(8, 4) == -8 && wrap_signed(-9, 4) == 7);
    CHECK(wrap_signed(int64_t{INT32_MAX} + 1, 32) == INT32_MIN);
    CHECK(saturate_signed(300, 8) == 127 && saturate_signed(-200, 8) == -128);
    CHECK(saturate_signed(100, 8) == 100);
    CHECK(fits_signed(-8, 4) && !fits_signed(8, 4));
}

static void codec()
{
    /* INT8: plain bytes. */
    const int64_t i8[] = {-128, 127, -1};
    uint8_t       b8[3] = {};
    pack_elements(b8, i8, 3, 8);
    CHECK(b8[0] == 0x80 && b8[1] == 0x7f && b8[2] == 0xff);

    /* INT4 (W4 ABI 1): column 0 low nibble, column 1 high nibble. */
    const int64_t i4[] = {-8, 7, 1};
    uint8_t       b4[2] = {};
    pack_elements(b4, i4, 3, 4);
    CHECK(b4[0] == 0x78 && b4[1] == 0x01);   /* odd tail: high nibble stays 0 */

    /* 3-bit values straddle a byte: 100 | 011 | 111 -> 0xdc, 0x01. */
    const int64_t i3[] = {-4, 3, -1};
    uint8_t       b3[2] = {};
    pack_elements(b3, i3, 3, 3);
    CHECK(b3[0] == 0xdc && b3[1] == 0x01);

    int64_t back[3] = {};
    unpack_elements(b3, back, 3, 3);
    CHECK(back[0] == -4 && back[1] == 3 && back[2] == -1);

    /* Packing a prefix leaves the following bits untouched. */
    uint8_t keep[2] = {0xff, 0xff};
    const int64_t zero[] = {0};
    pack_elements(keep, zero, 1, 4);
    CHECK(keep[0] == 0xf0 && keep[1] == 0xff);

    CHECK(packed_bytes(32, 4) == 16 && packed_bytes(3, 4) == 2 && packed_bytes(16, 8) == 16);
}

/* Gemmini D16 INT8: row writes, partial columns, bounds. */
static void spad_int8()
{
    LocalMemory mem(geometry(IsaRevision::GemminiAisaV1, 8, 16, 4096, 1024),
                    AccumulatePolicy::Wrap);
    CHECK(mem.spad_rows() == 16384 && mem.acc_rows() == 1024);

    std::vector<int64_t> row(16), out(16);
    for (int i = 0; i < 16; ++i)
        row[i] = i - 8;
    mem.write_spad(16383, row.data(), 16);

    const int64_t head[] = {-1, -2, -3};
    mem.write_spad(16383, head, 3);           /* columns 3..15 unchanged */
    mem.read_spad(16383, out.data());
    CHECK(out[0] == -1 && out[1] == -2 && out[2] == -3);
    CHECK(out[3] == -5 && out[15] == 7);

    CHECK(throws([&] { mem.read_spad(16384, out.data()); }));
    CHECK(throws([&] { mem.write_spad(0, row.data(), 17); }));
    const int64_t too_big[] = {128};
    CHECK(throws([&] { mem.write_spad(0, too_big, 1); }));
}

/* PoTAL D32 INT4: 16-byte packed rows, full signed range. */
static void spad_int4()
{
    LocalMemory mem(geometry(IsaRevision::PoTALAisaV1, 4, 32, 2048, 512),
                    AccumulatePolicy::Saturate);

    std::vector<int64_t> row(32), out(32);
    for (int i = 0; i < 32; ++i)
        row[i] = (i % 16) - 8;                 /* -8..7, twice */
    mem.write_spad(8191, row.data(), 32);
    mem.read_spad(8191, out.data());
    CHECK(out == row);
}

/* ACC overwrite vs accumulate, wrap (Gemmini) vs saturate (PoTAL). */
static void accumulator()
{
    const auto cfg = geometry(IsaRevision::GemminiAisaV1, 8, 16, 4096, 1024);
    LocalMemory wrap(cfg, AccumulatePolicy::Wrap);
    LocalMemory sat(cfg, AccumulatePolicy::Saturate);

    const int64_t max[] = {INT32_MAX, INT32_MIN};
    const int64_t one[] = {1, -1};
    std::vector<int64_t> out(16);

    wrap.write_acc(1023, max, 2, false);
    wrap.write_acc(1023, one, 2, true);
    wrap.read_acc(1023, out.data());
    CHECK(out[0] == INT32_MIN && out[1] == INT32_MAX);    /* wrapped */

    sat.write_acc(0, max, 2, false);
    sat.write_acc(0, one, 2, true);
    sat.read_acc(0, out.data());
    CHECK(out[0] == INT32_MAX && out[1] == INT32_MIN);    /* clamped */

    const int64_t five[] = {5};
    sat.write_acc(0, five, 1, false);                     /* overwrite */
    sat.read_acc(0, out.data());
    CHECK(out[0] == 5 && out[1] == INT32_MIN);

    const int64_t wide[] = {int64_t{INT32_MAX} + 1};
    CHECK(throws([&] { sat.write_acc(0, wide, 1, false); }));
    CHECK(throws([&] { sat.read_acc(1024, out.data()); }));
}

static void fp_elements()
{
    auto cfg = geometry(IsaRevision::GemminiAisaV1, 16, 16, 4096, 1024);
    cfg.precision = Precision::Fp16;
    cfg.array_output_bits = 16;
    cfg.dataflow = Dataflow::WeightStationary;
    LocalMemory mem(cfg, AccumulatePolicy::Wrap);
    std::vector<int64_t> out(cfg.dim);

    const int64_t input[] = {0x8000, 0xffff};
    mem.write_spad(0, input, 2);
    mem.read_spad(0, out.data());
    CHECK(out[0] == 0x8000);
    CHECK(out[1] == 0xffff);

    const int64_t initial[] = {0x3f800001, 0xffffffff};
    const int64_t half_ulp[] = {0x33800000};
    mem.write_acc(0, initial, 2, false);
    mem.write_acc(0, half_ulp, 1, true);
    mem.read_acc(0, out.data());
    CHECK(out[0] == 0x3f800002);   /* tie rounds to even in FP32 */
    CHECK(out[1] == 0xffffffff);

    const int64_t negative = -1, wide16 = 0x10000, wide32 = 0x100000000;
    CHECK(throws([&] { mem.write_spad(0, &negative, 1); }));
    CHECK(throws([&] { mem.write_spad(0, &wide16, 1); }));
    CHECK(throws([&] { mem.write_acc(0, &negative, 1, false); }));
    CHECK(throws([&] { mem.write_acc(0, &wide32, 1, true); }));
}

static void int8_signed_accumulation()
{
    LocalMemory mem(geometry(IsaRevision::GemminiAisaV1, 8, 16, 4096, 1024),
                    AccumulatePolicy::Wrap);
    std::vector<int64_t> out(mem.dim());
    const int64_t input = -128, initial = INT32_MIN;
    mem.write_spad(0, &input, 1);
    mem.read_spad(0, out.data());
    CHECK(out[0] == -128);
    mem.write_acc(0, &initial, 1, false);
    mem.write_acc(0, out.data(), 1, true);
    mem.read_acc(0, out.data());
    CHECK(out[0] == INT32_MAX - 127);
}

int main()
{
    widths();
    codec();
    spad_int8();
    spad_int4();
    accumulator();
    fp_elements();
    int8_signed_accumulation();
    std::cout << "NPU_LOCAL_MEMORY_PASS\n";
    return 0;
}
