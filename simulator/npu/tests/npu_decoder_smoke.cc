/*
 * npu_decoder_smoke.cc - decoder checks against hand-computed values.
 *
 * Expected values come from the RTL bit tables in isa-contract.md, worked
 * out by hand. They are deliberately NOT taken from the llama.cpp encoder:
 * if encoder and decoder shared a mistake, comparing them would still pass.
 * Some inputs are copied from real golden commands, but their expected
 * fields were computed from the tables, not from the golden file.
 */
#include "npu/isa/Decoder.h"

#include <cstdlib>
#include <iostream>

using namespace socmulator::npu;
using namespace socmulator::npu::isa;

[[noreturn]] static void fail(int line, const char *expr)
{
    std::cerr << "FAIL line " << line << ": " << expr << "\n";
    std::exit(1);
}

/* Stop at the first failing check and print its source line. */
#define CHECK(cond) \
    do { if (!(cond)) fail(__LINE__, #cond); } while (0)

/*
 * Build a RoCC instruction word:
 *   31..25  24..20  19..15  14  13   12   11..7  6..0
 *   funct7  rs2     rs1     xd  xs1  xs2  rd     opcode
 * Register numbers 11/12 are arbitrary; the decoder does not use them.
 */
static RawCommand command(uint32_t funct7, bool xd, bool xs1, bool xs2,
                          uint32_t rd, uint32_t opcode = CUSTOM_OPCODE)
{
    RawCommand c;
    c.instruction = funct7 << 25 | 12u << 20 | 11u << 15 |
                    uint32_t(xd) << 14 | uint32_t(xs1) << 13 |
                    uint32_t(xs2) << 12 | rd << 7 | opcode;
    return c;
}

static DecodeStatus status(const RawCommand &c, Architecture arch)
{
    return decode_command(c, arch).status;
}

/* Minimal valid INT8 geometry with the given SPAD/ACC sizes. */
static NpuConfig geometry(IsaRevision revision, uint32_t dim,
                          uint32_t spad_bank_rows, uint32_t acc_rows)
{
    NpuConfig c;
    c.isa_revision      = revision;
    c.input_bits        = 8;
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

/* One accept and one reject case for every row of the framing table. */
static void framing()
{
    const auto G = Architecture::Gemmini;
    const auto P = Architecture::PoTAL;

    /* Base command (MVIN = 2): xd=0, xs1=xs2=1, rd=x0. */
    const auto mvin = decode_command(command(2, false, true, true, 0), G);
    CHECK(mvin.status == DecodeStatus::Ok && mvin.funct == Funct::Mvin);

    /* BadFraming still reports which command it was. */
    const auto bad = decode_command(command(2, true, true, true, 5), G);
    CHECK(bad.status == DecodeStatus::BadFraming && bad.funct == Funct::Mvin);
    CHECK(status(command(2, false, true,  true, 5), G) == DecodeStatus::BadFraming); /* rd != x0 */
    CHECK(status(command(2, false, false, true, 0), G) == DecodeStatus::BadFraming); /* xs1 = 0  */

    /* COUNTER must respond. */
    CHECK(status(command(126, true,  true, true, 5), G) == DecodeStatus::Ok);
    CHECK(status(command(126, false, true, true, 0), G) == DecodeStatus::BadFraming);

    /* Not ours / undefined function numbers. */
    CHECK(status(command(2,   false, true, true, 0, 0x0b), G) == DecodeStatus::NotAccelerator);
    CHECK(status(command(31,  false, true, true, 0), P)       == DecodeStatus::UnknownFunct);
    CHECK(status(command(127, false, true, true, 0), P)       == DecodeStatus::UnknownFunct);

    /* PoTAL extension (SCALE_WRITE = 23): PoTAL only, must respond. */
    CHECK(status(command(23, true,  true, true, 5), G) == DecodeStatus::NotInArchitecture);
    CHECK(status(command(23, true,  true, true, 5), P) == DecodeStatus::Ok);
    CHECK(status(command(23, false, true, true, 0), P) == DecodeStatus::BadFraming);

    /* Index queue (PUSH = 34): also needs rd != x0. */
    CHECK(status(command(34, true, true, true, 0),  P) == DecodeStatus::BadFraming);
    CHECK(status(command(34, true, true, true, 10), P) == DecodeStatus::Ok);

    /* LOOP_WS: xd=1 is only allowed on PoTAL. */
    CHECK(status(command(8, true,  true, true, 3), G) == DecodeStatus::BadFraming);
    CHECK(status(command(8, true,  true, true, 3), P) == DecodeStatus::Ok);
    CHECK(status(command(8, false, true, true, 0), P) == DecodeStatus::Ok);

    /* LOOP_CONV_WS is defined; whether it runs is a Device decision. */
    CHECK(status(command(15, false, true, true, 0), G) == DecodeStatus::Ok);
}

/* Gemmini D16: M = 14, SPAD 4 x 4096 rows, ACC 2 x 512 rows. */
static void local_address_d16()
{
    const auto layout = LocalAddressLayout::from(
        geometry(IsaRevision::GemminiAisaV1, 16, 4096, 1024));
    CHECK(layout.data_bits == 14 && layout.spad_row_bits == 14 && layout.acc_row_bits == 10);

    /* Garbage: bits 31/30/29 set, data bits [13:0] all ones, bit 14 set. */
    CHECK( decode_local_address(0xffffffffu, layout).garbage);
    CHECK( decode_local_address(0xe0007fffu, layout).garbage);   /* padding bits 0 */
    CHECK(!decode_local_address(0xa0007fffu, layout).garbage);   /* bit 29 clear   */

    /* Garbage bit (14) clear: a real ACC address, row 0x3fff & 0x3ff = 1023. */
    const auto acc_last = decode_local_address(0xe0003fffu, layout);
    CHECK(!acc_last.garbage && acc_last.is_acc);
    CHECK(acc_last.row == 1023 && acc_last.bank == 1 && acc_last.bank_row == 511);

    /* SPAD bank boundaries: 4096 rows per bank. */
    const auto s4095  = decode_local_address(4095, layout);
    const auto s4096  = decode_local_address(4096, layout);
    const auto s16383 = decode_local_address(16383, layout);
    CHECK(!s4095.is_acc && s4095.bank == 0 && s4095.bank_row == 4095);
    CHECK(s4096.bank  == 1 && s4096.bank_row  == 0);
    CHECK(s16383.bank == 3 && s16383.bank_row == 4095);

    /* ACC alias: data 0x405 (= 1029) has bit 10 set, which ACC ignores -> row 5. */
    const auto alias = decode_local_address(0x80000405u, layout);
    CHECK(alias.is_acc && !alias.accumulate && alias.data == 0x405 && alias.row == 5);

    /* ACC row 512 is the first row of ACC bank 1. */
    const auto acc_bank1 = decode_local_address(0xc0000200u, layout);
    CHECK(acc_bank1.accumulate && acc_bank1.bank == 1 && acc_bank1.bank_row == 0);

    /* norm_cmd = bits [28:26]. */
    const auto norm = decode_local_address(0x1c000000u, layout);
    CHECK(norm.norm_cmd == 7 && !norm.is_acc && norm.row == 0);

    /* T(address = ACC row 0, cols = 8, rows = 16). */
    const auto operand = decode_matrix_operand(
        uint64_t{16} << 48 | uint64_t{8} << 32 | 0x80000000u, layout);
    CHECK(operand.rows == 16 && operand.cols == 8 && operand.address.is_acc);
}

/* PoTAL D32: M = 13, so the garbage bit moves to bit 13. */
static void local_address_d32()
{
    const auto layout = LocalAddressLayout::from(
        geometry(IsaRevision::PoTALAisaV1, 32, 2048, 512));
    CHECK(layout.data_bits == 13 && layout.acc_row_bits == 9);
    CHECK( decode_local_address(0xe0003fffu, layout).garbage);   /* bit 13 set   */
    CHECK(!decode_local_address(0xe0001fffu, layout).garbage);   /* bit 13 clear */
}

static void fields()
{
    /* CONFIG_EX from golden "single_tile": WS, a_stride 1, scale 1.0f, c_stride 1. */
    CHECK(decode_config_kind(0x3f80000000010004ull) == ConfigKind::Execute);
    const auto ex = decode_config_ex(0x3f80000000010004ull, 0x0001000000000000ull);
    CHECK(ex.weight_stationary && ex.a_stride == 1 && ex.acc_scale_bits == 0x3f800000u);
    CHECK(ex.c_stride == 1 && ex.in_shift == 0 && ex.activation == 0);

    /* CONFIG_ST: a distinct value in every rs1 field. */
    CHECK(decode_config_kind(0x2) == ConfigKind::Store);
    const auto st = decode_config_st(
        2 | 1u << 2 | 2u << 4 | 3u << 6 | 1u << 8 | 2u << 10 | 0x11ull << 24 |
            0x22ull << 32 | 0x33ull << 40 | 0x44ull << 48 | 0x55ull << 56,
        0x3f80000000000040ull);
    CHECK(st.activation == 1 && st.pool_stride == 2 && st.pool_size == 3);
    CHECK(st.upad == 1 && st.lpad == 2 && st.pool_out_dim == 0x11);
    CHECK(st.porows == 0x22 && st.pocols == 0x33 && st.orows == 0x44 && st.ocols == 0x55);
    CHECK(st.dram_stride_bytes == 64 && st.acc_scale_bits == 0x3f800000u);

    /* CONFIG_LD from golden: state 1 (MVIN2), repeats 1, block stride 16. */
    CHECK(decode_config_kind(0x3f80000000100109ull) == ConfigKind::Load);
    const auto ld = decode_config_ld(0x3f80000000100109ull, 16);
    CHECK(ld.state_id == 1 && ld.pixel_repeats == 1 && ld.block_stride == 16);
    CHECK(ld.scale_bits == 0x3f800000u && ld.dram_stride_bytes == 16 && !ld.shrink);
    CHECK(decode_config_ld(0x111, 0).state_id == 2);   /* bits [4:3] = 2: MVIN3 */

    /* CONFIG_NORM: a distinct value per field. */
    const auto norm = decode_config_norm(
        3 | 0x12ull << 8 | 1ull << 16 | 1ull << 18 | 0xdeadbeefull << 32,
        0x1111222233334444ull);
    CHECK(norm.stats_id == 0x12 && norm.act_msb && !norm.set_stats_id_only);
    CHECK(norm.q_const_type && norm.q_const_bits == 0xdeadbeefu);
    CHECK(norm.qb_bits == 0x33334444u && norm.qc_bits == 0x11112222u);

    /* Golden "sub_dim" (I=3, J=5, K=7 on DIM 16): one tile each, pads 13/11/9. */
    const auto bounds = decode_loop_ws_bounds(0x00000009000b000dull, 0x0000000100010001ull);
    CHECK(bounds.i     == 1  && bounds.j     == 1  && bounds.k     == 1);
    CHECK(bounds.pad_i == 13 && bounds.pad_j == 11 && bounds.pad_k == 9);

    /* LOOP_WS from golden: full_c, A and B selectors 1. */
    const auto loop = decode_loop_ws(0x50002, 0);
    CHECK(loop.full_c && !loop.ex_accumulate && !loop.low_d);
    CHECK(loop.b_spad_id == 1 && loop.a_spad_id == 1);
    const auto loop2 = decode_loop_ws(0x701, 0x5);
    CHECK(loop2.ex_accumulate && loop2.activation == 7);
    CHECK(loop2.a_transpose && !loop2.b_transpose && loop2.is_resadd);

    /* COUNTER: flags 0b1011, slot 5, event 42, external. */
    const auto counter = decode_counter(1ull << 31 | 0x2aull << 12 | 5ull << 4 | 0xb);
    CHECK(counter.reset && counter.snapshot_reset && !counter.snapshot_take && counter.configure);
    CHECK(counter.index == 5 && counter.event == 42 && counter.external);

    CHECK(decode_flush_skip(1) && !decode_flush_skip(2));
}

int main()
{
    framing();
    local_address_d16();
    local_address_d32();
    fields();
    std::cout << "NPU_DECODER_PASS\n";
    return 0;
}
