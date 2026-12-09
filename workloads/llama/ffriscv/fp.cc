#include <libriscv/machine.hpp>
#include <type_traits>
#define THREAD_LOCAL thread_local
#include "softfloat.h"
#undef THREAD_LOCAL

namespace {
using Regs = riscv::Registers<riscv::RISCV64>;

[[noreturn]] void illegal(uint32_t word)
{
    throw riscv::MachineException(riscv::ILLEGAL_OPERATION, "invalid RV64 F/D instruction", word);
}

template <typename F, typename U>
struct Format {
    static constexpr U sign = U{1} << (sizeof(U) * 8 - 1);
    static F read(Regs &r, unsigned n)
    {
        const auto bits = uint64_t(r.getfl(n).i64);
        if constexpr (sizeof(U) == 4)
            if (bits >> 32 != UINT32_MAX)
                return {0x7fc00000};
        return {U(bits)};
    }
    static void write(Regs &r, unsigned n, F f)
    {
        if constexpr (sizeof(U) == 4)
            r.getfl(n).load_u64(0xffffffff00000000ull | f.v);
        else
            r.getfl(n).load_u64(f.v);
    }
};

using S = Format<float32_t, uint32_t>;
using D = Format<float64_t, uint64_t>;

// Select SoftFloat functions by format, without converting through host FP.
#define SF(op) ([] { if constexpr (single) return f32_##op; else return f64_##op; }())
#define TOFP(kind) ([] { if constexpr (single) return kind##_to_f32; else return kind##_to_f64; }())

template <bool single>
void execute(Regs &r, uint32_t word, bool fused)
{
    using F = std::conditional_t<single, S, D>;
    const unsigned rd = word >> 7 & 31, rs1 = word >> 15 & 31, rs2 = word >> 20 & 31;
    const unsigned fn = word >> 27, rm = word >> 12 & 7;
    auto a = F::read(r, rs1);
    auto b = F::read(r, rs2);
    auto put = [&](auto value) { F::write(r, rd, value); };
    auto put_x = [&](uint64_t value) { if (rd) r.get(rd) = value; };
    auto rounding = [&] {
        const unsigned mode = rm == 7 ? r.fcsr().frm : rm;
        if (mode > softfloat_round_near_maxMag)
            illegal(word);
        softfloat_roundingMode = mode;
        return mode;
    };
    softfloat_exceptionFlags = 0;
    if (fused) {
        rounding();
        auto c = F::read(r, fn);
        if (word & 8)
            a.v ^= F::sign;
        if (word & 4)
            c.v ^= F::sign;
        put(SF(mulAdd)(a, b, c));
    } else {
        const auto sign_extend_word = [](uint32_t v) { return uint64_t(int64_t(int32_t(v))); };
        switch (fn) {
        case 0: rounding(); put(SF(add)(a, b)); break;
        case 1: rounding(); put(SF(sub)(a, b)); break;
        case 2: rounding(); put(SF(mul)(a, b)); break;
        case 3: rounding(); put(SF(div)(a, b)); break;
        case 4: // FSGNJ{,N,X}: preserve payload, but check both source boxes.
            if (rm > 2) illegal(word);
            a.v = (a.v & ~F::sign) | ((rm == 0 ? b.v : rm == 1 ? ~b.v : a.v ^ b.v) & F::sign);
            put(a);
            break;
        case 5:
            if (rm > 1) illegal(word);
            put(rm ? SF(max)(a, b) : SF(min)(a, b));
            break;
        case 8:
            if (rs2 != unsigned(single)) illegal(word);
            rounding();
            if constexpr (single)
                put(f64_to_f32(D::read(r, rs1)));
            else
                put(f32_to_f64(S::read(r, rs1)));
            break;
        case 11:
            if (rs2) illegal(word);
            rounding(); put(SF(sqrt)(a)); break;
        case 20:
            switch (rm) {
            case 0: put_x(SF(le)(a, b)); break;
            case 1: put_x(SF(lt)(a, b)); break;
            case 2: put_x(SF(eq)(a, b)); break;
            default: illegal(word);
            }
            break;
        case 24: {
            const auto mode = rounding();
            switch (rs2) {
            case 0: put_x(sign_extend_word(SF(to_i32)(a, mode, true))); break;
            case 1: put_x(sign_extend_word(SF(to_ui32)(a, mode, true))); break;
            case 2: put_x(SF(to_i64)(a, mode, true)); break;
            case 3: put_x(SF(to_ui64)(a, mode, true)); break;
            default: illegal(word);
            }
            break;
        }
        case 26: {
            const auto x = r.get(rs1);
            rounding();
            switch (rs2) {
            case 0: put(TOFP(i32)(int32_t(x))); break;
            case 1: put(TOFP(ui32)(uint32_t(x))); break;
            case 2: put(TOFP(i64)(int64_t(x))); break;
            case 3: put(TOFP(ui64)(x)); break;
            default: illegal(word);
            }
            break;
        }
        case 28: // FMV.X.{W,D} is a raw transfer, unlike FCLASS.
            if (rs2 || rm > 1) illegal(word);
            if (rm)
                put_x(SF(classify)(a));
            else if constexpr (single)
                put_x(sign_extend_word(r.getfl(rs1).i64));
            else
                put_x(r.getfl(rs1).i64);
            break;
        case 30: // FMV.{W,D}.X is also a raw transfer.
            if (rs2 || rm) illegal(word);
            using Bits = decltype(a.v);
            put(decltype(a){Bits(r.get(rs1))});
            break;
        default: illegal(word);
        }
    }
    // SoftFloat's five exception bits use the RISC-V positions.
    r.fcsr().fflags |= softfloat_exceptionFlags;
}
#undef SF
#undef TOFP
}

bool ffr_exec_fp(riscv::Registers<riscv::RISCV64> &r, uint32_t word)
{
    const auto op = word & 0x7f;
    const bool fused = op == 0x43 || op == 0x47 || op == 0x4b || op == 0x4f;
    if (op != 0x53 && !fused)
        return false;
    const auto fmt = word >> 25 & 3;
    if (fmt == 0)
        execute<true>(r, word, fused);
    else if (fmt == 1)
        execute<false>(r, word, fused);
    else
        illegal(word);
    return true;
}
