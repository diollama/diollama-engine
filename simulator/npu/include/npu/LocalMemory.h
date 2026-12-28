/*
 * LocalMemory.h - scratchpad (SPAD) and accumulator (ACC) storage.
 *
 * Sizes come only from a validated NpuConfig; nothing is fixed in source.
 *
 * int64_t carries signed integers in integer modes. In floating-point modes
 * it carries unsigned raw bits: the input type in SPAD and the accumulator's in ACC.
 *
 *   SPAD  bit-packed rows: element i of a row occupies bits
 *         [i*input_bits, (i+1)*input_bits), little-endian within the row.
 *         8-bit inputs give a plain byte array; 4-bit inputs give exactly
 *         the PoTAL W4 packing ABI 1 (even column low nibble, odd column
 *         high nibble, two's complement). Any width 1..32 works the same way.
 *   ACC   one value per element, always kept within accumulator_bits.
 *
 * FP accumulation uses FP32 addition. Integer overflow follows the policy:
 * Gemmini wraps (Chisel SInt +), PoTAL saturates (Sat32).
 *
 * Row indices and value ranges are checked: a violation means the caller
 * (a Device) decoded or computed something wrong, so it throws.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "npu/NpuConfig.h"

namespace diollama::npu
{

/* ---- signed integers of an arbitrary width (1..64 bits) --------------- */

/* Smallest / largest value representable in @bits two's-complement bits. */
int64_t signed_min(uint32_t bits) noexcept;
int64_t signed_max(uint32_t bits) noexcept;

/* True if @value is representable in @bits bits. */
bool fits_signed(int64_t value, uint32_t bits) noexcept;

/* Keep the low @bits bits of @value and sign-extend them (hardware wrap). */
int64_t wrap_signed(int64_t value, uint32_t bits) noexcept;

/* Clamp @value to the @bits range (hardware saturation). */
int64_t saturate_signed(int64_t value, uint32_t bits) noexcept;

/* ---- row codec ---------------------------------------------------------- */

/* Bytes needed for @count elements of @bits bits each. */
std::size_t packed_bytes(std::size_t count, uint32_t bits) noexcept;

/* Store @values[0..count) into @row; bytes outside those bits are kept. */
void pack_elements(uint8_t *row, const int64_t *values, std::size_t count,
                   uint32_t bits);

/* Read @count elements, sign-extending only when @is_signed is true. */
void unpack_elements(const uint8_t *row, int64_t *out, std::size_t count,
                     uint32_t bits, bool is_signed = true);

/* ---- storage -------------------------------------------------------------- */

enum class AccumulatePolicy : uint8_t
{
    Wrap,     /* Gemmini: keep the low accumulator_bits bits */
    Saturate, /* PoTAL:   clamp to the accumulator_bits range */
};

class LocalMemory
{
public:
    LocalMemory(const NpuConfig &config, AccumulatePolicy policy);

    uint32_t dim() const noexcept { return dim_; }
    uint64_t spad_rows() const noexcept { return spad_rows_; }
    uint64_t acc_rows() const noexcept { return acc_rows_; }
    uint32_t input_bits() const noexcept { return input_bits_; }
    uint32_t accumulator_bits() const noexcept { return acc_bits_; }

    /*
     * Row accesses since construction, one per read_* / write_* call with
     * @count set (an accumulating ACC write is one read and one write).
     * Observation only: the model never reads them. @count = false keeps
     * model-only accesses (no hardware counterpart) out of the totals.
     */
    struct Accesses
    {
        uint64_t spad_reads  = 0;
        uint64_t spad_writes = 0;
        uint64_t acc_reads   = 0;
        uint64_t acc_writes  = 0;
    };
    const Accesses &accesses() const noexcept { return accesses_; }

    /* The cells alone: no port is used, nothing is counted, and the row passes nothing. */
    static constexpr int Cells = -1;

    /* Read all dim() elements of SPAD @row into @out, for @user of the bank. */
    void read_spad(uint64_t row, int64_t *out, int user = 0) const;

    /* Write columns [0, @count) of SPAD @row; other columns keep their value. @port = false:
     * what is new in it has passed the write path already. */
    void write_spad(uint64_t row, const int64_t *values, uint32_t count, bool port = true);

    /* Read all dim() elements of ACC @row into @out, for @user of the bank. */
    void read_acc(uint64_t row, int64_t *out, int user = 0) const;

    /*
     * Write columns [0, @count) of ACC @row. With @accumulate, each value is
     * added in FP32 or under the integer policy; otherwise it overwrites.
     */
    void write_acc(uint64_t row, const int64_t *values, uint32_t count,
                   bool accumulate);

    /* What rows pass between the ports and the cells. Model-only accesses pass nothing. */
    using Path = std::function<void(uint64_t row, int64_t *values, uint32_t count, int user)>;
    /* What the cells of ACC @row keep, in place of @values; false where it is what the base keeps. */
    using Keep = std::function<bool(uint64_t row, int64_t *values, const int64_t *stored, uint32_t count, bool accumulate)>;
    struct Paths
    {
        Path spad_read, spad_write, acc_read;
        Keep acc_write;
        uint32_t acc_bits = 0;   /* ACC cells of fewer bits than the wires, or 0 */
    };
    void set_paths(Paths paths) { paths_ = std::move(paths); }
    /* Take @values through the write path to SPAD @row, for a caller that merges them into the
     * row that is there and writes it with @port = false. */
    void enter_spad(uint64_t row, int64_t *values, uint32_t count) const
    {
        if (paths_.spad_write)
            paths_.spad_write(row, values, count, 0);
    }

private:
    void check_row(uint64_t row, uint64_t rows) const;
    void check_count(uint32_t count) const;
    bool fits_element(int64_t value, uint32_t bits) const noexcept;

    Precision            precision_;
    uint32_t             dim_;
    uint32_t             input_bits_;
    uint32_t             acc_bits_;
    uint64_t             spad_rows_;
    uint64_t             acc_rows_;
    std::size_t          spad_row_bytes_;
    AccumulatePolicy     policy_;
    Paths                paths_;
    std::vector<uint8_t> spad_;   /* spad_rows_ * spad_row_bytes_ bytes */
    std::vector<int64_t> acc_;    /* acc_rows_ * dim_ values            */
    std::vector<int64_t> kept_;   /* a row on its way into acc_         */
    mutable Accesses     accesses_;
};

} /* namespace diollama::npu */
