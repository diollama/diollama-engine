/*
 * LocalMemory.cc - SPAD/ACC storage and the generic bit-packing codec.
 */
#include "npu/LocalMemory.h"
#include "npu/FloatFormat.h"

#include <algorithm>
#include <stdexcept>

namespace diollama::npu
{

/* ---- signed integers of an arbitrary width ------------------------------ */

int64_t signed_min(uint32_t bits) noexcept
{
    return bits >= 64 ? INT64_MIN : -(int64_t{1} << (bits - 1));
}

int64_t signed_max(uint32_t bits) noexcept
{
    return bits >= 64 ? INT64_MAX : (int64_t{1} << (bits - 1)) - 1;
}

bool fits_signed(int64_t value, uint32_t bits) noexcept
{
    return value >= signed_min(bits) && value <= signed_max(bits);
}

/* Unsigned arithmetic keeps the shift and the wrap well defined in C++. */
int64_t wrap_signed(int64_t value, uint32_t bits) noexcept
{
    if (bits >= 64)
        return value;

    const uint64_t mask = (uint64_t{1} << bits) - 1;
    const uint64_t sign = uint64_t{1} << (bits - 1);
    const uint64_t low  = static_cast<uint64_t>(value) & mask;

    return static_cast<int64_t>((low ^ sign) - sign);
}

int64_t saturate_signed(int64_t value, uint32_t bits) noexcept
{
    return std::clamp(value, signed_min(bits), signed_max(bits));
}

/* ---- row codec ---------------------------------------------------------- */

std::size_t packed_bytes(std::size_t count, uint32_t bits) noexcept
{
    return (count * bits + 7) / 8;
}

/*
 * The codec walks each element's bit range one byte-sized piece at a time:
 * a piece starts at bit @shift of byte @byte and is @take bits long.
 */
void pack_elements(uint8_t *row, const int64_t *values, std::size_t count,
                   uint32_t bits)
{
    for (std::size_t i = 0; i < count; ++i) {
        const uint64_t raw = static_cast<uint64_t>(values[i]);
        uint64_t       pos = uint64_t(i) * bits;

        for (uint32_t done = 0; done < bits; ) {
            const uint64_t byte  = pos / 8;
            const uint32_t shift = pos % 8;
            const uint32_t take  = std::min<uint32_t>(bits - done, 8 - shift);
            const auto     mask  = static_cast<uint8_t>(((1u << take) - 1) << shift);
            const auto     piece = static_cast<uint8_t>((raw >> done) << shift);

            row[byte] = static_cast<uint8_t>((row[byte] & ~mask) | (piece & mask));
            done += take;
            pos  += take;
        }
    }
}

void unpack_elements(const uint8_t *row, int64_t *out, std::size_t count,
                     uint32_t bits, bool is_signed)
{
    for (std::size_t i = 0; i < count; ++i) {
        uint64_t raw = 0;
        uint64_t pos = uint64_t(i) * bits;

        for (uint32_t done = 0; done < bits; ) {
            const uint64_t byte  = pos / 8;
            const uint32_t shift = pos % 8;
            const uint32_t take  = std::min<uint32_t>(bits - done, 8 - shift);
            const uint64_t piece = (row[byte] >> shift) & ((1u << take) - 1);

            raw  |= piece << done;
            done += take;
            pos  += take;
        }
        out[i] = is_signed ? wrap_signed(static_cast<int64_t>(raw), bits)
                           : static_cast<int64_t>(raw);
    }
}

/* ---- storage -------------------------------------------------------------- */

LocalMemory::LocalMemory(const NpuConfig &config, AccumulatePolicy policy)
    : precision_(config.is_float() ? config.accumulator : Precision::Int8),
      dim_(config.dim),
      input_bits_(config.input_bits),
      acc_bits_(config.accumulator_bits),
      spad_rows_(config.spad_rows()),
      acc_rows_(config.acc_rows),
      spad_row_bytes_(config.spad_row_bytes()),
      policy_(policy)
{
    config.validate();
    spad_.assign(spad_rows_ * spad_row_bytes_, 0);
    acc_.assign(acc_rows_ * dim_, 0);
}

void LocalMemory::check_row(uint64_t row, uint64_t rows) const
{
    if (row >= rows)
        throw std::out_of_range("LocalMemory row out of range");
}

void LocalMemory::check_count(uint32_t count) const
{
    if (count > dim_)
        throw std::out_of_range("LocalMemory column count exceeds DIM");
}

bool LocalMemory::fits_element(int64_t value, uint32_t bits) const noexcept
{
    if (precision_ == Precision::Int8)
        return fits_signed(value, bits);
    return value >= 0 && value < (int64_t{1} << bits);
}

void LocalMemory::read_spad(uint64_t row, int64_t *out, bool count) const
{
    check_row(row, spad_rows_);
    accesses_.spad_reads += count;
    unpack_elements(&spad_[row * spad_row_bytes_], out, dim_, input_bits_,
                    precision_ == Precision::Int8);
    if (count && paths_.spad_read)
        paths_.spad_read(row, out, dim_);
}

void LocalMemory::write_spad(uint64_t row, const int64_t *values, uint32_t count, bool port)
{
    check_row(row, spad_rows_);
    check_count(count);
    std::vector<int64_t> passed;
    if (port && paths_.spad_write) {
        passed.assign(values, values + count);
        enter_spad(row, passed.data(), count);
        values = passed.data();
    }
    for (uint32_t i = 0; i < count; ++i)
        if (!fits_element(values[i], input_bits_))
            throw std::logic_error("SPAD value exceeds input width");

    pack_elements(&spad_[row * spad_row_bytes_], values, count, input_bits_);
    ++accesses_.spad_writes;
}

void LocalMemory::read_acc(uint64_t row, int64_t *out, bool count) const
{
    check_row(row, acc_rows_);
    accesses_.acc_reads += count;
    std::copy_n(&acc_[row * dim_], dim_, out);
    if (count && paths_.acc_read)
        paths_.acc_read(row, out, dim_);
}

void LocalMemory::write_acc(uint64_t row, const int64_t *values, uint32_t count,
                            bool accumulate)
{
    check_row(row, acc_rows_);
    check_count(count);
    accesses_.acc_reads += accumulate;
    ++accesses_.acc_writes;

    int64_t *stored = &acc_[row * dim_];
    const auto keep = [&] {
        if (paths_.acc_write)
            paths_.acc_write(row, stored, count);
        if (!std::all_of(stored, stored + count, [this](int64_t v) { return fits_element(v, acc_bits_); }))
            throw std::logic_error("ACC value exceeds accumulator width");
    };
    if (accumulate && accumulate_) {
        accumulate_(stored, values, count);
        return keep();
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!fits_element(values[i], acc_bits_))
            throw std::logic_error("ACC value exceeds accumulator width");
        if (!accumulate) {
            stored[i] = values[i];
            continue;
        }
        if (precision_.is_float()) {
            stored[i] = add(precision_, static_cast<uint32_t>(stored[i]),
                            static_cast<uint32_t>(values[i]));
            continue;
        }

        /* Both operands fit acc_bits_ <= 64; add without host overflow. */
        int64_t sum;
        if (__builtin_add_overflow(stored[i], values[i], &sum))
            sum = values[i] < 0 ? INT64_MIN : INT64_MAX;   /* only at 64 bits */

        stored[i] = policy_ == AccumulatePolicy::Wrap
                        ? wrap_signed(static_cast<int64_t>(static_cast<uint64_t>(stored[i]) +
                                                           static_cast<uint64_t>(values[i])),
                                      acc_bits_)
                        : saturate_signed(sum, acc_bits_);
    }
    if (paths_.acc_write)
        keep();
}

} /* namespace diollama::npu */
