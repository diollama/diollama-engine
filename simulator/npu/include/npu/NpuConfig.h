#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "npu/IsaRevision.h"

namespace diollama::npu
{
    // Gemmini Configs.scala `dataflow`. Both keeps a dataflow register that
    // CONFIG_EX sets; a fixed dataflow ignores the CONFIG_EX bit
    // (ExecuteController.scala:77,559).
    enum class Dataflow : uint8_t { Both, WeightStationary, OutputStationary };

    // Gemmini's element type: SInt, whose bits are a width of the geometry, or
    // Float(expWidth, sigWidth), the leading one counted in sigWidth.
    struct Precision
    {
        uint8_t exponent = 0, significand = 0;

        static const Precision Int8, Fp32, Fp16, Bf16;

        constexpr bool is_float() const { return exponent != 0; }
        constexpr uint32_t bits() const { return uint32_t(exponent) + significand; }
        // What fits the arithmetic of FloatFormat.cc: sums and products exact but for one rounding.
        constexpr bool supported() const
        {
            return exponent >= 2 && exponent <= 8 && significand >= 2 && significand <= 24;
        }
        constexpr bool operator==(const Precision &other) const
        {
            return exponent == other.exponent && significand == other.significand;
        }
        constexpr bool operator!=(const Precision &other) const { return !(*this == other); }
    };
    inline constexpr Precision Precision::Int8{};
    inline constexpr Precision Precision::Fp32{8, 24};
    inline constexpr Precision Precision::Fp16{5, 11};
    inline constexpr Precision Precision::Bf16{8, 8};

    struct PoTALMetadataConfig
    {
        uint32_t scale_entries_per_column = 0;
        uint32_t index_entries_per_buffer = 0;
        bool index_queue_enabled = false;
    };

    // All hardware values are supplied by the caller (YAML or gem5 adapter).
    // Zero/Unspecified means missing, not a hardware default. Bit widths are
    // free options; SPAD rows are bit-packed (element i at bit i*input_bits),
    // which equals byte arrays for 8-bit and PoTAL W4 packing ABI 1 for 4-bit.
    // validate() checks structure only; RTL provenance and arithmetic/timing
    // support belong to the Device and experiment records.
    struct NpuConfig
    {
        static constexpr uint32_t min_banks = 2;
        // 32-bit local address: 6 metadata bits + 1 garbage bit.
        static constexpr uint64_t max_local_rows = 1ULL << 25;

        IsaRevision isa_revision = IsaRevision::Unspecified;
        uint32_t input_bits = 0, array_output_bits = 0, accumulator_bits = 0;
        uint32_t dim = 0;
        uint32_t spad_banks = 0, spad_bank_rows = 0;
        uint32_t acc_banks = 0, acc_rows = 0; // acc_rows = TOTAL
        uint32_t dma_max_bytes = 0, dma_bus_bits = 0;
        Dataflow dataflow = Dataflow::Both;
        // inputType, and with a float spatialArrayOutputType, as the inputs where it is left out, and accType.
        Precision precision = Precision::Int8, array_output = Precision::Int8, accumulator = Precision::Fp32;
        std::optional<PoTALMetadataConfig> potal;

        Precision output_type() const
        {
            return array_output.is_float() ? array_output : precision;
        }

        bool is_float() const
        {
            return precision.is_float();
        }

        uint32_t element_bytes() const
        {
            return input_bits / 8;
        }

        Architecture architecture() const
        {
            return architecture_of(isa_revision);
        }

        uint64_t spad_rows() const noexcept
        {
            return uint64_t(spad_banks) * spad_bank_rows;
        }

        uint32_t acc_bank_rows() const noexcept
        {
            return acc_banks ? acc_rows / acc_banks : 0;
        }

        uint64_t spad_row_bytes() const noexcept
        {
            return (uint64_t(dim) * input_bits + 7) / 8;
        }

        uint64_t acc_row_bytes() const noexcept
        {
            return (uint64_t(dim) * accumulator_bits + 7) / 8;
        }

        uint64_t spad_capacity_bytes() const noexcept
        {
            return spad_rows() * spad_row_bytes();
        }

        uint64_t acc_capacity_bytes() const noexcept
        {
            return uint64_t(acc_rows) * acc_row_bytes();
        }

        static bool is_power_of_two(uint64_t value) noexcept
        {
            return value != 0 &&
                   (value & (value - 1)) == 0;
        }

        void validate() const
        {
            const auto arch = architecture();

            if (is_float())
            {
                if (!precision.supported() || !output_type().supported() || !accumulator.supported())
                    throw std::invalid_argument(
                        "A float has 2 to 8 exponent bits and 2 to 24 significand bits");
                if (input_bits != precision.bits() || array_output_bits != output_type().bits() ||
                    accumulator_bits != accumulator.bits())
                    throw std::invalid_argument(
                        "Floating-point precision fixes the element widths");

                if ((precision != accumulator || output_type() != accumulator) &&
                    dataflow != Dataflow::WeightStationary)
                    throw std::invalid_argument(
                        "FP16 and BF16 need the WS dataflow");
            }

            if (input_bits == 0 || input_bits > 32 ||
                array_output_bits == 0 || array_output_bits > 64 ||
                accumulator_bits == 0 || accumulator_bits > 64 ||
                accumulator_bits % 8 != 0 ||
                array_output_bits > accumulator_bits)
            {
                throw std::invalid_argument(
                    "Invalid integer precision geometry");
            }

            if (dim < 2 ||
                dim > 65535 ||
                !is_power_of_two(dim))
            {
                throw std::invalid_argument(
                    "Invalid array dimension");
            }

            if ((uint64_t(dim) * input_bits) % 8 != 0)
            {
                throw std::invalid_argument(
                    "Packed SPAD row must be whole bytes");
            }

            if (spad_banks < min_banks ||
                !is_power_of_two(spad_banks) ||
                !is_power_of_two(spad_bank_rows))
            {
                throw std::invalid_argument(
                    "Invalid scratchpad geometry");
            }

            if (acc_banks < min_banks ||
                !is_power_of_two(acc_banks) ||
                !is_power_of_two(acc_rows) ||
                acc_rows % acc_banks != 0 ||
                !is_power_of_two(acc_bank_rows()))
            {
                throw std::invalid_argument(
                    "Invalid accumulator geometry");
            }

            if (spad_bank_rows < dim ||
                acc_bank_rows() < dim)
            {
                throw std::invalid_argument(
                    "Bank cannot hold a full tile");
            }

            if (spad_rows() > max_local_rows ||
                acc_rows > max_local_rows)
            {
                throw std::invalid_argument(
                    "Local address width overflow");
            }

            if (!is_power_of_two(dma_max_bytes) ||
                dma_bus_bits == 0 ||
                dma_bus_bits % 8 != 0 ||
                !is_power_of_two(dma_bus_bits / 8) ||
                dma_max_bytes < dma_bus_bits / 8)
            {
                throw std::invalid_argument(
                    "Invalid DMA geometry");
            }

            if (arch == Architecture::PoTAL)
            {
                if (!potal ||
                    potal->scale_entries_per_column == 0 ||
                    potal->index_entries_per_buffer == 0)
                {
                    throw std::invalid_argument(
                        "Missing PoTAL metadata geometry");
                }
            }
            else if (potal)
            {
                throw std::invalid_argument(
                    "PoTAL metadata on Gemmini configuration");
            }
        }

        void validate_gemmini() const;
    };

} // namespace diollama::npu
