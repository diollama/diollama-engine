#include "Adapter.h"
#include "Rounding.h"
#include "npu/FloatFormat.h"

namespace diollama::npu::gemmini::examples
{
namespace
{
struct Selection
{
    uint32_t row, column, period;

    bool includes(uint32_t i, uint32_t j) const
    {
        return i % period == row && j % period == column;
    }
};

Selection select(Inputs &h, uint32_t dim)
{
    const auto scope = h.has("pe.selection") ? h.text("pe.selection") : "all";
    if (scope != "one" && scope != "repeat" && scope != "all")
        throw std::invalid_argument("pe.selection must be one, repeat or all");
    if ((scope == "all" && (h.has("pe.row") || h.has("pe.column"))) ||
        (scope != "repeat" && h.has("pe.period")))
        throw std::invalid_argument("coordinates or period conflict with pe.selection");
    const int64_t period = scope == "repeat" ? h.integer("pe.period") : scope == "one" ? dim : 1;
    const auto row = scope == "all" ? 0 : h.integer("pe.row");
    const auto col = scope == "all" ? 0 : h.integer("pe.column");
    const auto id = "mesh.pe." + std::to_string(row) + "." + std::to_string(col);
    if (period <= 0 || period > dim || row < 0 || col < 0 || row >= period || col >= period)
        throw hw::ElaborationError({id}, id + ": invalid PE selection or repeat period");
    const auto delay = [&](const char *key) { return h.has(key) ? h.integer(key) : 0; };
    const auto a = delay("pe.aDelay"), b = delay("pe.bDelay"), sum = delay("pe.sumDelay");
    if (a != b || b != sum)
        throw hw::ElaborationError({id}, id + ": A, B and partial must arrive together");
    if (a)
        throw hw::ElaborationError({id}, id + ": extra input registers are not modeled by pe-round");
    return {uint32_t(row), uint32_t(col), uint32_t(period)};
}

// Round the encoded product in the array's arithmetic format. A carry
// enters the exponent; NaNs and infinities must never become finite.
uint32_t rounded(Precision type, uint32_t product, unsigned bits)
{
    const unsigned fraction = type.significand - 1;
    const unsigned top = (1u << type.exponent) - 1;
    const unsigned exponent = (product >> fraction) & top;
    if (exponent == top)
        return product;
    const unsigned step = 1u << bits, rest = product % step;
    const bool odd = bits == fraction ? exponent != 0 : (product & step) != 0;
    return product - rest + (rest > step/2 || (rest == step/2 && odd) ? step : 0);
}
}

void round_pe(Assembly &a, Inputs &h)
{
    const auto &c = a.config;
    const auto type = c.output_type();
    const auto selection = select(h, c.dim);
    const auto bits = h.has("roundBits") ? h.integer("roundBits") : 0;
    if (bits < 0 || bits >= (c.is_float() ? type.significand : 2*c.input_bits))
        throw hw::HardwareError("roundBits", "roundBits must be below product or significand width");
    if (!bits)
        return; // Retain fused arithmetic, undefined-input handling and the original trace.
    a.additions = std::make_shared<GeneratedProfile>();
    a.additions->units.insert("RoundedPE");
    a.pe_source = DIOLLAMA_HW_HERE;
    a.additions->pe = PeStage{"RoundedPE", 0, [selection, bits, type](const PeRow &r) {
        for (unsigned j = 0; j < r.lanes; ++j) {
            auto &sum = r.partial[j];
            const bool active = selection.includes(r.row, j);
            if (type.is_float()) {
                sum = active ? add(type, sum, rounded(type, mac(type, 0, r.a, r.b[j]), bits))
                             : mac(type, sum, r.a, r.b[j]);
            } else {
                const int64_t product = r.a * r.b[j]; // signed inputs of at most 32 bits
                const uint64_t term = active ? uint64_t(shift_even(product, bits)) << bits : uint64_t(product);
                sum = int64_t(uint64_t(sum) + term); // ExecuteController wraps each hop.
            }
        }
    }, true};
}
}
