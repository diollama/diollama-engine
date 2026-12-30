#include "Adapter.h"
#include "Rounding.h"
#include "dio_shift.h"
#include "npu/profiles/potal/Isa.h"

namespace diollama::npu::gemmini::examples
{
void shift_command(Assembly &a, Inputs &)
{
    const auto &c = a.config;
    if (c.is_float())
        throw std::invalid_argument("SAT_SHIFT requires integer operands");
    static_assert(DIO_SAT_SHIFT != 31 && !potal::is_extension(potal::Funct(DIO_SAT_SHIFT)));
#define FIELD(name, reg, low, width) {#name, reg, low, width},
    a.shift = hw::CommandSpec{DIO_SHIFT_NAME, DIO_SAT_SHIFT, {DIO_SHIFT_FIELDS(FIELD)}, 4, DIO_SHIFT_RESPONDS};
#undef FIELD
    const auto &spec = *a.shift;
    spec.validate();
    const auto field = [&](const char *name) {
        const auto &f = *spec.field(name);
        return CommandField{f.reg, f.low, f.width};
    };

    a.additions = std::make_shared<GeneratedProfile>();
    auto &p = *a.additions;
    p.units.insert("SatShift");
    p.descriptors[spec.funct7] = {spec.name, "SatShift"};
    // One pipelined slot, one stage each for shifting and saturation.
    a.shift_source = DIOLLAMA_HW_HERE;
    p.memory = MemoryUnit{spec.funct7, c.dim, 2, spec.queue, 1,
        {{UnitPort::Acc, field("src")}}, {UnitPort::Spad, field("dst")},
        field("rows"), {field("shift")}};
    p.memory->apply = [dim = c.dim, bits = c.input_bits](const UnitRow &row) -> const char * {
        for (unsigned j = 0; j < dim; ++j)
            row.out[j] = saturate_signed(shift_even(row.in[0][j], row.fields[0]), bits);
        return nullptr;
    };
}
}
