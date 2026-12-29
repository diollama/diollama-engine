#include "Adapter.h"

namespace diollama::npu::gemmini::examples
{
void interleave(Assembly &a, Inputs &)
{
    const auto &c = a.config;
    // GemminiDevice uses this same BankMap for DMA, mesh and store arbitration.
    a.bank_source = DIOLLAMA_HW_HERE;
    const BankMap map(c.dim, c.spad_banks);
    const auto last = c.spad_rows() - 1;
    if (c.spad_bank_rows % c.dim || map.local(last) != c.spad_bank_rows - 1 ||
        map.row(c.spad_banks - 1, c.spad_bank_rows - 1) != last)
        throw std::invalid_argument("DIM interleave must preserve scratchpad capacity");
    a.additions = std::make_shared<GeneratedProfile>();
    a.additions->spad_interleaved = true;
}
}
