// From simulator/npu: <build>/gemmini_catalog > profiles/gemmini/catalog.json
#include "npu/profiles/gemmini/BitFields.h"
#include "npu/profiles/gemmini/Commands.h"
#include "npu/profiles/gemmini/GeneratedProfile.h"
#include "npu/profiles/potal/Isa.h"

#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;
using std::cout;
using std::quoted;

namespace
{
// Widths are geometry keys, not the dimensions of a particular build.
struct Port
{
    const char *id;
    const char *direction;
    const char *element;
    const char *bits;
};

constexpr Port ports[] = {
    {"spad.read",  "out", "input",       "input_bits"},
    {"spad.write", "in",  "input",       "input_bits"},
    {"acc.read",   "out", "accumulator", "accumulator_bits"},
    {"acc.write",  "in",  "accumulator", "accumulator_bits"},
    {"mesh.a",     "in",  "input",       "input_bits"},
    {"mesh.b",     "in",  "weight",      "input_bits"},
    {"mesh.d",     "in",  "input",       "input_bits"},
    {"mesh.resp",  "out", "accumulator", "accumulator_bits"},
    {"dma.read",       "out", "input",       "input_bits"},
    {"dma.read_full",  "out", "accumulator", "accumulator_bits"},
    {"store.out",      "out", "input",       "input_bits"},
    {"dma.write",      "in",  "input",       "input_bits"},
    {"dma.write_full", "in",  "accumulator", "accumulator_bits"},
    {"dram.read",       "out", "input",       "input_bits"},
    {"dram.write",      "in",  "input",       "input_bits"},
    {"dram_full.read",  "out", "accumulator", "accumulator_bits"},
    {"dram_full.write", "in",  "accumulator", "accumulator_bits"},
    {"pe.partial",     "out", "partial",     "array_output_bits"},
    {"pe.sum",         "in",  "partial",     "array_output_bits"},
    {"load.row",       "out", "input",       "input_bits"},
    {"load.scaled",    "in",  "input",       "input_bits"},
    {"output.row",     "out", "accumulator", "accumulator_bits"},
    {"output.scaled",  "in",  "input",       "input_bits"},
    {"pool.row",       "out", "input",       "input_bits"},
    {"pool.out",       "in",  "input",       "input_bits"},
    {"transposer.row", "out", "input",       "input_bits"},
    {"transposer.out", "in",  "input",       "input_bits"},
    {"spad.cells",     "out", "input",       "input_bits"},
    {"spad.a",     "in", "input",       "input_bits"},
    {"spad.b",     "in", "input",       "input_bits"},
    {"spad.d",     "in", "input",       "input_bits"},
    {"spad.store",     "in", "input",       "input_bits"},
    {"spad.in",        "out", "input",       "input_bits"},
    {"spad.kept",      "in",  "input",       "input_bits"},
    {"acc.cells",      "out", "accumulator", "accumulator_bits"},
    {"acc.array",      "in", "accumulator", "accumulator_bits"},
    {"acc.store",      "in", "accumulator", "accumulator_bits"},
    {"acc.in",         "out", "accumulator", "accumulator_bits"},
    {"acc.kept",       "in",  "accumulator", "accumulator_bits"},
};

const char *unit_name(Unit unit)
{
    switch (unit) {
    case Unit::Config:  return "config";
    case Unit::Load:    return "load";
    case Unit::Execute: return "execute";
    case Unit::Store:   return "store";
    }
    throw std::logic_error("unknown command unit");
}

// CommandFields lists operands in register order. A whole register is
// passed through unchanged by the decoder (DRAM address or LD stride).
void layout(const CommandFields &row)
{
    using namespace isa;
    constexpr BitField whole{0, 64};
    auto name = row.names.begin();
    auto fields = [&](const char *reg, std::initializer_list<BitField> slices) {
        for (auto slice : slices) {
            if (name == row.names.end())
                throw std::logic_error("missing command field name");
            cout << (name == row.names.begin() ? "\n" : ",\n")
                 << "        {\"name\": " << quoted(*name) << ", \"reg\": " << quoted(reg)
                 << ", \"low\": " << slice.low << ", \"width\": " << slice.width << "}";
            ++name;
        }
    };

    cout << "\n      {";
    if (row.funct == Funct::Config)
        cout << "\"configKind\": " << unsigned(row.config) << ", ";
    cout << "\"fields\": [";
    switch (command_spec(row.funct).kind) {
    case CommandKind::Load:
    case CommandKind::Store:
        fields("rs1", {whole});
        fields("rs2", {MAT_ADDRESS, MAT_COLS, MAT_ROWS});
        break;
    case CommandKind::Preload:
    case CommandKind::Compute:
        fields("rs1", {MAT_ADDRESS, MAT_COLS, MAT_ROWS});
        fields("rs2", {MAT_ADDRESS, MAT_COLS, MAT_ROWS});
        break;
    case CommandKind::Config:
        if (row.config == ConfigKind::Load) {
            fields("rs1", {CFG_KIND, LD_SHRINK, LD_STATE_ID, LD_PIXEL_REP, LD_BLK_STRIDE, LD_SCALE});
            fields("rs2", {whole});
        } else if (row.config == ConfigKind::Store) {
            fields("rs1", {CFG_KIND, ST_ACTIVATION, ST_POOL_STRD, ST_POOL_SIZE, ST_UPAD, ST_LPAD,
                           ST_POOL_OUT, ST_POROWS, ST_POCOLS, ST_OROWS, ST_OCOLS});
            fields("rs2", {ST_DRAM_STRD, ST_ACC_SCALE});
        } else if (row.config == ConfigKind::Execute) {
            fields("rs1", {CFG_KIND, EX_DATAFLOW, EX_ACTIVATION, EX_ONLY_STRD, EX_A_TRANS, EX_B_TRANS,
                           EX_A_STRIDE, EX_ACC_SCALE});
            fields("rs2", {EX_IN_SHIFT, EX_RELU6_SHFT, EX_C_STRIDE});
        }
        break;
    case CommandKind::LoopWs:
        fields("rs1", {LW_EX_ACC, LW_FULL_C, LW_LOW_D, LW_ACTIVATION, LW_B_SPAD_ID, LW_A_SPAD_ID});
        fields("rs2", {LW_A_TRANS, LW_B_TRANS, LW_RESADD});
        break;
    case CommandKind::LoopWsConfig:
        if (row.funct == Funct::LoopWsBounds) {
            fields("rs1", {BND_I, BND_J, BND_K});
            fields("rs2", {BND_I, BND_J, BND_K});
        } else {
            fields("rs1", {whole});
            fields("rs2", {whole});
        }
        break;
    default:
        throw std::logic_error("missing command layout");
    }
    if (name != row.names.end())
        throw std::logic_error("missing bit slice for " + std::string(*name));
    cout << "\n      ]";
    /* What only a design's own stages read, 0 unless it says otherwise. */
    const char *sep = ", \"settings\": [\n";
    const auto setting = [&](const char *id, BitField f) {
        cout << sep << "        {\"name\": " << quoted(id) << ", \"reg\": \"rs1\", \"low\": " << f.low
             << ", \"width\": " << f.width << "}";
        sep = ",\n";
    };
    if (row.funct == Funct::Config) {
        if (row.config == ConfigKind::Load) {
            setting("load_setting", LD_SETTING);
        } else if (row.config == ConfigKind::Store) {
            setting("store_setting", ST_SETTING);
            setting("output_setting", ST_OUT_SETTING);
        } else if (row.config == ConfigKind::Execute) {
            setting("pe_setting", EX_SETTING);
        }
        cout << "\n      ]";
    }
    cout << "}";
}
} // namespace

int main()
{
    cout << R"({
  "profile": "gemmini",
  "units": ["config", "load", "execute", "store", "spad", "acc", "mesh"],
  "ports": [)";
    for (const auto &p : ports)
        cout << (&p == ports ? "\n" : ",\n")
             << "    {\"id\": " << quoted(p.id) << ", \"direction\": " << quoted(p.direction)
             << ", \"element\": " << quoted(p.element) << ", \"bits\": " << quoted(p.bits)
             << ", \"lanes\": \"dim\"}";

    cout << R"(
  ],
  "memoryEndpoints": [
    {"id": "spad", "mode": "ReadyValid", "banks": "spad_banks", "rowsPerBank": "spad_bank_rows", "totalRows": "spad_banks * spad_bank_rows"},
    {"id": "acc", "mode": "ReadyValid", "banks": "acc_banks", "rowsPerBank": "acc_rows / acc_banks", "totalRows": "acc_rows"},
    {"id": "dram", "mode": "ReadyValid"},
    {"id": "dram_full", "mode": "ReadyValid"}
  ],
  "bankRules": {
    "minBanks": )" << NpuConfig::min_banks << R"(,
    "powerOfTwo": ["banks", "rowsPerBank"],
    "minRowsPerBank": "dim",
    "maxTotalRows": )" << NpuConfig::max_local_rows << R"(,
    "bank": "row / rowsPerBank",
    "bankRow": "row % rowsPerBank"
  },
  "edges": [)";
    const char *sep = "\n";
    for (const auto &[from, to] : insertion_edges()) {
        cout << sep << "    {\"from\": " << quoted(from) << ", \"to\": " << quoted(to)
             << ", \"mode\": " << quoted(from == "mesh.resp" ? "NonStallable" : "ReadyValid") << "}";
        sep = ",\n";
    }
    cout << "\n  ],\n  \"takenFunct7\": [";
    sep = "";
    for (unsigned f = 0; f < 128; ++f) {
        if (isa::is_base_funct(isa::Funct(f)) || potal::is_extension(potal::Funct(f))) {
            cout << sep << f;
            sep = ", ";
        }
    }
    cout << "],\n  \"commands\": [";
    sep = "\n";
    for (unsigned f = 0; f < 128; ++f) {
        const auto &cmd = command_spec(isa::Funct(f));
        if (cmd.kind == CommandKind::Unknown)
            continue;
        cout << sep << "    {\"funct7\": " << f << ", \"name\": " << quoted(cmd.name)
             << ", \"unit\": " << quoted(unit_name(cmd.unit)) << ", \"layouts\": [";
        bool first = true;
        for (const auto &row : command_fields) {
            if (row.funct != cmd.funct)
                continue;
            if (!first)
                cout << ",";
            layout(row);
            first = false;
        }
        cout << (first ? "]}" : "\n    ]}");
        sep = ",\n";
    }
    cout << "\n  ]\n}\n";
    return cout ? 0 : 1;
}
