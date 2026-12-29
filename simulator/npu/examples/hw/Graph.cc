#include "Adapter.h"
#include "npu/profiles/gemmini/Commands.h"

namespace diollama::npu::gemmini::examples
{
namespace
{
using hw::Type;

void link(Native &from, Native &to, const char *name, Type type, uint32_t lanes, hw::Design &d)
{
    auto &out = from.out(std::string(name) + "_out", type, lanes, from.where());
    auto &in = to.in(std::string(name) + "_in", type, lanes, to.where());
    // These are controller boundaries, not extra pipeline stages. Storage
    // sits at the bank outputs, controller FIFOs and adjacent PE hops.
    const bool registered = from.id() == "spad" || from.id() == "acc" ||
                            from.id() == "issue" || from.id() == "mesh.pe";
    d.connect(out, in, registered ? hw::LinkSpec::reg() : hw::LinkSpec::wire(), from.where());
}

void commands(hw::Design &d, Native &decode)
{
    for (unsigned code = 0; code < 128; ++code) {
        const auto &entry = command_spec(isa::Funct(code));
        if (entry.kind == CommandKind::Unknown)
            continue;
        std::string name = entry.name;
        if (entry.kind == CommandKind::LoopWsConfig || entry.kind == CommandKind::LoopConvConfig)
            name += "_" + std::to_string(code);
        // CONFIG has discriminated layouts; the decoder consumes both raw operands.
        hw::CommandSpec spec{name, uint8_t(code), {{"operand1", 1, 0, 64}, {"operand2", 2, 0, 64}},
                             1, entry.kind == CommandKind::Counter};
        d.command(spec, decode, decode.where());
    }
}
}

void connect(hw::Design &d, Assembly &a, const hw::Hardware &input)
{
    const auto &c = a.config;
    const auto element = c.is_float() ? Type::fp(c.precision) : Type::integer(c.input_bits);
    const auto partial = c.is_float() ? Type::fp(c.output_type()) : Type::integer(c.array_output_bits);
    const auto wide = c.is_float() ? Type::fp(c.accumulator) : Type::integer(c.accumulator_bits);
    for (auto &[key, value] : input.values())
        a.parameter(key, value, key);
    // A host replay is not an RTL validation, including for custom geometries.
    a.parameter("verification", std::string("unverified"));

#define CONTROLLER(id, file, line) d.add<Native>(id, #file, hw::Source{"simulator/npu/src/profiles/gemmini/" #file ".cc", line})
    auto &decode = CONTROLLER("decode", Decoder, 240);
    auto &issue = CONTROLLER("issue", IssuePolicy, 73);
    auto &loop = CONTROLLER("loop.ws", LoopWsEmitter, 55);
    auto &load = CONTROLLER("load", LoadController, 25);
    auto &store = CONTROLLER("store", StoreController, 34);
    auto &execute = CONTROLLER("execute", ExecuteController, 518);
    auto &dma = CONTROLLER("dma", DmaFabric, 13);
    auto &acc = CONTROLLER("acc", LocalPorts, 69);
#undef CONTROLLER
    auto &sp = d.add<Native>("spad", "Scratchpad", a.bank_source);
    auto &pe = d.add<Native>("mesh.pe", "PE", a.pe_source);
    pe.set_coordinate({{0, 0}});
    pe.parameter("repeatRows", int64_t(c.dim));
    pe.parameter("repeatColumns", int64_t(c.dim));
    pe.parameter("instances", int64_t(c.dim)*c.dim);
    pe.parameter("wsState", std::string("held weights"));
    pe.parameter("osState", std::string("held sums"));
    const auto &setup = a.setup.value();
    if (setup.known("mesh_hop_cycles")) {
        const auto hop = setup.timing().mesh_hop_cycles;
        pe.set_timing(hop - 1, 1);
        pe.parameter("hopCycles", int64_t(hop));
    } else {
        pe.defer_latency();
        pe.parameter("hopCycles", std::string("host"));
    }
    const auto pass = setup.pass_latency();
    execute.parameter("passLatency", pass ? hw::Value(*pass) : hw::Value("host"));
    for (auto &[key, value] : input.values())
        if (key == "roundBits" || key.find("pe.") == 0)
            pe.parameter(key, value, key);
    sp.parameter("banks", int64_t(c.spad_banks));
    sp.parameter("rowsPerBank", int64_t(c.spad_bank_rows));
    sp.parameter("rowsPerRun", int64_t(a.additions && a.additions->spad_interleaved ? c.dim : c.spad_bank_rows));
    sp.parameter("ports", std::string("shared"));
    acc.parameter("banks", int64_t(c.acc_banks));
    acc.parameter("rowsPerBank", int64_t(c.acc_bank_rows()));
    acc.parameter("ports", std::string("split"));
    commands(d, decode);
    const auto word = Type::raw(32);
    link(a, decode, "instruction", word, 1, d);
    link(a, decode, "operands", Type::raw(64), 2, d);
    link(decode, loop, "loop", word, 1, d);
    link(loop, issue, "expanded", word, 1, d);
    link(decode, issue, "raw", word, 1, d);
    link(issue, load, "mvin", word, 1, d);
    link(issue, store, "mvout", word, 1, d);
    link(issue, execute, "compute", word, 1, d);
    link(dma, load, "read", Type::raw(8), c.dma_bus_bits/8, d);
    link(store, dma, "write", Type::raw(8), c.dma_bus_bits/8, d);
    const auto layout = isa::LocalAddressLayout::from(c);
    link(load, sp, "spadAddress", Type::raw(layout.spad_row_bits), 1, d);
    link(load, acc, "accAddress", Type::raw(layout.acc_row_bits), 1, d);
    link(load, sp, "spadWrite", element, c.dim, d);
    link(load, acc, "accWrite", wide, c.dim, d);
    link(sp, store, "spadRead", element, c.dim, d);
    link(acc, store, "accRead", wide, c.dim, d);
    link(acc, execute, "accOperand", wide, c.dim, d);
    for (auto name : {"a", "b", "d"})
        link(sp, execute, name, element, c.dim, d);
    link(execute, pe, "meshOperands", element, c.dim, d);
    link(pe, pe, "east", element, 1, d);
    link(pe, pe, "south", partial, 1, d);
    link(pe, execute, "sum", partial, c.dim, d);
    link(execute, acc, "result", wide, c.dim, d);
    link(execute, sp, "narrow", element, c.dim, d);
    if (a.shift) {
        auto &unit = d.add<Native>("shift", a.shift->name, a.shift_source);
        unit.set_timing(a.additions->memory->latency, 1);
        d.command(*a.shift, unit, a.shift_source);
        link(issue, unit, "command", word, 1, d);
        link(acc, unit, "values", wide, c.dim, d);
        link(unit, sp, "shifted", element, c.dim, d);
    }
}
}
