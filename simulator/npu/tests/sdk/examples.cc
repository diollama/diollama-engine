#include "../stage_rig.h"
#include "../../examples/hw/dio_shift.h"
#include "diollama/hw/Model.h"
#include "npu/FloatFormat.h"
#include "softfloat.h"
#include <array>
#include <fstream>
#include <sstream>

namespace hw = diollama::hw;

static const hw::Model &model(const std::string &id)
{
    auto *m = hw::find_model(id);
    if (!m)
        throw std::runtime_error("missing SDK model " + id);
    return *m;
}

struct Result final : TraceSink
{
    std::vector<std::vector<uint64_t>> events;
    std::vector<uint8_t> bytes;
    Tick end = 0;
    unsigned shifts = 0;
    void command(const CommandEvent &e) override
    {
        events.push_back({0, e.tick, e.command_id, uint64_t(e.stage), e.parent_id, e.macs, e.faulted});
        shifts += e.stage == Stage::Issued && std::string(e.name) == "SAT_SHIFT";
    }
    void memory(const MemoryEvent &e) override
    {
        events.push_back({1, e.tick, e.request_id, e.command_id, uint64_t(e.op), e.address, e.size, e.done});
    }
    bool same(const Result &r) const { return events == r.events && bytes == r.bytes && end == r.end; }
};

static hw::Hardware hardware(unsigned dim, const char *types, bool ws)
{
    auto options = geometry(dim);
    options.geometry.dma_max_bytes = 256;
    options.precision = types;
    options.dataflow = ws ? "ws" : "os";
    auto h = hw::Hardware::from(DeviceFactory::instance().profile("gemmini").configure(options));
    return h;
}

static hw::Timing clocking()
{
    return {Clock{1}, 32, {{"rs_entries_load", int64_t{8}}, {"rs_entries_execute", int64_t{8}},
                            {"rs_entries_store", int64_t{8}}, {"ex_in_flight", int64_t{5}},
                            {"ex_min_rows", int64_t{4}}, {"ex_latency_cycles", int64_t{10}}}};
}

// Diagonal tiles: column j exercises physical PE (j,j) in both dataflows.
static Result run(const std::string &id, const hw::Hardware &h, bool issue_shift = false,
                  const hw::Timing &t = clocking())
{
    StandaloneHost host(65536, 5);
    Result r;
    auto dev = hw::instantiate(model(id), h, host, t);
    host.attach(*dev);
    dev->set_trace(&r);
    const auto &g = dynamic_cast<GemminiDevice &>(*dev).local_memory();
    const unsigned dim = g.dim();
    auto key = [&](std::string name) { return h.has(name) ? name : "npu.geometry." + name; };
    const unsigned width = h.integer(key("input_bits")) / 8;
    const bool ws = h.text(h.has("dataflow") ? "dataflow" : "npu.dataflow") != "os";
    auto type = h.text(h.has("precision") ? "precision" : "npu.precision");
    const bool fp = type != "int8";
    const auto fmt = fp ? float_type(type) : Precision::Int8;
    std::vector<uint8_t> a(dim*dim*width), b(a.size());
    for (unsigned j = 0; j < dim; ++j) {
        const unsigned offset = (dim + 1)*j*width;
        const int x = j < 2 ? 3 : 127;
        uint32_t av = fp ? int_to_fp(fmt, j%2 ? -1 : 1) + 3*j + 1 : uint32_t(j % 2 ? -x : x);
        uint32_t bv = fp ? int_to_fp(fmt, 1) + j : j < 2 ? 8 : 127;
        std::memcpy(a.data()+offset, &av, width);
        std::memcpy(b.data()+offset, &bv, width);
    }
    host.write_bytes(4096, a);
    host.write_bytes(12288, b);
    auto tile = [dim](uint32_t row) { return uint64_t(dim)<<48 | uint64_t(dim)<<32 | row; };
    Issuer send{host};
    send(0, (fmt == Precision::Fp16 ? 0x3c00ull<<32 : ONE) | dim<<16 | 0x101, dim*width);
    send(2, 4096, tile(0));
    send(2, 12288, tile(dim));
    send(0, ONE | 1<<16 | (ws ? 4 : 1<<8), 1ull<<48);
    send(6, ws ? tile(dim) : UINT32_MAX, tile(ACC));
    send(4, tile(0), ws ? UINT32_MAX : tile(dim));
    if (issue_shift) {
        dio_shift_words op;
        CHECK(!dio_encode_shift(&op, 0, 128, dim, 64));
        CHECK(dio_encode_shift(&op, 0, 128, dim, 4));
        CHECK(op.rs1 == 0 && op.rs2 == (128 | uint64_t(dim)<<32 | 4ull<<48));
        send(DIO_SAT_SHIFT, op.rs1, op.rs2);
    }
    unsigned out = issue_shift ? width : h.integer(key("accumulator_bits"))/8;
    send(0, 2, ONE | dim*out);
    send(3, 32768, tile(issue_shift ? 128 : ACC | FULL));
    host.run();
    for (auto &f : host.faults)
        std::cerr << f.reason << '\n';
    CHECK(host.faults.empty() && dev->quiescent() && host.accepts.size() == send.id);
    r.end = host.now();
    r.bytes = host.read_bytes(32768, dim*dim*out);
    return r;
}

template<class F> static void refuses(F fn, std::string reason)
{
    try { fn(); }
    catch (const std::invalid_argument &e) {
        if (std::string(e.what()).find(reason) == std::string::npos)
            throw;
        std::cout << "refused: " << e.what() << '\n';
        return;
    }
    throw std::runtime_error("accepted " + reason);
}

static void parity(const std::string &id)
{
    for (auto dim : {16u, 32u})
        for (bool ws : {true, false})
            for (auto type : {"int8", "fp16", "bf16", "fp32", "fp5_11:fp8_16:fp32"}) {
                if (!ws && std::string(type) != "int8" && std::string(type) != "fp32")
                    continue;
                auto h = hardware(dim, type, ws);
                auto stock = run("gemmini", h);
                if (id == "pe-round")
                    h.set("roundBits", int64_t{0});
                auto r = run(id, h);
                CHECK(stock.same(r) && !r.shifts);
                std::cout << id << ' ' << dim << ' ' << h.text("dataflow") << ' ' << type
                          << " events=" << r.events.size() << " bytes=" << r.bytes.size() << " tick=" << r.end << '\n';
            }
}

static void rounded()
{
    for (auto type : {"int8", "fp16", "bf16", "fp32"})
        for (int bits : {2, 4, 6}) {
            auto h = hardware(16, type, true);
            h.set("roundBits", int64_t{bits});
            auto r = run("pe-round", h);
            for (unsigned i = 0; i < 16; ++i) {
                uint32_t got;
                std::memcpy(&got, r.bytes.data()+68*i, 4);
                if (h.text("precision") == "int8") {
                    double product = (i < 2 ? 24 : 127*127) * (i%2 ? -1 : 1);
                    CHECK(int32_t(got) == std::ldexp(std::nearbyint(std::ldexp(product, -bits)), bits));
                } else {
                    // SoftFloat product; round its distance from 1 in units of the coarser ULP.
                    auto fmt = float_type(type);
                    int fraction = fmt.significand - 1;
                    uint32_t x = 0x3f800000 + ((3*i+1) << (23-fraction));
                    uint32_t y = 0x3f800000 + (i << (23-fraction));
                    auto p = f32_mul({x}, {y}).v;
                    if (fmt == Precision::Fp16)
                        p = f16_to_f32(f16_mulAdd(f32_to_f16({x}), f32_to_f16({y}), {0})).v;
                    if (fmt == Precision::Bf16)
                        p = uint32_t(std::nearbyint(p/65536.0))*65536;
                    double ulp = std::ldexp(1., 23-fraction+bits);
                    auto expected = uint32_t(0x3f800000 + std::nearbyint((p-0x3f800000)/ulp)*ulp);
                    CHECK(got == (expected | (i%2 << 31)));
                }
            }
            std::cout << type << " roundBits=" << bits << " reference matched\n";
        }
}

static void selection()
{
    for (bool ws : {false, true})
        for (std::string scope : {"one", "repeat", "all"}) {
            auto h = hardware(16, "int8", ws);
            h.set("roundBits", int64_t{4});
            h.set("pe.selection", scope);
            if (scope != "all") {
                h.set("pe.row", int64_t{0});
                h.set("pe.column", int64_t{0});
            }
            if (scope == "repeat")
                h.set("pe.period", int64_t{2});
            auto r = run("pe-round", h);
            CHECK(r.bytes[0] == 32 && int8_t(r.bytes[68]) == (scope == "all" ? -32 : -24));
            CHECK(r.bytes[136] == (scope == "one" ? 1 : 0));
        }
}

static void negatives()
{
    for (auto type : {"int8", "fp16", "bf16", "fp32"}) {
        auto h = hardware(16, type, true);
        h.set("roundBits", int64_t(h.text("precision") == "int8" ? 16 : float_type(type).significand));
        refuses([&] { hw::describe(model("pe-round"), h); }, "roundBits");
    }
    auto h = hardware(16, "int8", true);
    h.set("pe.selection", std::string("one"));
    h.set("pe.row", int64_t{3});
    h.set("pe.column", int64_t{5});
    h.set("pe.aDelay", int64_t{1});
    refuses([&] { run("pe-round", h); }, "mesh.pe.3.5");
    refuses([&] { hw::describe(model("shift-command"), hardware(16,"fp16",true)); }, "integer");
    auto d = hw::Elaborated::of(model("shift-command"), hardware(16,"int8",true));
    auto commands = d.commands;
    commands.push_back(commands.front());
    commands.back().spec.name = "COLLISION";
    refuses([&] { hw::validate(commands); }, "taken");
}

static void invalid_parameter(const char *key, hw::Value value)
{
    auto h = hardware(16, "int8", true);
    h.set(key, value);
    refuses([&] { hw::describe(model("pe-round"), h); }, key);
    refuses([&] { run("pe-round", h); }, key);
}

static void pass_latency()
{
    for (std::string key : {"mesh_hop_cycles", "ex_latency_cycles", "mesh_output_delay", ""}) {
        auto h = hardware(16, "fp16", true);
        h.set("roundBits", int64_t{4});
        h.set("mesh_hop_cycles", int64_t{1 + (key == "mesh_hop_cycles")});
        h.set("ex_latency_cycles", int64_t(key == "ex_latency_cycles"));
        h.set("mesh_output_delay", int64_t(key == "mesh_output_delay"));
        const auto &m = model("pe-round");
        if (!key.empty()) {
            CHECK(!hw::describe(m, h).empty());
            CHECK(run("pe-round", h).end == (key == "mesh_hop_cycles" ? 224 : 194));
        } else {
            refuses([&] { run("pe-round", h); }, "pass cannot end");
            refuses([&] { hw::describe(m, h); }, "pass cannot end");
        }
    }
}

static void host_hop()
{
    auto h = hardware(16, "fp16", true);
    h.set("roundBits", int64_t{4});
    auto t = clocking();
    t.parameters["mesh_hop_cycles"] = int64_t{6};
    CHECK(run("pe-round", h, false, t).end == run("pe-round", h).end + 31 * 3);
    const auto graph = hw::describe(model("pe-round"), h);
    const auto pe = graph.find("\"id\": \"mesh.pe\"");
    CHECK(pe != std::string::npos);
    CHECK(graph.find("\"latency\": null", pe) < graph.find("\"parameters\"", pe));
    const auto hop = graph.find("\"name\": \"hopCycles\"", pe);
    CHECK(graph.find("\"value\": \"host\"", hop) < graph.find('}', hop));
    for (auto id : {"gemmini", "baseline", "pe-round", "bank-interleave", "shift-command"}) {
        const auto &m = model(id);
        auto input = hardware(16, "int8", false);
        if (std::string(id) != "shift-command")
            input = hardware(16, "fp16", true);
        auto design = hw::Elaborated::of(m, input, &t);
        CHECK(hw::describe(design) == hw::describe(m, input, &t));
        const auto latency = design.module("mesh.pe")->timing().latency;
        StandaloneHost host(65536, 5);
        auto dev = m.realize(std::move(design), host, t);
        auto &device = dynamic_cast<GemminiDevice &>(*dev);
        CHECK(device.timing().mesh_hop_cycles == latency + 1);
        CHECK(device.pass_latency() == (input.text("precision") == "int8" ? 10 : 164));
    }
    t.parameters["mesh_hop_cycles"] = int64_t{1};
    t.parameters["ex_latency_cycles"] = int64_t{0};
    refuses([&] { hw::describe(model("pe-round"), h, &t); }, "pass cannot end");
    refuses([&] { run("pe-round", h, false, t); }, "pass cannot end");
    h.set("mesh_output_delay", int64_t{1});
    CHECK(!hw::describe(model("pe-round"), h, &t).empty());
    CHECK(run("pe-round", h, false, t).end == 194);
}

static void shift()
{
    auto h = hardware(16, "int8", true);
    CHECK(run("gemmini", h).same(run("shift-command", h)));
    auto r = run("shift-command", h, true);
    CHECK(r.shifts == 1 && r.bytes[0] == 2 && int8_t(r.bytes[17]) == -2);
    CHECK(r.bytes[34] == 127 && int8_t(r.bytes[51]) == -128);
}

static void banks()
{
    for (auto count : {4u, 8u}) {
        auto c = geometry().geometry;
        c.spad_banks = count;
        c.dataflow = Dataflow::OutputStationary;
        auto h = hw::Hardware::from(c);
        const auto stock = run("baseline", h), changed = run("bank-interleave", h);
        CHECK(changed.bytes == stock.bytes);
        CHECK(changed.end < stock.end);
        std::cout << "OS bank arbitration " << stock.end << " -> " << changed.end << '\n';
        BankMap map(c.dim, count);
        for (unsigned row = 0; row < c.spad_rows(); ++row) {
            auto bank = map.of(row);
            auto local = map.local(row);
            CHECK(bank == row / 16 % count && local == row / (16*count)*16 + row%16);
            CHECK(local < c.spad_bank_rows && map.row(bank, local) == row);
        }
        std::cout << count << " banks: " << c.spad_rows() << " rows\n";
    }
}

int main(int argc, char **argv)
{
    if (argc == 2) {
        std::ifstream file(argv[1]);
        std::ostringstream text;
        text << file.rdbuf();
        try {
            auto h = hw::Hardware::parse(text.str());
            auto r = run("baseline", h);
            CHECK(r.same(run("gemmini", h)));
            std::cout << h.digest() << " events=" << r.events.size() << " bytes=" << r.bytes.size()
                      << " tick=" << r.end << '\n';
            return 0;
        } catch (const std::exception &e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
    unsigned failures = 0;
    auto test = [&](const char *name, auto fn) {
        try { fn(); std::cout << "PASS " << name << '\n'; }
        catch (const std::exception &e) { ++failures; std::cerr << "FAIL " << name << ": " << e.what() << '\n'; }
    };
    test("baseline", [] { parity("baseline"); });
    test("round zero", [] { parity("pe-round"); });
    test("rounded products", rounded);
    test("selection", selection);
    test("shift", shift);
    test("banks", banks);
    test("pass latency", pass_latency);
    test("host hop", host_hop);
    test("refusals", negatives);
    test("queue sizes", [] {
        for (auto key : {"rs_entries_load", "rs_entries_execute", "rs_entries_store",
                         "ex_in_flight", "xacts_per_stream"})
            invalid_parameter(key, int64_t{0});
    });
    test("unknown selector", [] { invalid_parameter("pe.selecton", std::string("one")); });
    test("unknown parameter", [] { invalid_parameter("roundBit", int64_t{4}); });
    return failures != 0;
}
