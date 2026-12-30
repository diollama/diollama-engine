/*
 * sdk_contract - the SDK's structure and timing contract on the toy model.
 *
 *   sdk_contract TOY.json CYCLE.json [DIO_DESCRIBE]
 *   sdk_contract --faulty TOY.json      runs sdk-toy-faulty; exits 3 on the fault
 *
 * Timelines below assume toy.json: two stages of latency 1 adding 1 each,
 * a register of depth 1 before the sink, an entry queue of 1. The clock
 * period is 1 tick.
 */
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/wait.h>

#include "diollama/hw/Model.h"
#include "npu/StandaloneHost.h"
#include "npu/Trace.h"
#include "npu/runtime/DeviceFactory.h"

using namespace diollama;
using namespace diollama::hw;

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #expr "\n"; \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace
{

std::string slurp(const std::string &path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot read " + path);
    std::stringstream bytes;
    bytes << file.rdbuf();
    return bytes.str();
}

struct Run
{
    int         status;
    std::string output;
};

Run run_command(const std::string &command)
{
    FILE *pipe = popen((command + " 2>&1").c_str(), "r");
    if (!pipe)
        throw std::runtime_error("popen failed");
    std::string output;
    char        buffer[4096];
    while (std::size_t n = std::fread(buffer, 1, sizeof buffer, pipe))
        output.append(buffer, n);
    const int wait = pclose(pipe);
    return {WIFEXITED(wait) ? WEXITSTATUS(wait) : -1, output};
}

struct Spans final : npu::TraceSink
{
    std::map<std::string, std::vector<npu::Tick>> ends;
    std::vector<std::string>                      tracks;
    int                                           accepted = 0, retired = 0;

    void track(const npu::UnitTrack &unit) override { tracks.push_back(unit.name); }
    void span(const npu::UnitSpan &s) override { ends[s.unit].push_back(s.end); }
    void command(const npu::CommandEvent &e) override
    {
        accepted += e.stage == npu::Stage::Accepted;
        retired += e.stage == npu::Stage::Retired;
    }
    void memory(const npu::MemoryEvent &) override {}
};

Timing timing_for(const Hardware &hardware, std::size_t memory_capacity)
{
    Timing timing;
    timing.clock           = npu::Clock{1};
    timing.memory_capacity = memory_capacity;
    timing.parameters      = hardware.values();
    return timing;
}

npu::RawCommand toy_run(uint64_t id, uint32_t value, uint32_t dst)
{
    npu::RawCommand command;
    command.command_id  = id;
    command.instruction = 3u << 25 | 0x7b;
    command.rs1         = value;
    command.rs2         = dst;
    return command;
}

uint32_t word_at(const npu::StandaloneHost &host, uint64_t address)
{
    const auto bytes = host.read_bytes(address, 4);
    return uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 | uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
}

/* ---- scenarios --------------------------------------------------------------- */

void registration()
{
    CHECK(find_model("sdk-toy") && find_model("sdk-toy-faulty"));
    CHECK(npu::DeviceFactory::instance().profile("sdk-toy").capabilities.interface == npu::HostInterface::RoCC);
    const auto ids = model_ids();
    CHECK(std::count(ids.begin(), ids.end(), "sdk-toy") == 1);
    std::cout << "registration: sdk-toy and sdk-toy-faulty in the registry and the DeviceFactory\n";
}

std::string describe_in_process(const Hardware &hardware)
{
    const std::string first = describe(*find_model("sdk-toy"), hardware);
    const std::string again = describe(*find_model("sdk-toy"), hardware);
    CHECK(first == again);
    CHECK(first.find("\"schemaVersion\": 1") != std::string::npos);
    CHECK(first.find("\"profile\": \"sdk-toy\"") != std::string::npos);
    CHECK(first.find("\"sdkVersion\": \"1.0.0\"") != std::string::npos);
    CHECK(first.find("\"hardwareDigest\": \"sha256:") != std::string::npos);
    for (const char *id : {"\"id\": \"entry\"", "\"id\": \"stage.0\"", "\"id\": \"stage.1\"", "\"id\": \"sink\""})
        CHECK(first.find(id) != std::string::npos);
    CHECK(first.find("\"path\": \"simulator/npu/tests/sdk/toy_profile.cc\"") != std::string::npos);
    CHECK(first.find("\"path\": \"/") == std::string::npos);
    CHECK(first.find("\"from\": \"stage.0.out\"") != std::string::npos);
    CHECK(first.find("\"to\": \"stage.1.in\"") != std::string::npos);
    const std::size_t sink_in = first.find("\"module\": \"sink\",\n      \"name\": \"in\",\n      \"direction\": \"in\",\n"
                                           "      \"type\": \"int32\",\n      \"bits\": 32,\n      \"lanes\": 2");
    CHECK(sink_in != std::string::npos);
    CHECK(first.find("\"kind\": \"register\",\n      \"depth\": 1,\n      \"latency\": 1") != std::string::npos);
    CHECK(first.find("\"name\": \"TOY_RUN\"") != std::string::npos);
    CHECK(first.find("\"funct7\": 3") != std::string::npos);
    CHECK(first.find("\"binding\": \"stage_latency\"") != std::string::npos);
    CHECK(first.find("\"evaluationOrder\"") != std::string::npos);
    std::cout << "describe: two in-process runs give " << first.size() << " identical bytes\n";
    return first;
}

/*
 *   t=0  TOY_RUN#1 (3) accepted; entry admits it and stage.0 takes it (ready 1)
 *   t=0  TOY_RUN#2 (5) accepted; entry already admitted at 0, so it waits
 *   t=1  stage.0 -> stage.1 (#1, ready 2); entry admits #2, stage.0 takes it
 *   t=2  stage.1 leaves #1 into the register; stage.0 -> stage.1 (#2, ready 3)
 *   t=3  sink pops #1, writes 5 (3+1+1); stage.1 leaves #2
 *   t=4  write done, response #1 = 5; same tick the sink pops #2, writes 7
 *   t=5  response #2 = 7
 */
void pipeline(const Hardware &hardware)
{
    npu::StandaloneHost host(0x1000, 1);
    Spans trace;
    auto device = npu::DeviceFactory::instance().create("sdk-toy", npu::HostInterface::RoCC, host, {},
                                                        timing_for(hardware, 4));
    host.attach(*device);
    device->set_trace(&trace);
    CHECK(trace.tracks == std::vector<std::string>({"entry", "sink", "stage.0", "stage.1"}));

    host.issue(toy_run(1, 3, 0x100), 0);
    host.issue(toy_run(2, 5, 0x104), 0);
    host.run();

    CHECK(host.faults.empty());
    CHECK(trace.ends["stage.1"] == std::vector<npu::Tick>({2, 3}));
    CHECK(trace.ends["stage.0"] == std::vector<npu::Tick>({1, 2}));
    CHECK(host.responses.size() == 2);
    CHECK(host.responses[0].when == 4 && host.responses[0].command_id == 1 && host.responses[0].value == 5);
    CHECK(host.responses[1].when == 5 && host.responses[1].command_id == 2 && host.responses[1].value == 7);
    CHECK(word_at(host, 0x100) == 5 && word_at(host, 0x104) == 7);
    CHECK(host.unstalls.empty() && host.accepts == std::vector<npu::Tick>({0, 0}));
    CHECK(device->quiescent());
    CHECK(trace.accepted == 2 && trace.retired == 2);
    CHECK(device->diagnostic("sdk.stalls") == 0);
    std::cout << "pipeline: inputs 3,5 at edges 0,1 leave stage.1 at ticks 2,3; responses 5@4 and 7@5\n";
}

/*
 * Memory latency 10 and an entry queue of 1:
 *   t=0  #1 admitted; #2 queued; #3 -> Stall
 *   t=1  entry admits #2, queue frees -> one unstall; #3 accepted and queued
 *   t=3  sink pops #1 and writes (done at 13)
 *   t=4  register holds #2, sink waits for memory: stage.1 cannot leave #3 (one stall)
 *        nothing is scheduled until the memory response
 *   t=13 response #1; the sink pops #2 (write done 23); stage.1 releases #3
 *   t=23 response #2; the sink pops #3 (done 33)
 *   t=33 response #3
 */
void backpressure(const Hardware &hardware)
{
    npu::StandaloneHost host(0x1000, 10);
    Spans trace;
    auto device = npu::DeviceFactory::instance().create("sdk-toy", npu::HostInterface::RoCC, host, {},
                                                        timing_for(hardware, 4));
    host.attach(*device);
    device->set_trace(&trace);

    host.issue(toy_run(1, 3, 0x100), 0);
    host.issue(toy_run(2, 5, 0x104), 0);
    host.issue(toy_run(3, 7, 0x108), 0);

    host.run(4);
    CHECK(!device->next_event_tick() && !device->quiescent());
    CHECK(device->diagnostic("sdk.stalls") == 1 && device->diagnostic("sdk.resumes") == 0);

    host.run();
    CHECK(host.faults.empty());
    CHECK(host.unstalls == std::vector<npu::Tick>({1}));
    CHECK(host.accepts == std::vector<npu::Tick>({0, 0, 1}));
    CHECK(device->diagnostic("sdk.stalls") == 1);
    CHECK(device->diagnostic("sdk.resumes") == 1);
    CHECK(trace.ends["stage.1"] == std::vector<npu::Tick>({2, 3, 13}));
    CHECK(host.responses.size() == 3);
    CHECK(host.responses[0].when == 13 && host.responses[0].value == 5);
    CHECK(host.responses[1].when == 23 && host.responses[1].value == 7);
    CHECK(host.responses[2].when == 33 && host.responses[2].value == 9);
    CHECK(word_at(host, 0x108) == 9);
    CHECK(device->quiescent());
    std::cout << "backpressure: one Stall/unstall at the queue, one block of stage.1 "
                 "and resume at the response (tick 13)\n";
}

int faulty(const Hardware &hardware)
{
    npu::StandaloneHost host(0x1000, 1);
    auto device = npu::DeviceFactory::instance().create("sdk-toy-faulty", npu::HostInterface::RoCC, host, {},
                                                        timing_for(hardware, 4));
    host.attach(*device);
    host.issue(toy_run(1, 3, 0x100), 0);
    host.run();
    CHECK(host.faults.size() == 1 && host.faults[0].when == 1 && host.faults[0].command_id == 1);
    CHECK(host.faults[0].reason.find("before") != std::string::npos);
    CHECK(host.responses.empty());
    CHECK(word_at(host, 0x100) == 0);
    CHECK(device->quiescent());
    CHECK(device->diagnostic("sdk.faults") == 1);
    std::cout << "FAULT at tick " << host.faults[0].when << ": " << host.faults[0].reason << "; no result\n";
    return 3;
}

/* ---- negatives ----------------------------------------------------------------- */

class Pass final : public Module
{
public:
    Pass(std::string id, uint32_t bits, uint32_t lanes, uint32_t latency)
        : Module(std::move(id), "Pass", DIOLLAMA_HW_HERE),
          in_(in("in", Type::integer(bits), lanes, DIOLLAMA_HW_HERE)),
          out_(out("out", Type::integer(bits), lanes, DIOLLAMA_HW_HERE))
    {
        set_timing(latency, 1);
    }
    Port &in_;
    Port &out_;
    void evaluate(Cycle &cycle) override
    {
        if (const Token *token = cycle.input(in_))
            cycle.emit(out_, *token);
    }
};

class Head final : public Module
{
public:
    explicit Head(std::string id, uint32_t lanes = 1, Type type = Type::integer(32))
        : Module(std::move(id), "Head", DIOLLAMA_HW_HERE), out_(out("out", type, lanes, DIOLLAMA_HW_HERE))
    {
    }
    Port &out_;
    void evaluate(Cycle &cycle) override
    {
        if (const DecodedCommand *command = cycle.command())
            cycle.emit(out_, Token{std::vector<int64_t>(out_.lanes, 1), command->raw.command_id, 0, true});
    }
};

class Tail final : public Module
{
public:
    explicit Tail(std::string id, Type type = Type::integer(32))
        : Module(std::move(id), "Tail", DIOLLAMA_HW_HERE), in_(in("in", type, 1, DIOLLAMA_HW_HERE))
    {
    }
    Port &in_;
    void evaluate(Cycle &cycle) override
    {
        if (const Token *token = cycle.input(in_))
            cycle.respond(token->command_id, uint64_t(token->lanes[0]));
    }
};

CommandSpec go(uint8_t funct7 = 1)
{
    CommandSpec spec;
    spec.name     = "GO";
    spec.funct7   = funct7;
    spec.queue    = 1;
    spec.responds = true;
    return spec;
}

template<class Build>
class Adhoc final : public Model
{
public:
    Adhoc(std::string id, Build build) : id_(std::move(id)), build_(std::move(build)) {}
    std::string_view id() const override { return id_; }
    std::string_view version() const override { return "test"; }
    void build(Design &design, const Hardware &hardware) const override { build_(design, hardware); }

private:
    std::string id_;
    Build       build_;
};

template<class Build>
Adhoc<Build> adhoc(std::string id, Build build)
{
    return Adhoc<Build>(std::move(id), std::move(build));
}

template<class Error, class Fn>
Error expect(Fn fn)
{
    try {
        fn();
    } catch (const Error &e) {
        return e;
    }
    std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": no exception\n";
    std::exit(1);
}

void negatives(const Hardware &cycle, std::ostream &log)
{
    const Hardware none;

    const auto duplicate = expect<ElaborationError>([&] {
        Elaborated::of(adhoc("dup", [](Design &d, const Hardware &) {
                           d.add<Head>("dup");
                           d.add<Head>("dup");
                       }),
                       none);
    });
    CHECK(duplicate.modules() == std::vector<std::string>({"dup"}));
    CHECK(std::string(duplicate.what()).find("duplicate module id 'dup'") != std::string::npos);
    CHECK(std::string(duplicate.what()).find("sdk_contract.cc:") != std::string::npos);
    log << "duplicate id: " << duplicate.what() << "\n";

    const auto drivers = expect<ElaborationError>([&] {
        Elaborated::of(adhoc("drivers", [](Design &d, const Hardware &) {
                           auto &a = d.add<Head>("a");
                           auto &b = d.add<Head>("b");
                           auto &c = d.add<Tail>("c");
                           d.connect(a.out_, c.in_, LinkSpec::wire(), DIOLLAMA_HW_HERE);
                           d.connect(b.out_, c.in_, LinkSpec::wire(), DIOLLAMA_HW_HERE);
                       }),
                       none);
    });
    CHECK(std::string(drivers.what()).find("multiple drivers for c.in") != std::string::npos);
    CHECK(drivers.modules() == std::vector<std::string>({"a", "b", "c"}));
    log << "multiple drivers: " << drivers.what() << "\n";

    const auto width = expect<ElaborationError>([&] {
        Elaborated::of(adhoc("width", [](Design &d, const Hardware &) {
                           auto &a = d.add<Head>("a", 2);
                           auto &c = d.add<Tail>("c");
                           d.connect(a.out_, c.in_, LinkSpec::wire(), DIOLLAMA_HW_HERE);
                       }),
                       none);
    });
    CHECK(std::string(width.what()).find("width mismatch: a.out int32 x 2 -> c.in int32 x 1") != std::string::npos);
    log << "width mismatch: " << width.what() << "\n";

    const auto loop = expect<ElaborationError>([&] { describe(*find_model("sdk-toy"), cycle); });
    CHECK(loop.modules() == std::vector<std::string>({"stage.0", "stage.1"}));
    CHECK(std::string(loop.what()).find("zero-cycle loop") != std::string::npos);
    CHECK(std::string(loop.what()).find("stage.0 -> stage.1 -> stage.0") != std::string::npos);
    log << "zero-cycle loop (cycle.json): " << loop.what() << "\n";

    Hardware fed;
    fed.set("feedback", true);
    fed.set("feedback", true);
    CHECK(fed.has("feedback") && fed.boolean("feedback"));
    const auto feedback = expect<HardwareError>([&] { fed.set("feedback", false); });
    CHECK(feedback.key() == "feedback");
    log << "conflicting hardware value: " << feedback.what() << "\n";
    Hardware loud = Hardware::parse(R"({"value_bits":32,"stages":2,"stage_latency":1,"stage_add":1,"fifo_depth":1,"feedback":true})");
    CHECK(Elaborated::of(*find_model("sdk-toy"), loud).links.size() == 4);
    log << "feedback over a latency-1 stage: accepted (4 links)\n";

    const auto undriven = expect<ElaborationError>([&] {
        Elaborated::of(adhoc("undriven", [](Design &d, const Hardware &) { d.add<Tail>("c"); }), none);
    });
    CHECK(std::string(undriven.what()).find("input c.in has no driver") != std::string::npos);
    log << "undriven input: " << undriven.what() << "\n";

    const auto missing = expect<HardwareError>([&] {
        Hardware partial = Hardware::parse(R"({"value_bits": 32})");
        describe(*find_model("sdk-toy"), partial);
    });
    CHECK(missing.key() == "stages");
    log << "missing hardware key: " << missing.what() << "\n";

    const auto overlap = expect<CommandError>([&] {
        CommandSpec spec = go();
        spec.fields      = {{"a", 1, 0, 8}, {"b", 1, 4, 8}};
        spec.validate();
    });
    CHECK(std::string(overlap.what()).find("GO.b at rs1[11:4] overlaps a at rs1[7:0]") != std::string::npos);
    log << "field overlap: " << overlap.what() << "\n";

    const auto wide = expect<CommandError>([&] {
        CommandSpec spec = go();
        spec.fields      = {{"a", 2, 60, 8}};
        spec.validate();
    });
    CHECK(std::string(wide.what()).find("within 64 bits") != std::string::npos);
    log << "field past bit 63: " << wide.what() << "\n";

    const auto taken = expect<CommandError>([&] {
        Elaborated::of(adhoc("taken", [](Design &d, const Hardware &) {
                           auto &a = d.add<Head>("a");
                           auto &c = d.add<Tail>("c");
                           d.connect(a.out_, c.in_, LinkSpec::wire(), DIOLLAMA_HW_HERE);
                           d.command(go(1), a, DIOLLAMA_HW_HERE);
                           CommandSpec other = go(1);
                           other.name        = "AGAIN";
                           d.command(other, a, DIOLLAMA_HW_HERE);
                       }),
                       none);
    });
    CHECK(std::string(taken.what()).find("funct7 1 of AGAIN is taken") != std::string::npos);
    log << "funct7 taken: " << taken.what() << "\n";

    CommandSpec spec = go();
    spec.fields      = {{"value", 1, 0, 32}, {"dst", 2, 0, 32}};
    const auto [rs1, rs2] = spec.encode({{"value", 7}, {"dst", 0x104}});
    npu::RawCommand raw;
    raw.rs1 = rs1;
    raw.rs2 = rs2;
    CHECK(spec.decode(raw) == std::vector<uint64_t>({7, 0x104}));
    const auto toobig = expect<CommandError>([&] { spec.encode({{"value", uint64_t{1} << 32}}); });
    log << "encode/decode roundtrip ok; " << toobig.what() << "\n";
    for (const auto *error : {&duplicate, &drivers, &width, &loop})
        CHECK(std::string(error->what()).find(".cc:") != std::string::npos);
    std::cout << "negatives: duplicate ID, multiple drivers, width mismatch and zero-cycle loop include source lines\n";
}

/* A type is its every part: fp16 and bf16 share a width and are different
 * types, spelled as the engine spells them (npu::float_name). */
void types(std::ostream &log)
{
    const auto mixed = expect<ElaborationError>([&] {
        Elaborated::of(adhoc("fp", [](Design &d, const Hardware &) {
                           auto &a = d.add<Head>("a", 1, Type::fp(5, 11));
                           auto &c = d.add<Tail>("c", Type::fp(8, 8));
                           d.connect(a.out_, c.in_, LinkSpec::wire(), DIOLLAMA_HW_HERE);
                       }),
                       Hardware());
    });
    CHECK(std::string(mixed.what()).find("width mismatch: a.out fp16 x 1 -> c.in bf16 x 1") != std::string::npos);
    log << "fp16 -> bf16: " << mixed.what() << "\n";

    CHECK(Type::fp(8, 24).text() == "fp32" && Type::fp(5, 11).text() == "fp16" && Type::fp(8, 8).text() == "bf16");
    CHECK(Type::fp(5, 4).text() == "fp5_4" && Type::parse("fp5_4") == Type::fp(5, 4));
    CHECK(Type::parse("bf16") == Type::fp(8, 8) && Type::parse("fp16") == Type::fp(npu::Precision::Fp16));
    CHECK(Type::parse("int8") == Type::integer(8) && Type::parse("bits12") == Type::raw(12));
    CHECK(Type::integer(32).text() == "int32" && Type::raw(12).text() == "bits12");
    CHECK(Type::fp(5, 11).bits == 16 && Type::fp(8, 8).bits == 16);
    CHECK(Type::fp(5, 11) != Type::fp(8, 8));
    CHECK(Type::integer(16) != Type::fp(5, 11) && Type::integer(16) != Type::raw(16));
    for (const char *bad : {"uint8", "int0", "int65", "fp0_4", "fp16x", "float", ""}) {
        const auto refused = expect<std::invalid_argument>([&] { Type::parse(bad); });
        log << "type '" << bad << "': " << refused.what() << "\n";
    }
    std::cout << "types: fp16 and bf16 are refused at a link by name; spellings round-trip; unsigned is not a type\n";
}

/* Hardware::from: a field whose legal range has no 0 (NpuConfig::validate) is
 * left out when it is 0, because the engine means 'not given' by it; a field
 * whose 0 is a legal value (dataflow Both, an integer element type, the PoTAL
 * queue flag) is always there. parse and set keep an explicit 0 as given. */
void hardware_zero(std::ostream &log)
{
    npu::NpuConfig g;
    const Hardware unset = Hardware::from(g);
    for (const char *key : {"dim", "input_bits", "array_output_bits", "accumulator_bits", "spad_banks",
                            "spad_bank_rows", "acc_banks", "acc_rows", "dma_max_bytes", "dma_bus_bits",
                            "isa_revision", "potal.index_queue_enabled"})
        CHECK(!unset.has(key));
    CHECK(unset.text("dataflow") == "both");
    CHECK(unset.text("precision") == "int8" && unset.text("array_output") == "int8" &&
          unset.text("accumulator") == "fp32");

    g.dim          = 16;
    g.dataflow     = npu::Dataflow::WeightStationary;
    g.precision    = npu::Precision::Fp16;
    g.array_output = npu::Precision{5, 4};
    g.isa_revision = npu::IsaRevision::GemminiAisaV1;
    g.potal        = npu::PoTALMetadataConfig{4, 8, false};
    const Hardware set = Hardware::from(g);
    CHECK(set.integer("dim") == 16 && set.integer("isa_revision") == 1 && !set.has("spad_banks"));
    CHECK(set.text("dataflow") == "ws" && set.text("precision") == "fp16" && set.text("array_output") == "fp5_4");
    CHECK(set.boolean("potal.index_queue_enabled") == false && set.integer("potal.scale_entries_per_column") == 4);

    const Hardware file = Hardware::parse(R"({"delay": 0, "mode": 0, "enabled": false})");
    CHECK(file.integer("delay") == 0 && file.integer("mode") == 0 && file.boolean("enabled") == false);
    Hardware given;
    given.set("delay", int64_t{0});
    CHECK(given.has("delay") && given.integer("delay") == 0);
    log << "hardware from an unset geometry: " << unset.canonical() << "\n";
    std::cout << "hardware: legal zeros (dataflow both, int8 types, potal flag false, explicit 0 in a file) read back; "
                 "fields with no legal 0 are absent when 0\n";
}

/* Two entries claiming one shared bank port at their edge go one after the
 * other; split read and write ports let them go together. */
void bank_ports()
{
    for (const bool shared : {true, false}) {
        auto model = adhoc(shared ? "ports-shared" : "ports-split", [shared](Design &d, const Hardware &) {
            struct Claim final : Module
            {
                Claim(std::string id, Access access, PortClass ports)
                    : Module(std::move(id), "Claim", DIOLLAMA_HW_HERE),
                      out_(out("out", Type::integer(32), 1, DIOLLAMA_HW_HERE))
                {
                    use(hw::use(0, BankPort{0, 0, 0, ports}, access));
                }
                Port &out_;
                void evaluate(Cycle &cycle) override
                {
                    if (const DecodedCommand *command = cycle.command())
                        cycle.emit(out_, Token{{1}, command->raw.command_id, 0, true});
                }
            };
            const PortClass ports = shared ? PortClass::Shared : PortClass::Split;
            auto &a = d.add<Claim>("a", Access::Read, ports);
            auto &b = d.add<Claim>("b", Access::Write, ports);
            auto &ta = d.add<Tail>("ta");
            auto &tb = d.add<Tail>("tb");
            d.connect(a.out_, ta.in_, LinkSpec::wire(), DIOLLAMA_HW_HERE);
            d.connect(b.out_, tb.in_, LinkSpec::wire(), DIOLLAMA_HW_HERE);
            CommandSpec first = go(1), second = go(2);
            second.name       = "GO2";
            d.command(first, a, DIOLLAMA_HW_HERE);
            d.command(second, b, DIOLLAMA_HW_HERE);
        });
        npu::StandaloneHost host(16, 1);
        Timing timing;
        timing.clock           = npu::Clock{1};
        timing.memory_capacity = 1;
        auto device = instantiate(model, Hardware(), host, timing);
        host.attach(*device);
        npu::RawCommand one, two;
        one.command_id  = 1;
        one.instruction = 1u << 25 | 0x7b;
        two.command_id  = 2;
        two.instruction = 2u << 25 | 0x7b;
        host.issue(one, 0);
        host.issue(two, 0);
        host.run();
        CHECK(host.faults.empty() && host.responses.size() == 2);
        CHECK(host.responses[0].when == 0);
        CHECK(host.responses[1].when == (shared ? 1 : 0));
        CHECK(device->quiescent());
    }
    std::cout << "bank ports: a shared port serializes two claims at one edge (0, 1); split ports do not (0, 0)\n";
}

/* One command drives every reader in the same pass, unlike bank_ports().
 * b asks for a second port before the contested one; c must still get it
 * when b loses. Only b retires the command. */
bool fanout()
{
    using Seen = std::map<std::string, std::vector<Tick>>;
    struct Reader final : Module
    {
        Reader(std::string name, Seen &seen, uint32_t ii)
            : Module(name, "Reader", DIOLLAMA_HW_HERE),
              input(in("in", Type::integer(32), 1, DIOLLAMA_HW_HERE)), ticks(seen[name])
        {
            set_timing(0, ii);
        }
        void claim(uint32_t bank, PortClass ports, Access access)
        {
            use(hw::use(0, BankPort{7, bank, 0, ports}, access));
        }
        void evaluate(Cycle &cycle) override
        {
            const auto &token = *cycle.input(input);
            CHECK(token.command_id == ticks.size() + 1);
            ticks.push_back(cycle.now());
            if (id() == "b")
                cycle.respond(token.command_id, token.lanes[0]);
        }
        Port &input;
        std::vector<Tick> &ticks;
    };

    bool passed = true;
    for (const std::string mode : {"shared", "split", "atomic", "wire", "fifo"}) {
        const bool wire = mode == "wire", fifo = mode == "fifo";
        const unsigned count = wire ? 2 : fifo ? 4 : 1;
        Seen seen;
        auto model = adhoc(mode, [&](Design &d, const Hardware &) {
            auto &s = d.add<Head>("s");
            auto &b = d.add<Reader>("b", seen, wire ? 3 : fifo ? 4 : 1);
            auto send = go(3);
            send.queue = count;
            d.command(send, s, DIOLLAMA_HW_HERE);
            const auto link = wire ? LinkSpec::wire() : LinkSpec::fifo(2);
            d.connect(s.out_, b.input, link, DIOLLAMA_HW_HERE);
            if (wire || fifo)
                return;
            auto &a = d.add<Reader>("a", seen, 1);
            d.connect(s.out_, a.input, link, DIOLLAMA_HW_HERE);
            const auto ports = mode == "split" ? PortClass::Split : PortClass::Shared;
            a.claim(2, ports, Access::Read);
            if (mode == "atomic") {
                auto &c = d.add<Reader>("c", seen, 1);
                d.connect(s.out_, c.input, link, DIOLLAMA_HW_HERE);
                b.claim(1, ports, Access::Read);
                c.claim(1, ports, Access::Write);
            }
            b.claim(2, ports, Access::Write);
        });
        npu::StandaloneHost host(64, 2);
        auto device = instantiate(model, {}, host, timing_for({}, 2));
        host.attach(*device);
        for (unsigned id = 1; id <= count; ++id)
            host.issue(toy_run(id, 0, 0), 0);
        host.run(wire ? 1 : 3);
        const auto next = device->next_event_tick();
        host.run(40);
        Seen expected;
        if (wire || fifo) {
            expected["b"] = wire ? std::vector<Tick>{0, 3} : std::vector<Tick>{1, 5, 9, 13};
            passed &= next == (wire ? 3 : 5) && device->diagnostic("sdk.stalls") == 1 &&
                      device->diagnostic("sdk.resumes") == 1;
        } else {
            expected["a"] = {1};
            expected["b"] = {mode == "split" ? Tick{1} : Tick{2}};
            if (mode == "atomic")
                expected["c"] = {1};
        }
        std::cout << mode << ":";
        for (const auto &[id, ticks] : seen)
            for (Tick tick : ticks)
                std::cout << " " << id << "@" << tick;
        std::cout << " next=" << next.value_or(0) << " replies=" << host.responses.size()
                  << " stalls/resumes=" << device->diagnostic("sdk.stalls") << "/"
                  << device->diagnostic("sdk.resumes") << "\n";
        passed &= seen == expected && host.faults.empty() && host.responses.size() == count && device->quiescent();
    }
    return passed;
}

void invalid_designs_and_numbers()
{
    bool passed = true;
    for (const bool reserved : {true, false}) {
        auto model = adhoc("invalid", [reserved](Design &d, const Hardware &) {
            auto &s = d.add<Head>(reserved ? "cpu" : "s");
            d.command(go(), s, DIOLLAMA_HW_HERE);
            if (!reserved) {
                auto other = go(2);
                other.name = "OTHER";
                other.queue = 3;
                d.command(other, s, DIOLLAMA_HW_HERE);
            }
        });
        npu::StandaloneHost host(64, 2);
        for (bool run : {false, true}) {
            std::cout << (run ? "instantiate" : "describe") << (reserved ? " cpu: " : " depths: ");
            try {
                if (run)
                    instantiate(model, {}, host, timing_for({}, 2));
                else
                    describe(model, {});
                std::cout << "unexpected success\n";
                passed = false;
            } catch (const ElaborationError &e) {
                CHECK(reserved && std::string(e.what()).find("reserved trace track") != std::string::npos);
                std::cout << e.what() << "\n";
            } catch (const CommandError &e) {
                CHECK(!reserved && std::string(e.what()).find("different queue depths") != std::string::npos);
                std::cout << e.what() << "\n";
            }
        }
    }
    for (const char *bad : {"02", "-00", "01.5", "00e2", "1.", "1e+", "+1", "-.1"}) {
        try {
            Hardware::parse(std::string("{\"x\":") + bad + "}");
            std::cout << "unexpected JSON success: " << bad << "\n";
            passed = false;
        } catch (const HardwareError &e) {
            CHECK(std::string(e.what()).find("JSON:") != std::string::npos);
        }
    }
    const auto valid = Hardware::parse(R"({"n":-0,"f":0.25,"e":0e+2})");
    CHECK(valid.integer("n") == 0 && std::get<double>(valid.value("f")) == 0.25 &&
          std::get<double>(valid.value("e")) == 0);
    CHECK(passed);
}

/* At each admission all earlier payloads must fit in each branch's
 * storage plus what that reader has actually consumed by this tick. */
bool sustained_fanout()
{
    using Times = std::vector<Tick>;
    struct Sender final : Module
    {
        Times &sent;
        Port &p = out("p", Type::integer(16), 1, DIOLLAMA_HW_HERE);
        Register<int> value{*this, 17};
        Sender(Times &times, uint32_t ii) : Module("s", "Sender", DIOLLAMA_HW_HERE), sent(times)
        {
            set_timing(0, ii);
        }
        void evaluate(Cycle &c) override
        {
            sent.push_back(c.now());
            value.write(value.read() + 1);
            c.emit(p, Token{{value.read()}, c.command()->raw.command_id});
        }
    };
    struct Reader final : Module
    {
        Times &seen;
        Port &q = in("q", Type::integer(16), 1, DIOLLAMA_HW_HERE);
        Reader(std::string name, Times &times, uint32_t ii)
            : Module(name, "Reader", DIOLLAMA_HW_HERE), seen(times)
        {
            set_timing(0, ii);
            use(hw::use(0, {7, 2, 0}, name == "a" ? Access::Read : Access::Write, 9));
        }
        void evaluate(Cycle &c) override
        {
            const auto &t = *c.input(q);
            CHECK(t.command_id == seen.size() + 1 && t.lanes[0] == int64_t(seen.size() + 17));
            seen.push_back(c.now());
            if (id() == "b")
                c.respond(t.command_id, t.lanes[0]);
        }
    };
    struct Burst { unsigned count, readers, depth, ii, sender_ii; };
    bool ok = true;
    for (const Burst burst : {Burst{6,2,2,1,1}, {48,3,1,5,1}, {48,4,4,7,2}, {48,3,0,3,1}, {48,3,2,4,3}}) {
        Times sent;
        std::vector<Times> seen(burst.readers);
        auto model = adhoc("burst", [&](Design &d, const Hardware &) {
            auto &s = d.add<Sender>(sent, burst.sender_ii);
            auto spec = go(3);
            spec.queue = burst.count;
            d.command(spec, s, DIOLLAMA_HW_HERE);
            for (unsigned j = 0; j < burst.readers; ++j) {
                auto &r = d.add<Reader>(std::string(1, 'a' + j), seen[j], j == 1 ? burst.ii : 1);
                auto link = !burst.depth ? LinkSpec::wire() :
                            burst.depth == 1 ? LinkSpec::reg() : LinkSpec::fifo(burst.depth);
                d.connect(s.p, r.q, link, DIOLLAMA_HW_HERE);
            }
        });
        npu::StandaloneHost host(64, 2);
        auto dev = instantiate(model, {}, host, timing_for({}, 2));
        host.attach(*dev);
        for (unsigned i = 1; i <= burst.count; ++i)
            host.issue(toy_run(i, 0, 0), 0);
        host.run(2000);
        bool valid = host.faults.empty() && dev->quiescent() && sent.size() == burst.count &&
                     host.responses.size() == burst.count &&
                     dev->diagnostic("sdk.stalls") == dev->diagnostic("sdk.resumes");
        std::vector<Tick> used;
        for (unsigned j = 0; j < burst.readers; ++j) {
            const auto &times = seen[j];
            valid &= times.size() == burst.count;
            for (unsigned i = 0; i < times.size() && i < sent.size(); ++i) {
                valid &= times[i] >= sent[i] + (burst.depth != 0);
                if (i)
                    valid &= times[i] >= times[i-1] + (j == 1 ? burst.ii : 1);
                if (i > burst.depth)
                    valid &= sent[i] >= times[i - burst.depth - 1];
                used.push_back(times[i]);
            }
        }
        std::sort(used.begin(), used.end());
        valid &= std::adjacent_find(used.begin(), used.end()) == used.end();
        for (unsigned i = 1; i < sent.size(); ++i)
            valid &= sent[i] >= sent[i-1] + burst.sender_ii;
        std::cout << "burst depth=" << burst.depth << " readers=" << burst.readers << " II=" << burst.ii
                  << " replies=" << host.responses.size() << " valid=" << valid << " first admissions:";
        for (unsigned i = 0; i < 6 && i < sent.size(); ++i)
            std::cout << " S" << 17+i << "@" << sent[i];
        std::cout << "\n";
        ok &= valid;
    }
    return ok;
}

void output_order()
{
    struct Output { bool fast; Tick ready; int64_t value; };
    using Events = std::vector<std::string>;
    struct Entry final : Module
    {
        Port &slow = out("slow", Type::integer(32), 1, DIOLLAMA_HW_HERE);
        Port &fast = out("fast", Type::integer(32), 1, DIOLLAMA_HW_HERE);
        std::vector<Output> outputs;
        Entry() : Module("entry", "Entry", DIOLLAMA_HW_HERE) {}
        void evaluate(Cycle &c) override
        {
            const auto id = c.command()->raw.command_id;
            if (id == 1)
                for (const auto &o : outputs)
                    c.emit_at(o.fast ? fast : slow, Token{{o.value}, id}, c.now() + o.ready);
            c.respond(id, id);
        }
    };
    struct Sink final : Module
    {
        Port &p = in("p", Type::integer(32), 1, DIOLLAMA_HW_HERE);
        Events &seen;
        Sink(std::string name, Events &events, unsigned ii)
            : Module(name, "Sink", DIOLLAMA_HW_HERE), seen(events) { set_timing(0, ii); }
        void evaluate(Cycle &c) override
        {
            const auto &t = *c.input(p);
            CHECK(t.command_id == 1);
            seen.push_back(id() + std::to_string(t.lanes[0]) + "@" + std::to_string(c.now()));
        }
    };
    auto check = [](std::vector<Output> outputs, LinkSpec link, Events expected, Tick second) {
        Events seen;
        auto model = adhoc("edges", [&](Design &d, const Hardware &) {
            auto &e = d.add<Entry>();
            e.outputs = outputs;
            d.connect(e.slow, d.add<Sink>("late", seen, 5).p, link, DIOLLAMA_HW_HERE);
            d.connect(e.fast, d.add<Sink>("early", seen, 1).p, LinkSpec::wire(), DIOLLAMA_HW_HERE);
            d.command(go(3), e, DIOLLAMA_HW_HERE);
        });
        npu::StandaloneHost host(64, 1);
        auto dev = instantiate(model, {}, host, timing_for({}, 4));
        host.attach(*dev);
        host.issue(toy_run(1, 0, 0), 0);
        host.issue(toy_run(2, 0, 0), 1);
        host.run(40);
        for (const auto &event : seen)
            std::cout << event << " ";
        std::cout << "admissions:";
        for (const auto &response : host.responses)
            std::cout << " " << response.when;
        std::cout << std::endl;
        CHECK(seen == expected && host.faults.empty() && dev->quiescent());
        CHECK(host.responses.size() == 2 && host.responses[1].when == second);
    };
    const auto wire = LinkSpec::wire();
    check({{false,9,1}, {true,2,2}}, wire, {"early2@2", "late1@9"}, 1);
    check({{true,2,2}, {false,9,1}}, wire, {"early2@2", "late1@9"}, 1);
    check({{false,2,1}, {true,2,2}}, wire, {"late1@2", "early2@2"}, 1);
    check({{true,2,2}, {false,2,1}}, wire, {"early2@2", "late1@2"}, 1);
    check({{false,9,1}, {false,2,2}}, wire, {"late1@9", "late2@14"}, 1);
    check({{false,0,1}, {false,1,2}, {true,2,3}}, wire, {"late1@0", "early3@2", "late2@5"}, 5);
    check({{false,0,1}, {false,0,2}, {false,1,3}, {true,2,4}}, LinkSpec::reg(),
          {"late1@1", "early4@2", "late2@6", "late3@11"}, 6);
}

bool port_sets()
{
    struct Claims final : Module
    {
        Claims(PortClass pc, Access second, unsigned offset) : Module("b", "Claims", DIOLLAMA_HW_HERE)
        {
            use(hw::use(0, {7,2,0,pc}, Access::Read, 8));
            use(hw::use(offset, {7,2,0,pc}, second, 9));
        }
        void evaluate(Cycle &c) override { c.respond(c.command()->raw.command_id, 99); }
    };
    bool ok = true;
    for (auto pc : {PortClass::Shared, PortClass::Split})
        for (auto access : {Access::Read, Access::Write, Access::ReadModifyWrite})
            for (unsigned offset : {0u, 1u}) {
                auto model = adhoc("claims", [&](Design &d, const Hardware &) {
                    d.command(go(3), d.add<Claims>(pc, access, offset), DIOLLAMA_HW_HERE);
                });
                const bool legal = offset || (pc == PortClass::Split && access == Access::Write);
                npu::StandaloneHost host(64, 2);
                for (bool execute : {false, true}) {
                    try {
                        if (execute) {
                            auto dev = instantiate(model, {}, host, timing_for({}, 2));
                            host.attach(*dev);
                            host.issue(toy_run(1, 0, 0), 0);
                            host.run(8);
                            CHECK(host.responses.size() == 1 && dev->quiescent());
                        } else {
                            describe(model, {});
                        }
                        if (!legal)
                            std::cout << "unexpected port grant: shared=" << (pc == PortClass::Shared)
                                      << " second=" << int(access) << " execute=" << execute << "\n";
                        ok &= legal;
                    } catch (const ElaborationError &error) {
                        CHECK(!legal && error.modules() == std::vector<std::string>{"b"});
                    }
                }
            }
    return ok;
}

bool fault_atomicity()
{
    struct Broken final : Module
    {
        int mode;
        Port &p = out("p", Type::integer(32), 1, DIOLLAMA_HW_HERE);
        explicit Broken(int m) : Module("broken", "Broken", DIOLLAMA_HW_HERE), mode(m) {}
        void evaluate(Cycle &c) override
        {
            if (mode == 4)
                c.request({npu::MemoryOp::Read, 0, 1, {}, 1});
            else
                complete(c);
        }
        void on_memory(Cycle &c, const npu::MemoryResponse &) override { complete(c); }
        void complete(Cycle &c)
        {
            if (mode == 1)
                c.emit_at(p, Token{{17}, 1}, c.now()-1);
            if (mode == 2)
                c.retire(1);
            else
                c.respond(1, 99);
            c.request({npu::MemoryOp::Write, 0, 1, {42}, 1});
            if (mode == 3)
                c.retire(1);
            else if (mode != 1)
                c.emit_at(p, Token{{17}, 1}, c.now()-1);
        }
    };
    bool ok = true;
    for (int mode : {0,1,2,3,4}) {
        auto model = adhoc("broken", [&](Design &d, const Hardware &) {
            d.command(go(3), d.add<Broken>(mode), DIOLLAMA_HW_HERE);
        });
        npu::StandaloneHost host(64, 2);
        Spans trace;
        auto dev = instantiate(model, {}, host, timing_for({}, 2));
        host.attach(*dev);
        dev->set_trace(&trace);
        host.issue(toy_run(1, 0, 0), 1);
        host.run(12);
        std::cout << "fault mode=" << mode << " replies=" << host.responses.size() << " retired=" << trace.retired
                  << " memory=" << word_at(host, 0) << " faults=" << host.faults.size() << "\n";
        ok &= host.faults.size() == 1 && host.faults.front().command_id == 1 && host.responses.empty() &&
              trace.retired == 0 && !word_at(host, 0) && dev->quiescent();
    }
    return ok;
}

bool scalar_parsing()
{
    bool ok = true;
    for (const char *bad : {R"(\udc00)", R"(\udfff)", R"(\ud800)", R"(\ud800\u0041)", R"(\udc00\ud800)",
                            "\x80", "\xc0\x80", "\xe0\x80\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xf0\x90"}) {
        try {
            Hardware::parse(std::string("{\"x\":\"") + bad + "\"}");
            std::cout << "unexpected Unicode success, first byte=" << unsigned(uint8_t(*bad)) << "\n";
            ok = false;
        } catch (const HardwareError &) {}
    }
    CHECK(Hardware::parse(R"({"x":"\ud83d\ude00"})").text("x") == "\xf0\x9f\x98\x80");
    for (const char *bad : {"fp-1_4", "fp+5_4", "fp 5_4", "fp5_-1", "fp5_+4", "fp5_ 4", "fp5_0",
                            "fp5_60", "fp9999999999999999_4", "fp5_4x", "fp_5", "fp4_"}) {
        try {
            const auto parsed = Type::parse(bad);
            std::cout << "unexpected FP success " << bad << " -> " << parsed.text() << "\n";
            ok = false;
        } catch (const std::invalid_argument &) {}
    }
    for (unsigned e = 2; e <= 8; ++e)
        for (unsigned s = 2; s <= 24; ++s)
            CHECK(Type::parse("fp" + std::to_string(e) + "_" + std::to_string(s)) == Type::fp(e,s));
    CHECK(Type::parse("fp11_53") == Type::fp(11,53));
    return ok;
}

/* A register read during an edge shows the value the previous edge left. */
void registers()
{
    struct Counter final : Module
    {
        Counter() : Module("count", "Counter", DIOLLAMA_HW_HERE), seen_(*this, 0) {}
        Register<int64_t> seen_;
        void evaluate(Cycle &cycle) override
        {
            const DecodedCommand *command = cycle.command();
            if (!command)
                return;
            const int64_t before = seen_.read();
            seen_.write(before + 1);
            if (seen_.read() != before)
                cycle.fault("register changed within the edge");
            cycle.respond(command->raw.command_id, uint64_t(before));
        }
    };
    auto model = adhoc("registers", [](Design &d, const Hardware &) {
        auto &count = d.add<Counter>();
        d.command(go(), count, DIOLLAMA_HW_HERE);
    });
    npu::StandaloneHost host(16, 1);
    Timing timing;
    timing.clock           = npu::Clock{1};
    timing.memory_capacity = 1;
    auto device = instantiate(model, Hardware(), host, timing);
    host.attach(*device);
    for (uint64_t id = 1; id <= 3; ++id) {
        npu::RawCommand command;
        command.command_id  = id;
        command.instruction = 1u << 25 | 0x7b;
        host.issue(command, 0);
    }
    host.run();
    CHECK(host.faults.empty() && host.responses.size() == 3);
    for (std::size_t i = 0; i < 3; ++i)
        CHECK(host.responses[i].when == npu::Tick(i) && host.responses[i].value == i);
    std::cout << "registers: three commands at edges 0,1,2 read 0,1,2 and never their own write\n";
}

/* The two reads return together. Only the byte 18 writes the register;
 * neither the other callback nor a command on that edge may see it. */
void dma_edges()
{
    enum class Gate { Open, BothReplies, Committed };
    struct Unit final : Module
    {
        Gate gate;
        Register<int> value{*this, 16};
        std::vector<int> bytes;
        std::vector<Tick> arrivals;
        bool started = false;

        explicit Unit(Gate g) : Module("dma", "Unit", DIOLLAMA_HW_HERE), gate(g) {}
        bool admits(const Cycle &) const override
        {
            return !started || gate == Gate::Open ||
                   (gate == Gate::BothReplies ? bytes.size() == 2 : value.read() == 18);
        }
        void evaluate(Cycle &c) override
        {
            const auto id = c.command()->raw.command_id;
            if (id == 1) {
                started = true;
                value.write(17);
                for (unsigned address : {0u, 1u})
                    CHECK(c.request({npu::MemoryOp::Read, address, 1, {}, id}));
            } else {
                c.respond(id, value.read());
            }
        }
        void on_memory(Cycle &c, const npu::MemoryResponse &response) override
        {
            arrivals.push_back(c.now());
            bytes.push_back(response.data.at(0));
            if (bytes.back() == 18)
                value.write(18);
            CHECK(value.read() == 17);
            if (bytes.size() == 2)
                c.respond(1, value.read());
        }
    };

    struct Case { Tick period, latency, edge; };
    for (Case test : {Case{1, 2, 2}, {3, 2, 3}, {3, 3, 3}, {3, 4, 6}})
        for (Gate gate : {Gate::BothReplies, Gate::Committed, Gate::Open})
            for (int first : {18, 0}) {
                Unit *unit = nullptr;
                auto model = adhoc("dma", [&](Design &d, const Hardware &) {
                    unit = &d.add<Unit>(gate);
                    d.command(go(3), *unit, DIOLLAMA_HW_HERE);
                });
                npu::StandaloneHost host(64, test.latency);
                auto dev = instantiate(model, {}, host, Timing{npu::Clock{test.period}, 2, {}});
                host.attach(*dev);
                host.write_bytes(0, {uint8_t(first), uint8_t(18 - first)});
                host.issue(toy_run(1, 0, 0), 0);
                // With an open gate, issue before the same-tick MemoryDone events.
                const Tick at = gate == Gate::Open ? test.edge : 0;
                host.issue(toy_run(2, 0, 0), at);
                host.issue(toy_run(3, 0, 0), at);
                host.run(test.edge - 1);
                CHECK(unit->arrivals.empty() && host.responses.empty() && !dev->quiescent());
                host.run(40);
                CHECK(host.faults.empty() && dev->quiescent() && !dev->next_event_tick());
                CHECK(unit->arrivals == std::vector<Tick>({test.edge, test.edge}));
                CHECK(unit->bytes == std::vector<int>({first, 18 - first}));
                const Tick second = test.edge + (gate == Gate::Committed ? test.period : 0);
                if (gate != Gate::Open) {
                    CHECK(host.unstalls == std::vector<Tick>{second});
                    CHECK(host.accepts == std::vector<Tick>({0, 0, second}));
                }
                CHECK(host.responses.size() == 3);
                const bool eval_first = gate == Gate::Open && test.latency == test.edge;
                const auto &one = host.responses[eval_first ? 1 : 0];
                const auto &two = host.responses[eval_first ? 0 : 1];
                const auto &three = host.responses[2];
                CHECK(one.command_id == 1 && one.when == test.edge && one.value == 17);
                CHECK(two.command_id == 2 && two.when == second && two.value == (second == test.edge ? 17u : 18u));
                CHECK(three.command_id == 3 && three.when == second + test.period && three.value == 18);
            }
    std::cout << "DMA: 24 cases, both callback orders, old value throughout edge, one release per stall\n";
}

/* A1 waits for DMA, A2 fills its queue, and A3 stalls on the same
 * queue under another opcode. B5 drains earlier but cannot free A. */
void entry_queue_retry()
{
    struct Entry final : Module
    {
        bool busy = false;
        explicit Entry(std::string name) : Module(name, "Entry", DIOLLAMA_HW_HERE) {}
        bool admits(const Cycle &) const override { return !busy; }
        void evaluate(Cycle &c) override
        {
            const auto id = c.command()->raw.command_id;
            if (id == 1) {
                busy = true;
                CHECK(c.request({npu::MemoryOp::Read, 0, 1, {}, id}));
            } else {
                c.respond(id, id);
            }
        }
        void on_memory(Cycle &c, const npu::MemoryResponse &) override
        {
            busy = false;
            c.respond(1, 1);
        }
    };
    auto model = adhoc("entries", [](Design &d, const Hardware &) {
        auto &a = d.add<Entry>("a");
        d.command(go(1), a, DIOLLAMA_HW_HERE);
        d.command({"OTHER", 2, {}, 2, true}, d.add<Entry>("b"), DIOLLAMA_HW_HERE);
        d.command({"AGAIN", 3, {}, 1, true}, a, DIOLLAMA_HW_HERE);
    });
    for (Tick period : {1, 3})
        for (unsigned extra : {0, 1, 2}) {
            npu::StandaloneHost host(64, 5);
            auto dev = instantiate(model, {}, host, Timing{npu::Clock{period}, 2, {}});
            host.attach(*dev);
            auto issue = [&](unsigned id, unsigned funct) {
                npu::RawCommand cmd{};
                cmd.command_id  = id;
                cmd.instruction = funct << 25 | 0x7b;
                host.issue(cmd, 0);
            };
            for (unsigned i = 0; i < extra; ++i)
                issue(4 + i, 2);
            issue(1, 1);
            issue(2, 1);
            issue(3, 3);
            host.run(60);

            const Tick edge = period == 1 ? 5 : 6;
            CHECK(host.unstalls == std::vector<Tick>{edge});
            std::vector<Tick> accepted(extra + 2, 0);
            accepted.push_back(edge);
            CHECK(host.accepts == accepted);
            CHECK(host.responses.size() == extra + 3);
            for (unsigned i = 0; i < extra + 3; ++i) {
                const unsigned id = i < extra ? 4 + i : i - extra + 1;
                const Tick when = i < extra ? i * period : edge + (id == 3 ? period : 0);
                const auto &r = host.responses[i];
                CHECK(r.command_id == id && r.value == id && r.when == when);
            }
            CHECK(host.faults.empty() && dev->quiescent() && !dev->next_event_tick());
        }
    std::cout << "entry queues: only the stalled queue releases the host, even across opcodes\n";
}

void describe_binary(const std::string &binary, const std::string &toy_path, const std::string &cycle_path,
                     const std::string &expected, std::ostream &log)
{
    const std::string quoted = "'" + binary + "'";
    const Run first  = run_command(quoted + " --profile sdk-toy --hardware '" + toy_path + "'");
    const Run second = run_command(quoted + " --profile sdk-toy --hardware '" + toy_path + "'");
    CHECK(first.status == 0 && second.status == 0);
    CHECK(first.output == second.output);
    CHECK(first.output == expected);
    const Run bad = run_command(quoted + " --profile sdk-toy --hardware '" + cycle_path + "'");
    CHECK(bad.status != 0);
    CHECK(bad.output.find("stage.0") != std::string::npos && bad.output.find("stage.1") != std::string::npos);
    CHECK(bad.output.find("zero-cycle loop") != std::string::npos);
    log << "dio-describe cycle.json exit " << bad.status << ":\n" << bad.output;
    const Run unknown = run_command(quoted + " --profile no-such --hardware '" + toy_path + "'");
    CHECK(unknown.status == 2 && unknown.output.find("no SDK model 'no-such'") != std::string::npos);
    log << "dio-describe unknown profile exit " << unknown.status << ": " << unknown.output;
    std::cout << "dio-describe: two runs of toy.json are byte-identical and equal the in-process output; "
                 "cycle.json exits " << bad.status << " naming stage.0 and stage.1\n";
}

} // anonymous namespace

int main(int argc, char **argv)
{
    if (argc >= 3 && std::string(argv[1]) == "--faulty")
        return faulty(Hardware::parse(slurp(argv[2])));
    if (argc < 3) {
        std::cerr << "usage: sdk_contract TOY.json CYCLE.json [DIO_DESCRIBE]\n";
        return 64;
    }
    const std::string toy_path = argv[1], cycle_path = argv[2];
    const Hardware    toy   = Hardware::parse(slurp(toy_path));
    const Hardware    cycle = Hardware::parse(slurp(cycle_path));

    registration();
    const std::string graph = describe_in_process(toy);
    pipeline(toy);
    backpressure(toy);

    const Run self = run_command("'" + std::string(argv[0]) + "' --faulty '" + toy_path + "'");
    CHECK(self.status == 3);
    CHECK(self.output.find("FAULT at tick 1") != std::string::npos);
    std::cout << "faulty: a module completing in the past faults at tick 1, no response, exit " << self.status
              << "\n";

    std::ostringstream log;
    negatives(cycle, log);
    types(log);
    hardware_zero(log);
    bank_ports();
    registers();
    dma_edges();
    entry_queue_retry();
    output_order();
    const bool fanout_ok = fanout();
    invalid_designs_and_numbers();
    CHECK(fanout_ok);
    bool valid = sustained_fanout();
    valid &= port_sets();
    valid &= fault_atomicity();
    valid &= scalar_parsing();
    CHECK(valid);
    if (argc >= 4)
        describe_binary(argv[3], toy_path, cycle_path, graph, log);

    std::cout << "--- refusals ---\n" << log.str();
    std::cout << "SDK_CONTRACT_PASS\n";
    return 0;
}
