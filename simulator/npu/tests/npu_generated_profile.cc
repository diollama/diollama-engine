#include "npu/StandaloneHost.h"
#include "npu/ChromeTrace.h"
#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/GeneratedProfile.h"

#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace diollama::npu;
using namespace diollama::npu::gemmini;

template<class F>
static void rejects(const char *reason, F operation)
{
    try {
        operation();
    } catch (const std::invalid_argument &error) {
        if (std::string_view(error.what()).find(reason) == std::string_view::npos)
            throw;
        std::cout << error.what() << '\n';
        return;
    }
    throw std::runtime_error(std::string("expected rejection: ") + reason);
}

int main()
{
    auto &factory = DeviceFactory::instance();
    auto incompatible = factory.profile("gemmini");
    incompatible.capabilities.interface = HostInterface::MMIO;
    rejects("MMIO", [&] { factory.add("invalid", incompatible); });
    rejects("unknown NPU profile", [&] { factory.profile("invalid"); });

    GeneratedProfile design;
    design.units.insert("shift");
    design.descriptors.emplace(64, GeneratedProfile::Descriptor{"SHIFT", "shift"});
    design.edges.emplace(ProfileEdge{"mesh.resp", "acc.write"}, "shift");
    register_generated(factory, "example", design);
    rejects("duplicate", [&] { register_generated(factory, "example", {}); });
    design.edges.emplace(ProfileEdge{"mesh.resp", "mesh.a"}, "shift");
    rejects("unsupported edge", [&] { register_generated(factory, "invalid", design); });
    design.edges.clear();
    design.descriptors[2] = {"OVERRIDE_MVIN", "shift"};
    rejects("funct7", [&] { register_generated(factory, "invalid", design); });

    StandaloneHost host(64, 1);
    ProfileConfig config;
    auto &c = config.geometry;
    c.input_bits = 8;
    c.array_output_bits = 20;
    c.accumulator_bits = 32;
    c.dim = 16;
    c.spad_banks = 4;
    c.spad_bank_rows = 4096;
    c.acc_banks = 2;
    c.acc_rows = 1024;
    c.dma_max_bytes = 64;
    c.dma_bus_bits = 128;
    GemminiTiming timing;
    timing.clock = Clock{1};
    timing.rs_entries_load = timing.rs_entries_execute = timing.rs_entries_store = 1;
    timing.dma_requests_in_flight = timing.ex_in_flight = 1;

    auto make = [&](const char *name) {
        return factory.create(name, HostInterface::RoCC, host, config, timing);
    };
    auto generated = make("gemmini@example");
    auto original = make("gemmini");
    std::ostringstream json;
    ChromeTraceWriter writer(json, 1);
    generated->set_trace(&writer);
    rejects("tid 5 reserved for DMA", [&] { writer.track({1, 5, "bad", false}); });
    rejects("duplicate NPU track", [&] { writer.track({1, 6, "duplicate", false}); });
    /* Rows of one command that touch or overlap are one slice; a gap or another command ends it. */
    writer.span({"shift", 10, 12, 1, 0});
    writer.span({"shift", 11, 13, 1, 0});
    writer.span({"shift", 13, 15, 1, 0});
    writer.span({"shift", 16, 18, 1, 0});
    writer.span({"shift", 17, 19, 2, 0});
    writer.finish();
    for (const char *slice : {R"("ts":10.000000,"dur":5.000000,"args":{"command_id":1,"parent_id":0,"rows":3})",
                              R"("ts":16.000000,"dur":2.000000,"args":{"command_id":1,"parent_id":0,"rows":1})",
                              R"("ts":17.000000,"dur":2.000000,"args":{"command_id":2,"parent_id":0,"rows":1})"})
        if (json.str().find(slice) == std::string::npos)
            throw std::runtime_error(std::string("missing slice ") + slice + " in " + json.str());
    if (json.str().find("\"name\":\"shift\",\"unit_id\":0,\"kind\":\"stage\"") == std::string::npos)
        throw std::runtime_error("unused generated track missing from trace");
    const auto *data = dynamic_cast<GemminiDevice &>(*generated).extensions();
    if (!data || data->descriptors.size() != 1 || data->descriptors.at(64).name != "SHIFT" ||
        !data->units.count("shift") || data->edges.find({"mesh.resp", "acc.write"})->second != "shift")
        throw std::runtime_error("generated device lost its registered extensions");
    if (dynamic_cast<GemminiDevice &>(*original).extensions())
        throw std::runtime_error("extensions leaked into the default profile");

    GeneratedProfile sized;
    sized.check = [](const NpuConfig &geometry) {
        if (geometry.dim != 32)
            throw std::invalid_argument("compiled for DIM 32");
    };
    register_generated(factory, "sized", sized);
    rejects("compiled for DIM 32", [&] { make("gemmini@sized"); });
    c.dim = 32;
    if (!make("gemmini@sized"))
        throw std::runtime_error("matching geometry refused");
    c.dim = 16;

    auto restricted = factory.profile("gemmini@example");
    restricted.capabilities.floats = false;
    restricted.configure = [](const ProfileConfig &options) {
        NpuConfig fp = options.geometry;
        fp.precision = Precision::Fp32;
        return fp;
    };
    factory.add("integers-only", restricted);
    rejects("precision", [&] { make("integers-only"); });
}
