/*
 * dio-describe - print the structure of a registered SDK model as JSON.
 *
 *   dio-describe --profile ID --hardware FILE [--timing FILE]
 *   dio-describe --list
 *
 * The output is what Studio draws and what a build records as
 * architecture.json: schemaVersion, profile, profileVersion, sdkVersion,
 * hardwareDigest, the hardware values, then modules, ports, links and
 * commands in a fixed order. Equal inputs give equal bytes. Source paths
 * are relative to the engine root or null. Exit 0 on success, 2 when the
 * model refuses the hardware (the message names the module), 64 on usage.
 */
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "diollama/hw/Model.h"

namespace
{

int usage(const char *why)
{
    if (why)
        std::cerr << "dio-describe: " << why << "\n";
    std::cerr << "usage: dio-describe --profile ID --hardware FILE [--timing FILE]\n"
                 "       dio-describe --list\n"
                 "Gemmini timing: flat JSON with clock (ticks), memory_capacity and host parameters.\n"
                 "Without it, host inputs are marked \"host\" and dependent PE latency is null.\n"
                 "JSON: {schemaVersion, profile, profileVersion, sdkVersion, hardwareDigest, hardware,\n"
                 "       modules[{id, kind, coordinate, latency, ii, source{path,line}|null, parameters[], uses[]}],\n"
                 "       ports[{module, name, direction, type, bits, lanes}],\n"
                 "       links[{from, to, type, bits, lanes, kind, depth, latency, ii, source}],\n"
                 "       commands[{name, funct7, entry, queue, responds, fields[{name, reg, low, width}], source}],\n"
                 "       evaluationOrder[]}\n";
    return 64;
}

} // anonymous namespace

int main(int argc, char **argv)
{
    std::string profile, hardware, timing;
    bool list = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--list") {
            list = true;
        } else if (arg == "--help" || arg == "-h") {
            usage(nullptr);
            return 0;
        } else if ((arg == "--profile" || arg == "--hardware" || arg == "--timing") && i + 1 < argc) {
            (arg == "--profile" ? profile : arg == "--hardware" ? hardware : timing) = argv[++i];
        } else {
            return usage(("unknown or incomplete option " + arg).c_str());
        }
    }

    if (list) {
        for (const auto &id : diollama::hw::model_ids())
            std::cout << id << "\n";
        return 0;
    }
    if (profile.empty() || hardware.empty())
        return usage("--profile and --hardware are required");

    const diollama::hw::Model *model = diollama::hw::find_model(profile);
    if (!model) {
        std::cerr << "dio-describe: no SDK model '" << profile << "'; registered:";
        for (const auto &id : diollama::hw::model_ids())
            std::cerr << " " << id;
        std::cerr << "\n";
        return 2;
    }

    std::ifstream file(hardware, std::ios::binary);
    if (!file) {
        std::cerr << "dio-describe: cannot read " << hardware << ": " << std::strerror(errno) << "\n";
        return 2;
    }
    std::stringstream bytes;
    bytes << file.rdbuf();

    try {
        using namespace diollama::hw;
        Timing host;
        if (!timing.empty()) {
            std::ifstream input(timing);
            if (!input)
                throw std::invalid_argument("cannot read timing " + timing);
            std::ostringstream text;
            text << input.rdbuf();
            auto values = Hardware::parse(text.str());
            auto period = values.integer("clock");
            if (period < 0)
                throw std::invalid_argument("negative clock period");
            host.clock.period = period;
            host.memory_capacity = values.integer("memory_capacity");
            host.parameters = values.values();
            host.parameters.erase("clock");
            host.parameters.erase("memory_capacity");
        }
        std::cout << describe(*model, Hardware::parse(bytes.str()), timing.empty() ? nullptr : &host);
    } catch (const diollama::hw::ElaborationError &e) {
        std::cerr << "dio-describe: " << profile << " refuses this hardware: " << e.what() << "\n";
        if (!e.modules().empty()) {
            std::cerr << "modules:";
            for (const auto &id : e.modules())
                std::cerr << " " << id;
            std::cerr << "\n";
        }
        return 2;
    } catch (const std::exception &e) {
        std::cerr << "dio-describe: " << e.what() << "\n";
        return 2;
    }
    return 0;
}
