#pragma once

#include "diollama/hw/Model.h"
#include "npu/profiles/gemmini/GemminiDevice.h"
#include <set>

namespace diollama::npu::gemmini::examples
{
// Native controllers, not a second token pipeline. The assembly owns the
// per-device operations; the graph and the device use that same assembly.
struct Native : hw::Module
{
    using Module::Module;
    using Module::defer_latency;
    using Module::in;
    using Module::out;
    using Module::parameter;
    using Module::set_coordinate;
    using Module::set_timing;

    void evaluate(hw::Cycle &cycle) final { cycle.fault("native module requires GemminiDevice"); }
};

// Only typed reads consume inputs. Copying a value to the graph is not a read.
class Inputs
{
public:
    explicit Inputs(const hw::Hardware &hardware) : hardware_(hardware)
    {
        for (const auto &entry : hardware.values())
            unread.insert(entry.first);
    }
    bool has(const char *key) const { return hardware_.has(key); }
    int64_t integer(const char *key) { unread.erase(key); return hardware_.integer(key); }
    bool boolean(const char *key) { unread.erase(key); return hardware_.boolean(key); }
    std::string text(const char *key) { unread.erase(key); return hardware_.text(key); }

    std::set<std::string> unread;

private:
    const hw::Hardware &hardware_;
};

struct Assembly final : Native
{
    Assembly(Inputs &hardware);
    NpuConfig config;
    std::optional<GemminiSetup> setup;
    std::shared_ptr<GeneratedProfile> additions;
    hw::Source pe_source{"simulator/npu/src/profiles/gemmini/ExecuteController.cc", 439};
    hw::Source bank_source{"simulator/npu/src/profiles/gemmini/LocalPorts.cc", 10};
    hw::Source shift_source{};
    std::optional<hw::CommandSpec> shift;
};

using Customize = void (*)(Assembly &, Inputs &);
void round_pe(Assembly &, Inputs &);
void interleave(Assembly &, Inputs &);
void shift_command(Assembly &, Inputs &);
void connect(hw::Design &, Assembly &, const hw::Hardware &);
void register_examples(DeviceFactory &, DeviceProfile);
}
