#include "npu/runtime/DeviceFactory.h"

#include <stdexcept>

namespace diollama::npu
{

DeviceFactory::DeviceFactory()
{
    /* An explicit reference also pulls the registration out of static archives. */
    register_builtin_profiles(*this);
}

DeviceFactory &DeviceFactory::instance()
{
    static DeviceFactory factory;
    return factory;
}

void DeviceFactory::add(const std::string &name, DeviceProfile profile)
{
    if (name.empty() || !profile.configure || !profile.construct)
        throw std::invalid_argument("invalid NPU profile registration: " + name);
    if (profile.capabilities.interface != HostInterface::RoCC)
        throw std::invalid_argument("unsupported host interface MMIO for NPU profile: " + name);
    if (!profiles_.emplace(name, std::move(profile)).second)
        throw std::invalid_argument("duplicate NPU profile: " + name);
}

const DeviceProfile &DeviceFactory::profile(const std::string &name) const
{
    const auto it = profiles_.find(name);
    if (it == profiles_.end()) {
        std::string names;
        for (const auto &entry : profiles_)
            names += " " + entry.first;
        throw std::invalid_argument("unknown NPU profile '" + name + "'; registered:" + names);
    }
    return it->second;
}

std::unique_ptr<Device> DeviceFactory::create(const std::string &name, HostInterface interface,
                                              DeviceHost &host, const ProfileConfig &config,
                                              const ProfileTiming &timing) const
{
    const auto &selected = profile(name);
    const auto &caps = selected.capabilities;
    if (caps.interface != interface)
        throw std::invalid_argument("incompatible host interface for NPU profile: " + name);
    const auto geometry = selected.configure(config);
    if (!caps.precisions.empty() && !caps.precisions.count(geometry.precision))
        throw std::invalid_argument("unsupported precision for NPU profile: " + name);
    return selected.construct(host, geometry, timing);
}

} // namespace diollama::npu
