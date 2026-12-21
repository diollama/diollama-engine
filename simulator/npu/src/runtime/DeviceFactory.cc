#include "npu/runtime/DeviceFactory.h"

#include <stdexcept>

namespace diollama::npu
{

namespace gemmini { void register_profile(DeviceFactory &); }

DeviceFactory::DeviceFactory()
{
    /* An explicit reference also pulls the registration out of static archives. */
    gemmini::register_profile(*this);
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
    if (!profiles_.emplace(name, profile).second)
        throw std::invalid_argument("duplicate NPU profile: " + name);
}

std::unique_ptr<Device> DeviceFactory::create(const std::string &name, HostInterface interface,
                                               DeviceHost &host, const ProfileConfig &config,
                                               const ProfileTiming &timing) const
{
    const auto it = profiles_.find(name);
    if (it == profiles_.end()) {
        std::string names;
        for (const auto &entry : profiles_)
            names += " " + entry.first;
        throw std::invalid_argument("unknown NPU profile '" + name + "'; registered:" + names);
    }
    const auto &profile = it->second;
    if (profile.interface != interface)
        throw std::invalid_argument("incompatible host interface for NPU profile: " + name);
    return profile.construct(host, profile.configure(config), timing);
}

} // namespace diollama::npu
