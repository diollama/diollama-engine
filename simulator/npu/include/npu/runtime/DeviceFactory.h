#pragma once

#include <any>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>

#include "npu/Device.h"
#include "npu/NpuConfig.h"

namespace diollama::npu
{

enum class HostInterface { RoCC, MMIO };

using ProfileEdge = std::pair<std::string, std::string>;

struct ProfileCapabilities
{
    HostInterface interface;
    std::set<ProfileEdge> edges{};
    bool floats = false; // and not integers alone
    bool command_extensions = false;
    // A command-only addition leaves every legacy event unchanged; its
    // idle trace still declares a track. The base gate compares both.
    struct AdditiveTrack {
        uint32_t dim;
        std::string name;
    };
    std::optional<AdditiveTrack> additive_track{};
};

/* The binary ABI supplies typed fields. Text options, when present, are
 * parsed by the selected profile before it validates the geometry. */
struct ProfileConfig
{
    NpuConfig geometry;
    std::optional<std::string_view> precision;
    std::optional<std::string_view> dataflow;
};

using ProfileTiming = std::any;

struct DeviceProfile
{
    ProfileCapabilities capabilities;
    NpuConfig (*configure)(const ProfileConfig &);
    std::function<std::unique_ptr<Device>(DeviceHost &, const NpuConfig &, const ProfileTiming &)>
        construct;
};

class DeviceFactory
{
public:
    static DeviceFactory &instance();

    /* Register during startup, before hosts start creating devices. */
    void add(const std::string &name, DeviceProfile profile);
    const DeviceProfile &profile(const std::string &name) const;
    std::unique_ptr<Device> create(const std::string &name, HostInterface interface,
                                   DeviceHost &host, const ProfileConfig &config,
                                   const ProfileTiming &timing) const;

private:
    DeviceFactory();
    std::map<std::string, DeviceProfile> profiles_;
};

void register_builtin_profiles(DeviceFactory &factory);

} // namespace diollama::npu
