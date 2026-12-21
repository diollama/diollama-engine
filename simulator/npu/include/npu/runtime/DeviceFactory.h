#pragma once

#include <any>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "npu/Device.h"
#include "npu/NpuConfig.h"

namespace diollama::npu
{

enum class HostInterface { RoCC };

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
    HostInterface interface;
    NpuConfig (*configure)(const ProfileConfig &);
    std::unique_ptr<Device> (*construct)(DeviceHost &, const NpuConfig &, const ProfileTiming &);
};

class DeviceFactory
{
public:
    static DeviceFactory &instance();

    /* Register during startup, before hosts start creating devices. */
    void add(const std::string &name, DeviceProfile profile);
    std::unique_ptr<Device> create(const std::string &name, HostInterface interface,
                                   DeviceHost &host, const ProfileConfig &config,
                                   const ProfileTiming &timing) const;

private:
    DeviceFactory();
    std::map<std::string, DeviceProfile> profiles_;
};

void register_builtin_profiles(DeviceFactory &factory);

} // namespace diollama::npu
