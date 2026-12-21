#include "npu/runtime/DeviceFactory.h"

namespace diollama::npu
{

namespace gemmini { void register_profile(DeviceFactory &); }

void register_builtin_profiles(DeviceFactory &factory)
{
    gemmini::register_profile(factory);
}

} // namespace diollama::npu
