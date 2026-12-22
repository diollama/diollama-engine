#include "npu/runtime/DeviceFactory.h"

namespace
{
using namespace diollama::npu;

/* One outstanding request, answered with its retirement tick. */
class Toy final : public Device
{
public:
    explicit Toy(DeviceHost &host) : Device(host, Clock{1}, 1) {}

private:
    Accept accept(const RawCommand &command) override
    {
        if (due_)
            return Accept::Stall;
        id_ = command.command_id;
        due_ = edge_after_cycles(7);
        return Accept::Accepted;
    }
    std::optional<Tick> next_event() const override { return due_; }
    bool work_pending() const override { return due_.has_value(); }
    void memory_responded() override {}
    void process_event() override
    {
        due_.reset();
        respond(id_, now());
        unstall();
    }

    std::optional<Tick> due_;
    uint64_t id_ = 0;
};

NpuConfig configure(const ProfileConfig &config) { return config.geometry; }

std::unique_ptr<Device> construct(DeviceHost &host, const NpuConfig &, const ProfileTiming &)
{
    return std::make_unique<Toy>(host);
}

struct Registration
{
    Registration()
    {
        DeviceFactory::instance().add("toy", {{HostInterface::RoCC}, configure, construct});
    }
} registration;

} // anonymous namespace
