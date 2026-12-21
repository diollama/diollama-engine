#include "npu/StandaloneHost.h"
#include "npu/runtime/DeviceFactory.h"

#include <iostream>
#include <stdexcept>

using namespace diollama::npu;

int main()
{
    StandaloneHost host(64, 1);
    auto device = DeviceFactory::instance().create("toy", HostInterface::RoCC, host, {}, {});
    host.attach(*device);
    RawCommand command;
    command.command_id = 42;
    host.issue(command, 3);
    host.run(9);
    if (device->quiescent() || !host.responses.empty() || device->next_event_tick() != 10)
        throw std::runtime_error("command not pending until tick 10");

    host.run(10);
    if (!device->quiescent() || !host.faults.empty() || host.responses.size() != 1 ||
        host.responses.front().command_id != 42 || host.responses.front().when != 10 ||
        host.responses.front().value != 10)
        throw std::runtime_error("missing or incorrect toy response");
    std::cout << "StandaloneHost toy command 42 retired at tick 10\n";
}
