#include "../stage_rig.h"
#include "diollama/hw/Model.h"

// Same timing and geometry ABI as the gem5 and functional bridges.
int main()
{
    using namespace diollama;
    auto config = geometry();
    auto host_timing = timing(0, false);
    StandaloneHost host(4096, 1);
    auto device = DeviceFactory::instance().create("pe-round", HostInterface::RoCC, host, config, host_timing);
    auto &model = dynamic_cast<GemminiDevice &>(*device);
    CHECK(model.extensions() && model.extensions()->pe);
    int64_t weight[] = {8, -8}, sum[] = {0, 0};
    model.extensions()->pe->apply({3, weight, sum, 2, 0, true, 0});
    CHECK(sum[0] == 32 && sum[1] == -32);
    std::cout << "native pe-round: 24,-24 -> " << sum[0] << "," << sum[1] << '\n';
    const auto &profile = *hw::find_model("pe-round");
    auto extra = hw::Hardware::from(config.geometry);
    extra.set("roundBits", int64_t{4});
    extra.set("pe.selection", std::string("one"));
    extra.set("pe.row", int64_t{3});
    extra.set("pe.column", int64_t{5});
    auto reject = [&](auto fn) {
        try { fn(); }
        catch (const hw::HardwareError &e) {
            CHECK(e.key() == "pe.selection" || e.key() == "pe.row" || e.key() == "pe.column");
            std::cout << "rejected extra parameter: " << e.what() << '\n';
            return;
        }
        throw std::runtime_error("accepted selection missing from native binding");
    };
    reject([&] { hw::describe(profile, extra); });
    reject([&] { hw::instantiate(profile, extra, host, {Clock{1}, 32, {}}); });
    auto h = hw::Hardware::from(config.geometry);
    h.set("roundBits", int64_t{2});
    try {
        hw::describe(*hw::find_model("pe-round"), h);
    } catch (const hw::HardwareError &e) {
        CHECK(e.key() == "roundBits");
        std::cout << "rejected stale parameters: " << e.what() << '\n';
        return 0;
    }
    throw std::runtime_error("inconsistent description accepted");
}
