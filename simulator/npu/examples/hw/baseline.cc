#include "Adapter.h"
#include "diollama/hw/Gemmini.h"
#include "npu/FloatFormat.h"
#include <type_traits>

namespace diollama::hw
{
static Hardware &pe_parameters()
{
    static Hardware bound;
    return bound;
}

void bind_pe_parameters(Hardware parameters)
{
    if (!pe_parameters().values().empty() || !parameters.has("roundBits"))
        throw std::invalid_argument("bind pe-round once, with roundBits");
    for (const auto &[key, value] : parameters.values())
        if (key != "roundBits" && key.find("pe.") != 0)
            throw std::invalid_argument("not a PE parameter: " + key);
    pe_parameters() = std::move(parameters);
}
}

namespace diollama::npu::gemmini::examples
{
namespace
{
// Accept the SDK scalar keys and Studio's nested hardware document.
hw::Hardware normalize(const hw::Hardware &input)
{
    hw::Hardware h;
    // Studio context stays in the original graph/digest, not in the device.
    static const std::set<std::string> context{
        "schema_version", "mode", "cpu.model", "cpu.clock", "cpu.cores", "cpu.rocket",
        "cpu.isa", "memory.caches", "memory.iocache_latency", "memory.size", "npu.frontend"
    };
    for (auto &[key, value] : input.values()) {
        if (context.count(key))
            continue;
        auto start = key.find("npu.geometry.") == 0 ? 13 : key.find("npu.") == 0 ? 4 : 0;
        h.set(key.substr(start), value);
    }
    for (auto &[key, value] : h.values())
        if (key.find("potal.") == 0)
            throw hw::HardwareError(key, key + ": PoTAL metadata on Gemmini configuration");
    return h;
}

uint32_t number(Inputs &h, const char *key)
{
    const auto n = h.integer(key);
    if (n < 0 || n > UINT32_MAX)
        throw hw::HardwareError(key, std::string(key) + " must fit an unsigned word");
    return uint32_t(n);
}

// One inventory for SDK input, the native ABI and the effective graph.
template<class T, class F> void timing_fields(T &t, F field)
{
#define FIELD(name) field(#name, t.name)
    FIELD(rs_entries_load);
    FIELD(rs_entries_execute);
    FIELD(rs_entries_store);
    FIELD(xacts_per_stream);
    FIELD(ex_in_flight);
    FIELD(sp_read_delay);
    FIELD(acc_scale_latency);
    FIELD(acc_scale_units);
    FIELD(config_cycles);
    FIELD(load_commands_in_flight);
    FIELD(store_commands_in_flight);
    FIELD(ex_min_rows);
    FIELD(ex_latency_cycles);
    FIELD(mesh_hop_cycles);
    FIELD(mesh_output_delay);
    FIELD(functional);
    FIELD(serial);
#undef FIELD
}

hw::Value scalar(bool value) { return value; }
hw::Value scalar(uint32_t value) { return int64_t(value); }

GemminiTiming read_timing(Inputs &h, const hw::Hardware &hardware, const hw::Timing *host,
                          std::set<std::string> &pending)
{
    GemminiTiming t;
    t.mesh_hop_cycles = 0;
    t.mesh_output_delay = UINT32_MAX;
    hw::Hardware defaults;
    if (host) {
        if (host->memory_capacity > UINT32_MAX)
            throw std::invalid_argument("invalid DMA capacity");
        t.clock = host->clock;
        t.dma_requests_in_flight = uint32_t(host->memory_capacity);
        for (const auto &[key, value] : host->parameters)
            defaults.set(key, value);
    } else {
        pending = {"clock", "dma_requests_in_flight"};
    }
    Inputs fallback(defaults);
    timing_fields(t, [&](const char *key, auto &value) {
        if (h.has(key))
            fallback.unread.erase(key); // Hardware overrides even a zero host default.
        auto &source = h.has(key) ? h : fallback;
        if (!source.has(key)) {
            if (!host)
                pending.insert(key);
        } else if constexpr (std::is_same_v<decltype(value), bool &>) {
            value = source.boolean(key);
        } else {
            value = std::string_view(key) == "mesh_output_delay" && source.integer(key) == -1
                ? UINT32_MAX : number(source, key);
        }
    });
    for (const auto &key : fallback.unread)
        if (!hardware.has(key) || hardware.value(key) != defaults.value(key))
            throw hw::HardwareError(key, key + " does not match the described hardware");
    return t;
}

struct Adapter final : hw::Model
{
    Adapter(std::string name, Customize change, DeviceProfile base)
        : name_(std::move(name)), change_(change), base_(std::move(base)) {}
    std::string_view id() const override { return name_; }
    std::string_view version() const override { return "1"; }
    ProfileCapabilities capabilities() const override
    {
        auto caps = base_.capabilities;
        caps.floats = change_ != shift_command;
        return caps;
    }
    void build(hw::Design &design, const hw::Hardware &input) const override
    {
        const auto hardware = normalize(input);
        Inputs h(hardware);
        auto &a = design.add<Assembly>(h);
        std::set<std::string> pending;
        auto timing = read_timing(h, hardware, design.host_timing(), pending);
        // After geometry and timing, all remaining inputs belong to the
        // customization. Native hosts can supply exactly the linked binding.
        const auto &bound = hw::pe_parameters();
        if (change_ == round_pe && !bound.values().empty()) {
            for (const auto &[key, value] : bound.values())
                if (hardware.value(key) != value)
                    throw hw::HardwareError(key, key + " differs from the bound PE parameter");
            for (const auto &key : h.unread)
                if (!bound.has(key))
                    throw hw::HardwareError(key, key + " is missing from the native binding");
        }
        if (change_)
            change_(a, h);
        for (const auto &key : h.unread)
            throw hw::HardwareError(key, name_ + " does not read " + key);
        a.setup.emplace(a.config, timing, a.additions, std::move(pending));
        const auto &effective = a.setup->timing();
        auto publish = [&](const char *key, hw::Value value) {
            a.parameter(std::string("effective.") + key, a.setup->known(key) ? value : hw::Value("host"));
        };
        timing_fields(effective, [&](const char *key, auto value) { publish(key, scalar(value)); });
        publish("dma_requests_in_flight", int64_t(effective.dma_requests_in_flight));
        publish("clock", std::to_string(effective.clock.period));
        connect(design, a, input);
    }
    std::unique_ptr<Device> realize(hw::Elaborated design, DeviceHost &host,
                                    const hw::Timing &given) const override
    {
        auto &a = dynamic_cast<const Assembly &>(*design.module("gemmini"));
        // A caller can also hand realize() a hardware-only elaboration.
        if (!a.setup->known("clock"))
            return hw::instantiate(*this, design.hardware, host, given);
        return std::make_unique<GemminiDevice>(host, a.setup.value());
    }
    std::string name_;
    Customize change_;
    DeviceProfile base_;
};
}

Assembly::Assembly(Inputs &h) : Native("gemmini", "GemminiDevice",
    {"simulator/npu/src/profiles/gemmini/GemminiDevice.cc", 119})
{
    if (h.has("model") && h.text("model") != "gemmini")
        throw std::invalid_argument("expected npu.model gemmini");
    if (h.has("isa_revision") && h.integer("isa_revision") != int(IsaRevision::GemminiAisaV1))
        throw std::invalid_argument("expected Gemmini isa_revision");
    ProfileConfig options;
    auto &c = options.geometry;
#define REQUIRED(field) c.field = number(h, #field)
    REQUIRED(dim);
    REQUIRED(spad_banks);
    REQUIRED(spad_bank_rows);
    REQUIRED(acc_banks);
    REQUIRED(acc_rows);
    REQUIRED(dma_max_bytes);
    REQUIRED(dma_bus_bits);
    const auto precision = h.text("precision"), flow = h.text("dataflow");
    options.precision = precision;
    options.dataflow = flow;
    if (precision == "int8") {
        REQUIRED(input_bits);
        REQUIRED(array_output_bits);
        REQUIRED(accumulator_bits);
    } else {
        if (h.has("array_output") && h.text("array_output") != "int8")
            c.array_output = float_type(h.text("array_output"));
        if (h.has("accumulator"))
            c.accumulator = float_type(h.text("accumulator"));
    }
#undef REQUIRED
    config = DeviceFactory::instance().profile("gemmini").configure(options);
    const auto resolved = hw::Hardware::from(config);
    auto check_type = [&](const char *key, Precision actual) {
        if (!h.has(key))
            return;
        const auto name = h.text(key);
        if ((name == "int8" ? Precision::Int8 : float_type(name)) != actual)
            throw hw::HardwareError(key, std::string(key) + " conflicts with precision");
    };
    check_type("array_output", config.array_output);
    check_type("accumulator", config.accumulator);
    for (auto key : {"input_bits", "array_output_bits", "accumulator_bits"})
        if (h.has(key) && number(h, key) != resolved.integer(key))
            throw std::invalid_argument(std::string(key) + " conflicts with precision");
}

void register_examples(DeviceFactory &factory, DeviceProfile base)
{
    const std::pair<const char *, Customize> models[] = {
        {"gemmini", nullptr}, {"baseline", nullptr}, {"pe-round", round_pe},
        {"bank-interleave", interleave}, {"shift-command", shift_command}
    };
    for (auto [id, change] : models) {
        auto model = std::make_unique<Adapter>(id, change, base);
        auto profile = base;
        // Keep the original factory function for gemmini, including legacy generated designs.
        if (std::string_view(id) != "gemmini") {
            profile.capabilities = model->capabilities();
            profile.construct = [m = model.get()](DeviceHost &host, const NpuConfig &c, const ProfileTiming &t) {
                auto h = hw::Hardware::from(c);
                if (m->change_ == round_pe)
                    for (auto &[key, value] : hw::pe_parameters().values())
                        h.set(key, value);
                if (auto *sdk = std::any_cast<hw::Timing>(&t)) {
                    for (auto &[key, value] : sdk->parameters)
                        h.set(key, value);
                    return hw::instantiate(*m, h, host, *sdk);
                }
                auto *native = std::any_cast<GemminiTiming>(&t);
                if (!native)
                    throw std::invalid_argument("expected GemminiTiming or SDK Timing");
                hw::Timing given{native->clock, native->dma_requests_in_flight, {}};
                timing_fields(*native, [&](const char *key, auto value) { given.parameters[key] = scalar(value); });
                return hw::instantiate(*m, h, host, given);
            };
        }
        hw::register_adapter(factory, std::move(model), std::move(profile));
    }
}
}
