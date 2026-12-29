#include "diollama/hw/Model.h"

#include <any>
#include <stdexcept>

#include "ModelDevice.h"

namespace diollama::hw
{

namespace
{

std::vector<std::unique_ptr<Model>> &models()
{
    static std::vector<std::unique_ptr<Model>> registered;
    return registered;
}

} // anonymous namespace

void register_model(std::unique_ptr<Model> model)
{
    if (!model)
        throw std::invalid_argument("register_model: no model");
    const std::string id(model->id());
    if (id.empty())
        throw std::invalid_argument("register_model: a model needs an id");
    if (find_model(id))
        throw std::invalid_argument("register_model: duplicate model id '" + id + "'");

    const Model *raw = model.get();
    struct Configure
    {
        static npu::NpuConfig geometry(const npu::ProfileConfig &config) { return config.geometry; }
    };
    npu::DeviceProfile profile;
    profile.capabilities = raw->capabilities();
    profile.configure    = &Configure::geometry;
    profile.construct    = [raw](npu::DeviceHost &host, const npu::NpuConfig &geometry,
                             const npu::ProfileTiming &timing) -> std::unique_ptr<npu::Device> {
        const Timing *given = std::any_cast<Timing>(&timing);
        if (!given)
            throw std::invalid_argument("SDK model '" + std::string(raw->id()) +
                                        "' needs a diollama::hw::Timing as its profile timing");
        Hardware hardware = Hardware::from(geometry);
        for (const auto &[key, value] : given->parameters)
            hardware.set(key, value);
        return instantiate(*raw, hardware, host, *given);
    };
    register_adapter(npu::DeviceFactory::instance(), std::move(model), std::move(profile));
}

void register_adapter(npu::DeviceFactory &factory, std::unique_ptr<Model> model, npu::DeviceProfile profile)
{
    factory.add(std::string(model->id()), std::move(profile));
    models().push_back(std::move(model));
}

const Model *find_model(std::string_view id) noexcept
{
    npu::DeviceFactory::instance();
    for (const auto &model : models())
        if (model->id() == id)
            return model.get();
    return nullptr;
}

std::vector<std::string> model_ids()
{
    npu::DeviceFactory::instance();
    std::vector<std::string> ids;
    for (const auto &model : models())
        ids.emplace_back(model->id());
    return ids;
}

std::unique_ptr<npu::Device> instantiate(const Model &model, const Hardware &hardware,
                                         npu::DeviceHost &host, const Timing &timing)
{
    return model.realize(Elaborated::of(model, hardware, &timing), host, timing);
}

std::unique_ptr<npu::Device> Model::realize(Elaborated design, npu::DeviceHost &host,
                                            const Timing &timing) const
{
    return std::make_unique<ModelDevice>(host, std::move(design), timing);
}

} /* namespace diollama::hw */
