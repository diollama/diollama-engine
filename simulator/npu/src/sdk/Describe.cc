#include "diollama/hw/Model.h"

#include "Json.h"

namespace diollama::hw
{

namespace
{

json::Value source_json(const Source &source)
{
    const std::string path = source.relative();
    if (path.empty())
        return json::Value(nullptr);
    return json::Value(json::Object{{"path", path}, {"line", int64_t(source.line)}});
}

json::Value value_json(const Value &value)
{
    if (const auto *i = std::get_if<int64_t>(&value))
        return json::Value(*i);
    if (const auto *d = std::get_if<double>(&value))
        return json::Value(*d);
    if (const auto *b = std::get_if<bool>(&value))
        return json::Value(*b);
    return json::Value(std::get<std::string>(value));
}

json::Value type_json(const Type &type, uint32_t lanes)
{
    json::Object out{{"type", type.text()}, {"bits", int64_t(type.bits)}, {"lanes", int64_t(lanes)}};
    if (type.kind == Type::Kind::Fp) {
        out.emplace_back("exponent", int64_t(type.precision.exponent));
        out.emplace_back("significand", int64_t(type.precision.significand));
    }
    return json::Value(std::move(out));
}

json::Object with_type(json::Object members, const Type &type, uint32_t lanes)
{
    const json::Value typed = type_json(type, lanes);
    for (const auto &member : typed.object())
        members.push_back(member);
    return members;
}

const char *access_name(Access access)
{
    switch (access) {
    case Access::Read: return "read";
    case Access::Write: return "write";
    case Access::ReadModifyWrite: return "read-modify-write";
    }
    return "?";
}

json::Value module_json(const Module &module)
{
    json::Object out{{"id", module.id()}, {"kind", module.kind()}};
    if (module.coordinate()) {
        json::Array axes;
        for (const int64_t axis : module.coordinate()->axes)
            axes.push_back(json::Value(axis));
        out.emplace_back("coordinate", std::move(axes));
    } else {
        out.emplace_back("coordinate", nullptr);
    }
    out.emplace_back("latency", module.host_latency() ? json::Value(nullptr)
                                                       : json::Value(int64_t(module.timing().latency)));
    out.emplace_back("ii", int64_t(module.timing().ii));
    out.emplace_back("source", source_json(module.where()));
    json::Array parameters;
    for (const Parameter &parameter : module.parameters())
        parameters.push_back(json::Value(json::Object{
            {"name", parameter.name},
            {"value", value_json(parameter.value)},
            {"binding", parameter.binding.empty() ? json::Value(nullptr) : json::Value(parameter.binding)}}));
    out.emplace_back("parameters", std::move(parameters));
    json::Array uses;
    for (const auto &use : module.timing().uses)
        uses.push_back(json::Value(json::Object{
            {"edge", int64_t(use.edge)},
            {"memory", int64_t(use.resource.memory)},
            {"bank", int64_t(use.resource.bank)},
            {"port", int64_t(use.resource.port)},
            {"ports", use.resource.ports == PortClass::Shared ? "shared" : "split"},
            {"access", access_name(use.access)},
            {"row", int64_t(use.row)}}));
    out.emplace_back("uses", std::move(uses));
    return json::Value(std::move(out));
}

json::Value port_json(const Port &port)
{
    return json::Value(with_type(json::Object{{"module", port.module->id()},
                                              {"name", port.name},
                                              {"direction", port.direction == Direction::In ? "in" : "out"}},
                                 port.type, port.lanes));
}

json::Value link_json(const Link &link)
{
    json::Object out = with_type(json::Object{{"from", link.from->path()}, {"to", link.to->path()}},
                                 link.from->type, link.from->lanes);
    out.emplace_back("kind", link.spec.name());
    out.emplace_back("depth", int64_t(link.spec.depth));
    out.emplace_back("latency", int64_t(link.spec.latency()));
    out.emplace_back("ii", int64_t(1));
    out.emplace_back("source", source_json(link.where));
    return json::Value(std::move(out));
}

json::Value command_json(const Command &command)
{
    json::Array fields;
    for (const Field &field : command.spec.fields)
        fields.push_back(json::Value(json::Object{{"name", field.name},
                                                  {"reg", field.reg == 1 ? "rs1" : "rs2"},
                                                  {"low", int64_t(field.low)},
                                                  {"width", int64_t(field.width)}}));
    return json::Value(json::Object{{"name", command.spec.name},
                                    {"funct7", int64_t(command.spec.funct7)},
                                    {"entry", command.entry->id()},
                                    {"queue", int64_t(command.spec.queue)},
                                    {"responds", command.spec.responds},
                                    {"fields", std::move(fields)},
                                    {"source", source_json(command.where)}});
}

} // anonymous namespace

std::string describe(const Model &model, const Hardware &hardware, const Timing *host)
{
    return describe(Elaborated::of(model, hardware, host));
}

std::string describe(const Elaborated &design)
{
    const auto &model = *design.model;
    const auto &hardware = design.hardware;

    json::Object hardware_json;
    for (const auto &[key, value] : hardware.values())
        hardware_json.emplace_back(key, value_json(value));

    json::Array modules, ports, links, commands, order;
    for (const auto &module : design.modules) {
        modules.push_back(module_json(*module));
        for (const auto &port : module->ports())
            ports.push_back(port_json(*port));
    }
    for (const Link &link : design.links)
        links.push_back(link_json(link));
    for (const Command &command : design.commands)
        commands.push_back(command_json(command));
    for (const std::size_t index : design.order)
        order.push_back(json::Value(design.modules[index]->id()));

    json::Object document{{"schemaVersion", int64_t(SCHEMA_VERSION)},
                          {"profile", std::string(model.id())},
                          {"profileVersion", std::string(model.version())},
                          {"sdkVersion", SDK_VERSION},
                          {"hardwareDigest", hardware.digest()},
                          {"hardware", std::move(hardware_json)},
                          {"modules", std::move(modules)},
                          {"ports", std::move(ports)},
                          {"links", std::move(links)},
                          {"commands", std::move(commands)},
                          {"evaluationOrder", std::move(order)}};
    return json::write(json::Value(std::move(document)), 2) + "\n";
}

} /* namespace diollama::hw */
