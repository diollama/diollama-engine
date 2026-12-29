#include "diollama/hw/Command.h"

#include <set>

#include "Identifier.h"

namespace diollama::hw
{

std::string Field::bits() const
{
    return std::string(reg == 1 ? "rs1" : "rs2") + "[" + std::to_string(low + width - 1) + ":" +
           std::to_string(low) + "]";
}

const Field *CommandSpec::field(std::string_view name) const noexcept
{
    for (const auto &f : fields)
        if (f.name == name)
            return &f;
    return nullptr;
}

std::vector<uint64_t> CommandSpec::decode(const npu::RawCommand &command) const
{
    std::vector<uint64_t> values;
    values.reserve(fields.size());
    for (const auto &f : fields)
        values.push_back(f.of(command));
    return values;
}

std::pair<uint64_t, uint64_t> CommandSpec::encode(const std::map<std::string, uint64_t> &values) const
{
    uint64_t regs[3] = {0, 0, 0};
    std::set<std::string> named;
    for (const auto &f : fields) {
        named.insert(f.name);
        const auto it = values.find(f.name);
        const uint64_t value = it == values.end() ? 0 : it->second;
        if (f.width < 64 && value >> f.width)
            throw CommandError(name, name + "." + f.name + " holds " + std::to_string(f.width) +
                                         " bits, not " + std::to_string(value));
        regs[f.reg] |= value << f.low;
    }
    for (const auto &[key, value] : values)
        if (!named.count(key))
            throw CommandError(name, name + " has no field " + key);
    return {regs[1], regs[2]};
}

void CommandSpec::validate() const
{
    if (!is_identifier(name))
        throw CommandError(name, "command name '" + name + "': use letters, digits and _, 63 at most");
    if (funct7 > 127)
        throw CommandError(name, name + ": funct7 " + std::to_string(funct7) + " exceeds 7 bits");
    if (queue == 0)
        throw CommandError(name, name + ": the entry queue holds at least one command");
    std::set<std::string> names;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const Field &f = fields[i];
        if (!is_identifier(f.name))
            throw CommandError(name, name + "." + f.name + ": a field name uses letters, digits and _");
        if (!names.insert(f.name).second)
            throw CommandError(name, name + "." + f.name + " is defined twice");
        if (f.reg != 1 && f.reg != 2)
            throw CommandError(name, name + "." + f.name + ": reg is 1 (rs1) or 2 (rs2), not " +
                                         std::to_string(f.reg));
        if (f.width < 1 || unsigned(f.low) + f.width > 64)
            throw CommandError(name, name + "." + f.name + ": give low and width within 64 bits");
        for (std::size_t j = 0; j < i; ++j)
            if (f.overlaps(fields[j]))
                throw CommandError(name, name + "." + f.name + " at " + f.bits() + " overlaps " + fields[j].name +
                                             " at " + fields[j].bits());
    }
}

void validate(const std::vector<Command> &commands)
{
    std::set<std::string> names;
    std::set<uint8_t>     functs;
    for (const auto &command : commands) {
        command.spec.validate();
        if (!names.insert(command.spec.name).second)
            throw CommandError(command.spec.name, "command " + command.spec.name + " is defined twice (" +
                                                      command.where.text() + ")");
        if (!functs.insert(command.spec.funct7).second)
            throw CommandError(command.spec.name, "funct7 " + std::to_string(command.spec.funct7) +
                                                      " of " + command.spec.name + " is taken (" +
                                                      command.where.text() + ")");
    }
}

uint64_t DecodedCommand::field(std::string_view name) const
{
    for (std::size_t i = 0; i < spec->fields.size(); ++i)
        if (spec->fields[i].name == name)
            return fields[i];
    throw CommandError(spec->name, spec->name + " has no field " + std::string(name));
}

} /* namespace diollama::hw */
