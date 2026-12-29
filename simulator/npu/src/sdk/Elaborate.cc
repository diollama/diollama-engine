#include "diollama/hw/Model.h"

#include <algorithm>
#include <functional>
#include <map>
#include <set>

#include "Identifier.h"

namespace diollama::hw
{

/* ---- Source --------------------------------------------------------------- */

namespace
{

std::string normalize(std::string path)
{
    std::string out;
    std::size_t i = 0;
    while (i < path.size()) {
        std::size_t j = path.find('/', i);
        if (j == std::string::npos)
            j = path.size();
        const std::string segment = path.substr(i, j - i);
        if (segment == "..") {
            const std::size_t cut = out.find_last_of('/');
            out = cut == std::string::npos ? std::string() : out.substr(0, cut);
        } else if (!segment.empty() && segment != ".") {
            if (!out.empty() || path[0] == '/')
                out += '/';
            out += segment;
        }
        i = j + 1;
    }
    return out;
}

#ifdef DIOLLAMA_HW_SOURCE_ROOT
const std::string &source_root()
{
    static const std::string root = normalize(DIOLLAMA_HW_SOURCE_ROOT);
    return root;
}
#endif

} // anonymous namespace

std::string Source::relative() const
{
    if (!path || !*path)
        return {};
    const std::string full = normalize(path);
    if (full.empty())
        return {};
    if (full[0] != '/')
        return full;
#ifdef DIOLLAMA_HW_SOURCE_ROOT
    const std::string &root = source_root();
    if (!root.empty() && full.size() > root.size() + 1 && full.compare(0, root.size(), root) == 0 &&
        full[root.size()] == '/')
        return full.substr(root.size() + 1);
#endif
    return {};
}

std::string Source::text() const
{
    if (!path || !*path)
        return "(unknown source)";
    const std::string rel = relative();
    return (rel.empty() ? std::string(path) : rel) + ":" + std::to_string(line);
}

/* ---- Port, Module --------------------------------------------------------- */

std::string Port::path() const
{
    return module->id() + "." + name;
}

Module::Module(std::string id, std::string kind, Source where)
    : id_(std::move(id)), kind_(std::move(kind)), where_(where)
{
}

const Port *Module::port(std::string_view name) const noexcept
{
    for (const auto &port : ports_)
        if (port->name == name)
            return port.get();
    return nullptr;
}

Port &Module::add_port(std::string name, Direction direction, Type type, uint32_t lanes, Source where)
{
    if (!is_identifier(name))
        throw ElaborationError({id_}, "module " + id_ + ": port name '" + name +
                                          "' must be an identifier (" + where.text() + ")");
    if (port(name))
        throw ElaborationError({id_}, "module " + id_ + ": port '" + name + "' is declared twice (" +
                                          where.text() + ")");
    const bool shaped = type.kind == Type::Kind::Fp
                            ? type.precision.exponent > 0 && type.precision.significand > 0 &&
                                  type.bits == type.precision.bits()
                            : type.bits > 0;
    if (!shaped || type.bits > 64 || lanes == 0)
        throw ElaborationError({id_}, "module " + id_ + ": port '" + name +
                                          "' needs a type of 1 to 64 bits and a lane count (" + where.text() + ")");
    ports_.push_back(std::make_unique<Port>(Port{this, std::move(name), direction, type, lanes, where}));
    return *ports_.back();
}

Port &Module::in(std::string name, Type type, uint32_t lanes, Source where)
{
    return add_port(std::move(name), Direction::In, type, lanes, where);
}

Port &Module::out(std::string name, Type type, uint32_t lanes, Source where)
{
    return add_port(std::move(name), Direction::Out, type, lanes, where);
}

void Module::set_timing(uint32_t latency, uint32_t ii)
{
    if (ii == 0)
        throw ElaborationError({id_}, "module " + id_ + ": II must be positive (" + where_.text() + ")");
    timing_.latency = latency;
    timing_.ii      = ii;
}

void Module::use(npu::runtime::Reservation claim)
{
    timing_.uses.push_back(claim);
}

void Module::set_coordinate(Coordinate coordinate)
{
    coordinate_ = std::move(coordinate);
}

void Module::parameter(std::string name, Value value, std::string binding)
{
    parameters_.push_back({std::move(name), std::move(value), std::move(binding)});
}

void Module::commit_registers()
{
    for (RegisterBase *reg : registers_)
        reg->commit();
}

/* ---- Design --------------------------------------------------------------- */

void Design::adopt(std::unique_ptr<Module> module)
{
    const std::string &id = module->id();
    for (const char *name : {"CONFIG", "LOAD", "EXECUTE", "STORE", "DMA", "DMA_READ",
                             "DMA_WRITE", "cpu", "cores", "harts", "npu", "waits"})
        if (id == name)
            throw ElaborationError({id}, "module id '" + id + "' is a reserved trace track name (" +
                                             module->where().text() + ")");
    if (!is_module_id(id))
        throw ElaborationError({id}, "module id '" + id + "' is not letters, digits, _, - and . (" +
                                         module->where().text() + ")");
    for (const auto &other : modules_)
        if (other->id() == id)
            throw ElaborationError({id}, "duplicate module id '" + id + "' at " + other->where().text() +
                                             " and " + module->where().text());
    modules_.push_back(std::move(module));
}

Link &Design::connect(Port &from, Port &to, LinkSpec spec, Source where)
{
    const std::string path = from.path() + " -> " + to.path();
    if (from.direction != Direction::Out || to.direction != Direction::In)
        throw ElaborationError({from.module->id(), to.module->id()},
                               "link " + path + ": connect an output to an input (" + where.text() + ")");
    if (from.type != to.type || from.lanes != to.lanes)
        throw ElaborationError({from.module->id(), to.module->id()},
                               "width mismatch: " + from.path() + " " + from.type.text() + " x " +
                                   std::to_string(from.lanes) + " -> " + to.path() + " " + to.type.text() +
                                   " x " + std::to_string(to.lanes) + " (" + where.text() + ")");
    if ((spec.kind == LinkKind::Wire) != (spec.depth == 0) ||
        (spec.kind == LinkKind::Register && spec.depth != 1))
        throw ElaborationError({from.module->id(), to.module->id()},
                               "link " + path + ": a wire has depth 0, a register 1, a fifo more (" +
                                   where.text() + ")");
    for (const Link &link : links_)
        if (link.to == &to)
            throw ElaborationError({link.from->module->id(), from.module->id(), to.module->id()},
                                   "multiple drivers for " + to.path() + ": " + link.from->path() + " (" +
                                       link.where.text() + ") and " + from.path() + " (" + where.text() + ")");
    links_.push_back({&from, &to, spec, where});
    return links_.back();
}

Command &Design::command(CommandSpec spec, Module &entry, Source where)
{
    commands_.push_back({std::move(spec), &entry, where});
    return commands_.back();
}

/* ---- Elaborated ----------------------------------------------------------- */

namespace
{

std::vector<std::size_t> evaluation_order(const std::vector<std::unique_ptr<Module>> &modules,
                                          const std::vector<Link> &links)
{
    std::map<const Module *, std::size_t> index;
    for (std::size_t i = 0; i < modules.size(); ++i)
        index[modules[i].get()] = i;

    const std::size_t n = modules.size();
    std::vector<std::set<std::size_t>> after(n);
    std::vector<std::size_t>           pending(n, 0);
    for (const Link &link : links) {
        if (link.spec.kind != LinkKind::Wire || link.from->module->timing().latency != 0)
            continue;
        const std::size_t from = index.at(link.from->module), to = index.at(link.to->module);
        if (after[from].insert(to).second)
            ++pending[to];
    }

    std::vector<std::size_t> order;
    std::vector<bool>        done(n, false);
    while (order.size() < n) {
        std::size_t next = n;
        for (std::size_t i = 0; i < n; ++i)
            if (!done[i] && pending[i] == 0) {
                next = i;
                break;
            }
        if (next == n)
            break;
        done[next] = true;
        order.push_back(next);
        for (const std::size_t to : after[next])
            --pending[to];
    }
    if (order.size() == n)
        return order;

    std::vector<std::size_t> cycle;
    std::vector<int>         state(n, 0);
    std::vector<std::size_t> stack;
    std::function<bool(std::size_t)> visit = [&](std::size_t at) {
        state[at] = 1;
        stack.push_back(at);
        for (const std::size_t to : after[at]) {
            if (done[to])
                continue;
            if (state[to] == 1) {
                cycle.assign(std::find(stack.begin(), stack.end(), to), stack.end());
                cycle.push_back(to);
                return true;
            }
            if (state[to] == 0 && visit(to))
                return true;
        }
        stack.pop_back();
        state[at] = 2;
        return false;
    };
    for (std::size_t i = 0; i < n && cycle.empty(); ++i)
        if (!done[i] && state[i] == 0)
            visit(i);

    std::vector<std::string> ids;
    std::string              path, sources;
    for (std::size_t i = 0; i < cycle.size(); ++i) {
        const std::size_t at = cycle[i];
        if (!path.empty())
            path += " -> ";
        path += modules[at]->id();
        if (i + 1 < cycle.size()) {
            ids.push_back(modules[at]->id());
            sources += (sources.empty() ? "" : ", ") + modules[at]->id() + " at " + modules[at]->where().text();
        }
    }
    throw ElaborationError(ids, "zero-cycle loop through wires and zero-latency modules: " + path + " (" +
                                    sources + ")");
}

} // anonymous namespace

Elaborated Elaborated::of(const Model &model, const Hardware &hardware, const Timing *host)
{
    Design design;
    design.host_ = host;
    model.build(design, hardware);

    Elaborated out;
    out.model    = &model;
    out.hardware = hardware;
    out.modules  = std::move(design.modules_);
    out.links    = std::move(design.links_);
    out.commands = std::move(design.commands_);

    if (out.modules.empty())
        throw ElaborationError({}, std::string("model ") + std::string(model.id()) + " has no modules");

    std::stable_sort(out.modules.begin(), out.modules.end(),
                     [](const auto &a, const auto &b) { return a->id() < b->id(); });
    std::stable_sort(out.links.begin(), out.links.end(), [](const Link &a, const Link &b) {
        const std::string ka = a.from->path() + "\n" + a.to->path(), kb = b.from->path() + "\n" + b.to->path();
        return ka < kb;
    });
    std::stable_sort(out.commands.begin(), out.commands.end(),
                     [](const Command &a, const Command &b) { return a.spec.funct7 < b.spec.funct7; });

    std::set<const Module *> known;
    for (const auto &module : out.modules) {
        known.insert(module.get());
        npu::runtime::Reservations claims;
        for (const auto &use : module->timing().uses)
            if (!claims.grant(use))
                throw ElaborationError({module->id()}, "module " + module->id() +
                    ": conflicting bank port claims at offset " + std::to_string(use.edge) +
                    " (" + module->where().text() + ")");
    }
    for (const Link &link : out.links)
        for (const Port *port : {link.from, link.to})
            if (!known.count(port->module))
                throw ElaborationError({port->module->id()}, "link " + link.from->path() + " -> " +
                                                                 link.to->path() + " uses module " +
                                                                 port->module->id() + " that was not added (" +
                                                                 link.where.text() + ")");
    std::map<const Module *, const Command *> entries;
    for (const Command &command : out.commands) {
        if (!known.count(command.entry))
            throw ElaborationError({command.entry->id()}, "command " + command.spec.name + " enters module " +
                                                              command.entry->id() + " that was not added (" +
                                                              command.where.text() + ")");
        const auto &first = *entries.emplace(command.entry, &command).first->second;
        if (first.spec.queue != command.spec.queue)
            throw CommandError(command.spec.name, "commands " + first.spec.name + " and " + command.spec.name +
                                   " enter " + command.entry->id() + " with different queue depths (" +
                                   first.where.text() + ", " + command.where.text() + ")");
    }

    for (const auto &module : out.modules)
        for (const auto &port : module->ports())
            if (port->direction == Direction::In &&
                std::none_of(out.links.begin(), out.links.end(),
                             [&](const Link &link) { return link.to == port.get(); }))
                throw ElaborationError({module->id()}, "input " + port->path() + " has no driver (" +
                                                           port->where.text() + ")");

    validate(out.commands);
    out.order = evaluation_order(out.modules, out.links);
    return out;
}

const Module *Elaborated::module(std::string_view id) const noexcept
{
    for (const auto &module : modules)
        if (module->id() == id)
            return module.get();
    return nullptr;
}

} /* namespace diollama::hw */
