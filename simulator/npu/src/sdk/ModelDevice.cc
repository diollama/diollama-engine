#include "ModelDevice.h"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace diollama::hw
{

ModelDevice::ModelDevice(npu::DeviceHost &host, Elaborated design, const Timing &timing)
    : Device(host, timing.clock, timing.memory_capacity), design_(std::move(design)), cycle_(*this)
{
    if (timing.memory_capacity == 0)
        throw std::invalid_argument("hw::Timing::memory_capacity must be positive");

    std::map<const Module *, std::size_t> index;
    for (std::size_t i = 0; i < design_.modules.size(); ++i) {
        Module *module = design_.modules[i].get();
        index[module] = i;
        modules_.push_back({module, {}, {}, std::nullopt, false, {}, {}});
    }
    for (std::size_t k = 0; k < design_.links.size(); ++k) {
        const Link &link = design_.links[k];
        const std::size_t from = index.at(link.from->module), to = index.at(link.to->module);
        links_.push_back({&link, to, {}});
        modules_[from].outs.push_back(k);
        modules_[to].ins.push_back(k);
    }
    for (std::size_t c = 0; c < design_.commands.size(); ++c) {
        const Command &command = design_.commands[c];
        by_funct_[command.spec.funct7] = c;
        entry_of_.push_back(index.at(command.entry));
    }
}

/* ---- Device hooks ---------------------------------------------------------- */

void ModelDevice::declare_tracks(npu::TraceSink &sink) const
{
    for (std::size_t i = 0; i < design_.modules.size(); ++i) {
        const uint64_t tid = i < 10 ? 6 + i : (uint64_t{1} << 33) + i;
        sink.track({uint32_t(i), tid, design_.modules[i]->id(), true});
    }
}

npu::Accept ModelDevice::accept(const npu::RawCommand &command)
{
    if (faulted_) {
        raise_fault(command.command_id, "model faulted earlier; no further commands run");
        return npu::Accept::Accepted;
    }
    const auto it = by_funct_.find(command.funct7());
    if (it == by_funct_.end()) {
        fault_now(command.command_id, "command funct7 not in the model");
        return npu::Accept::Accepted;
    }
    const Command &spec  = design_.commands[it->second];
    const auto     entry = entry_of_[it->second];
    ModuleState   &state = modules_[entry];
    if (state.commands.size() >= spec.spec.queue) {
        stalled_entry_ = entry;
        return npu::Accept::Stall;
    }

    state.commands.push_back({&spec.spec, command, spec.spec.decode(command)});
    outstanding_[command.command_id] = {&spec.spec, command.hart_id, now(), command.post_tick};
    npu::CommandEvent event;
    event.command_id = command.command_id;
    event.hart_id    = command.hart_id;
    event.name       = spec.spec.name.c_str();
    event.unit       = npu::Unit::Execute;
    event.stage      = npu::Stage::Accepted;
    event.post_tick  = command.post_tick;
    trace(event);
    scheduled_ = edge_after_cycles(0);
    return npu::Accept::Accepted;
}

std::optional<Tick> ModelDevice::next_event() const
{
    return scheduled_;
}

void ModelDevice::process_event()
{
    // All callbacks and passes at this tick share one register snapshot.
    if (last_pass_ && now() > *last_pass_)
        for (auto &s : modules_)
            s.module->commit_registers();
    last_pass_ = now();

    while (!responses_.empty()) {
        auto [index, response] = std::move(responses_.front());
        responses_.pop_front();
        if (response.status != npu::MemoryStatus::Ok) {
            fault_now(0, "main memory refused a request of the model");
            return;
        }
        cycle_.begin(index, {}, nullptr);
        modules_[index].module->on_memory(cycle_, response);
        cycle_.end();
        if (faulted_)
            return;
    }
    pass(now());
    if (!faulted_)
        scheduled_ = next_edge();
}

void ModelDevice::memory_responded()
{
    // Trace the transfer at host time, but run model code only in process_event.
    while (auto response = memory_port().poll_response()) {
        const auto owner = owners_.find(response->id);
        if (owner == owners_.end())
            continue;
        const std::size_t index = owner->second;
        owners_.erase(owner);
        npu::MemoryEvent event;
        event.request_id = response->id;
        event.done       = true;
        trace(event);
        if (faulted_)
            continue;
        responses_.emplace_back(index, std::move(*response));
        scheduled_ = edge_after_cycles(0);
    }
}

bool ModelDevice::work_pending() const
{
    return !outstanding_.empty();
}

uint64_t ModelDevice::diagnostic(std::string_view name) const noexcept
{
    if (name == "sdk.passes")
        return passes_;
    if (name == "sdk.stalls")
        return stalls_;
    if (name == "sdk.resumes")
        return resumes_;
    if (name == "sdk.faults")
        return faults_;
    return 0;
}

std::vector<npu::UnfinishedCommand> ModelDevice::unfinished_commands() const
{
    std::vector<npu::UnfinishedCommand> out;
    for (const auto &[id, entry] : outstanding_) {
        npu::UnfinishedCommand u;
        u.command_id = id;
        u.hart_id    = entry.hart;
        u.name       = entry.spec->name.c_str();
        u.accepted   = entry.accepted;
        u.posted     = entry.posted;
        u.reason     = "in the model";
        out.push_back(u);
    }
    return out;
}

/* ---- one pass at an edge --------------------------------------------------- */

bool ModelDevice::poppable(const LinkState &link, Tick edge) const
{
    return !link.queue.empty() && link.queue.front().arrived < edge;
}

bool ModelDevice::basic_admission(std::size_t index, Tick edge) const
{
    const ModuleState &s      = modules_[index];
    const UnitTiming  &timing = s.module->timing();
    if (s.last_admit && edge - *s.last_admit < Tick(timing.ii) * clock().period)
        return false;
    if (!s.module->admits(cycle_))
        return false;
    return ports_available(index, edge);
}

bool ModelDevice::ports_available(std::size_t index, Tick edge) const
{
    for (const auto &use : modules_[index].module->timing().uses)
        if (!reservations_.probe({edge + Tick(use.edge) * clock().period, use.resource, use.access, use.row}))
            return false;
    return true;
}

/* Reserve all buffered branches together. Wire readers borrow the same
 * token until each has won arbitration, even if another port drains. */
bool ModelDevice::release(ModuleState &s, Tick edge, bool bypass_waiting)
{
    bool progress = false;
    std::set<const Port *> waiting;
    for (auto it = s.pipe.begin(); it != s.pipe.end() && it->ready <= edge;) {
        Held &front = *it++;
        if (waiting.count(front.port))
            continue;
        if (!front.dispatched) {
            const bool full = std::any_of(s.outs.begin(), s.outs.end(), [&](auto k) {
                const auto &link = links_[k];
                return link.link->from == front.port && link.link->spec.depth &&
                       link.queue.size() >= link.link->spec.depth;
            });
            if (full) {
                waiting.insert(front.port);
                continue;
            }
            for (const auto k : s.outs) {
                auto &link = links_[k];
                if (link.link->from != front.port)
                    continue;
                if (link.link->spec.kind == LinkKind::Wire)
                    link.wire_pending = &front.token;
                else
                    link.queue.push_back({front.token, edge});
            }
            front.dispatched = true;
            progress = true;
            bypass_waiting = false;
        }
        if (std::any_of(s.outs.begin(), s.outs.end(), [&](auto k) {
                return links_[k].wire_pending == &front.token;
            })) {
            if (!bypass_waiting)
                return progress;
            waiting.insert(front.port);
            continue;
        }
        trace(npu::UnitSpan{s.module->id(), front.admitted, now(), front.token.command_id, 0});
        s.pipe.erase(std::prev(it));
        progress = true;
    }
    if (s.blocked && waiting.empty()) {
        s.blocked = false;
        ++resumes_;
    }
    return progress;
}

bool ModelDevice::admit(std::size_t i, Tick edge)
{
    ModuleState &s = modules_[i];
    if ((!s.pipe.empty() && s.pipe.front().ready <= edge) || !basic_admission(i, edge))
        return false;
    std::map<const Port *, Token> inputs;
    for (const auto k : s.ins) {
        LinkState &link = links_[k];
        if (link.wire_pending) {
            inputs.emplace(link.link->to, *link.wire_pending);
            link.wire_pending = nullptr;
        } else if (poppable(link, edge)) {
            inputs.emplace(link.link->to, std::move(link.queue.front().token));
            link.queue.pop_front();
        }
    }
    std::optional<DecodedCommand> command;
    if (!s.commands.empty()) {
        command = std::move(s.commands.front());
        s.commands.pop_front();
    }
    if (inputs.empty() && !command)
        return false;
    s.last_admit = edge;
    for (const auto &use : s.module->timing().uses)
        reservations_.reserve({edge + Tick(use.edge) * clock().period, use.resource, use.access, use.row});
    cycle_.begin(i, std::move(inputs), command ? &*command : nullptr);
    s.module->evaluate(cycle_);
    cycle_.end();
    if (command && !faulted_ && stalled_entry_ == i) {
        stalled_entry_.reset();
        unstall();
    }
    return true;
}

void ModelDevice::pass(Tick edge)
{
    ++passes_;
    reservations_.expire(edge);
    for (auto &s : modules_)
        release(s, edge);
    // A later reader can free an earlier producer at this very edge.
    // Each sweep consumes real work; positive II prevents reevaluation.
    bool progress;
    do {
        progress = false;
        for (const auto i : design_.order) {
            progress |= release(modules_[i], edge);
            progress |= admit(i, edge);
            if (faulted_)
                return;
            progress |= release(modules_[i], edge);
        }
        // Give each wire its turn in registration order. Only after a
        // sweep without progress do we know which readers are held.
        if (!progress)
            for (auto &s : modules_)
                progress |= release(s, edge, true);
    } while (progress);
    for (auto &s : modules_) {
        if (!s.blocked && !s.pipe.empty() && s.pipe.front().ready <= edge) {
            s.blocked = true;
            ++stalls_;
        }
    }
}

/*
 * The first edge at which something can happen without new input: a token
 * becoming ready, a queued command or link token whose module admits, or a
 * blocked token whose link has been released. A module that only waits for
 * memory names no tick (Device.h rule 4).
 */
std::optional<Tick> ModelDevice::next_edge() const
{
    const Tick period    = clock().period;
    const Tick following = now() + period;
    // A closed gate may open at commit even without another host input.
    const bool pending = std::any_of(modules_.begin(), modules_.end(), [](const ModuleState &s) {
        return s.module->has_pending_writes();
    });

    std::optional<Tick> next;
    auto consider = [&](Tick t) {
        if (!next || t < *next)
            next = t;
    };
    auto admission = [&](std::size_t i) -> std::optional<Tick> {
        const ModuleState &s = modules_[i];
        if (s.blocked || (!pending && !s.module->admits(cycle_)))
            return std::nullopt;
        Tick t = following;
        if (s.last_admit)
            t = std::max(t, *s.last_admit + Tick(s.module->timing().ii) * period);
        while (!ports_available(i, t))
            t += period;
        return t;
    };

    for (std::size_t i = 0; i < modules_.size(); ++i) {
        const ModuleState &s = modules_[i];
        std::set<const Port *> seen;
        for (const auto &held : s.pipe) {
            if (seen.insert(held.port).second && held.ready > now()) {
                consider(held.ready);
                break;
            }
        }
        if (!s.commands.empty())
            if (const auto t = admission(i))
                consider(*t);
    }
    for (const LinkState &link : links_)
        if (link.wire_pending || !link.queue.empty())
            if (const auto t = admission(link.consumer))
                consider(*t);
    return next;
}

/* ---- what a module does ------------------------------------------------------ */

void ModelDevice::emit(std::size_t index, const Port &port, Token token, Tick ready)
{
    if (faulted_)
        return;
    ModuleState &s = modules_[index];
    if (port.module != s.module || port.direction != Direction::Out) {
        fault_now(token.command_id, "module emitted on a port that is not one of its outputs");
        return;
    }
    if (token.lanes.size() != port.lanes) {
        fault_now(token.command_id, "token lane count differs from the port width");
        return;
    }
    // Stable insertion by ready edge, never ahead of this port's tail.
    auto pos = s.pipe.end();
    while (pos != s.pipe.begin()) {
        const auto &previous = *std::prev(pos);
        if (previous.port == &port || previous.ready <= ready) {
            ready = std::max(ready, previous.ready);
            break;
        }
        --pos;
    }
    s.pipe.insert(pos, Held{std::move(token), now(), ready, &port});
}

void ModelDevice::finish(uint64_t command_id, const uint64_t *value)
{
    if (faulted_)
        return;
    const auto it = outstanding_.find(command_id);
    if (it == outstanding_.end()) {
        fault_now(command_id, "module finished a command the device does not hold");
        return;
    }
    npu::CommandEvent event;
    event.command_id = command_id;
    event.hart_id    = it->second.hart;
    event.name       = it->second.spec->name.c_str();
    event.unit       = npu::Unit::Execute;
    event.stage      = npu::Stage::Retired;
    event.post_tick  = it->second.posted;
    outstanding_.erase(it);
    effects_.emplace_back(Completion{event, value ? std::optional<uint64_t>(*value) : std::nullopt});
}

/* Nothing of the run survives a fault: queues, tokens and commands go, and
 * no response leaves. In-flight memory completions are drained and dropped. */
void ModelDevice::fault_now(uint64_t command_id, const char *reason)
{
    if (faulted_)
        return;
    faulted_ = true;
    ++faults_;
    // Device notifies the host only after the hook returns. Earlier
    // evaluations' requests, including in-flight ones, must survive.
    for (auto it = effects_.rbegin(); it != effects_.rend(); ++it)
        if (const auto *request = std::get_if<npu::MemoryEvent>(&*it))
            memory_port().withdraw_last(request->request_id);
    effects_.clear();
    raise_fault(command_id, reason);
    for (ModuleState &s : modules_) {
        s.pipe.clear();
        s.commands.clear();
        s.blocked  = false;
    }
    for (LinkState &link : links_) {
        link.queue.clear();
        link.wire_pending = nullptr;
    }
    outstanding_.clear();
    stalled_entry_.reset();
    responses_.clear();
    scheduled_.reset();
}

/* ---- Context ------------------------------------------------------------------- */

void ModelDevice::Context::begin(std::size_t module, std::map<const Port *, Token> inputs,
                                 const DecodedCommand *command)
{
    module_     = module;
    inputs_     = std::move(inputs);
    command_    = command;
    command_id_ = command ? command->raw.command_id : inputs_.empty() ? 0 : inputs_.begin()->second.command_id;
}

void ModelDevice::Context::end()
{
    // Publish in call order only after evaluate/on_memory succeeded.
    // fault_now discards this evaluation's entire list.
    for (const auto &effect : device_.effects_) {
        if (const auto *done = std::get_if<Completion>(&effect)) {
            device_.trace(done->event);
            if (done->value)
                device_.respond(done->event.command_id, *done->value);
        } else {
            const auto &request = std::get<npu::MemoryEvent>(effect);
            device_.owners_[request.request_id] = module_;
            device_.trace(request);
        }
    }
    device_.effects_.clear();
    inputs_.clear();
    command_    = nullptr;
    command_id_ = 0;
}

const Token *ModelDevice::Context::input(const Port &port) const
{
    const auto it = inputs_.find(&port);
    return it == inputs_.end() ? nullptr : &it->second;
}

void ModelDevice::Context::emit(const Port &port, Token token)
{
    const Tick ready = device_.edge_after_cycles(device_.modules_[module_].module->timing().latency);
    device_.emit(module_, port, std::move(token), ready);
}

void ModelDevice::Context::emit_at(const Port &port, Token token, Tick ready)
{
    if (ready < now()) {
        device_.fault_now(token.command_id, "module announced a completion before the edge it was asked at");
        return;
    }
    device_.emit(module_, port, std::move(token), device_.clock().edge_at_or_after(ready));
}

std::optional<uint64_t> ModelDevice::Context::request(const npu::MemoryRequest &request)
{
    if (device_.faulted_)
        return std::nullopt;
    const auto id = device_.memory_port().try_submit(request);
    if (id) {
        npu::MemoryEvent event;
        event.request_id = *id;
        event.command_id = request.command_id;
        event.op         = request.op;
        event.address    = request.address;
        event.size       = request.size;
        device_.effects_.emplace_back(event);
    }
    return id;
}

} /* namespace diollama::hw */
