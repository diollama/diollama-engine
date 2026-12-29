/*
 * ModelDevice.h - the Device an SDK model becomes.
 *
 * Runs the elaborated modules at the edges of the model's clock under the
 * rules of diollama/hw/Timing.h. One event of the Device base class is one
 * pass over the modules at one edge; a command or memory response that
 * arrives at a tick after that edge's pass gets a further pass at the same
 * edge, so the host's delivery order at a tick does not change what the
 * hardware would see in that cycle. Registers commit when a pass at a
 * later tick begins.
 */
#pragma once

#include <deque>
#include <map>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

#include "diollama/hw/Model.h"
#include "npu/Device.h"
#include "npu/runtime/Reservations.h"

namespace diollama::hw
{

class ModelDevice final : public npu::Device
{
public:
    ModelDevice(npu::DeviceHost &host, Elaborated design, const Timing &timing);

    uint64_t diagnostic(std::string_view name) const noexcept override;
    std::vector<npu::UnfinishedCommand> unfinished_commands() const override;

    bool              faulted() const noexcept { return faulted_; }
    const Elaborated &design() const noexcept { return design_; }

protected:
    void declare_tracks(npu::TraceSink &sink) const override;
    npu::Accept accept(const npu::RawCommand &command) override;
    std::optional<Tick> next_event() const override;
    void process_event() override;
    void memory_responded() override;
    bool work_pending() const override;

private:
    struct Held
    {
        Token       token;
        Tick        admitted;
        Tick        ready;
        const Port *port;
        bool        dispatched = false;
    };

    struct Queued
    {
        Token token;
        Tick  arrived;
    };

    struct LinkState
    {
        const Link         *link;
        std::size_t         producer, consumer;
        std::deque<Queued>  queue;
        bool                wire_pending = false; // payload stays in producer.pipe.front()
    };

    struct Accepted
    {
        DecodedCommand command;
        Tick           at;
    };

    struct ModuleState
    {
        Module                  *module;
        std::deque<Held>         pipe;
        std::deque<Accepted>     commands;
        std::optional<Tick>      last_admit;
        bool                     blocked  = false;
        std::vector<std::size_t> ins, outs;
    };

    struct Outstanding
    {
        const CommandSpec *spec;
        uint32_t           hart;
        Tick               accepted;
        Tick               posted;
    };

    struct Completion
    {
        npu::CommandEvent event;
        std::optional<uint64_t> value;
    };

    class Context final : public Cycle
    {
    public:
        explicit Context(ModelDevice &device) : device_(device) {}

        void begin(std::size_t module, std::map<const Port *, Token> inputs, const DecodedCommand *command);
        void end();

        Tick now() const override { return device_.Device::now(); }
        const Token *input(const Port &port) const override;
        const DecodedCommand *command() const override { return command_; }
        void emit(const Port &port, Token token) override;
        void emit_at(const Port &port, Token token, Tick ready) override;
        void respond(uint64_t command_id, uint64_t value) override { device_.finish(command_id, &value); }
        void retire(uint64_t command_id) override { device_.finish(command_id, nullptr); }
        void fault(const char *reason) override { device_.fault_now(command_id_, reason); }
        std::optional<uint64_t> request(const npu::MemoryRequest &request) override;

    private:
        ModelDevice                  &device_;
        std::size_t                   module_ = 0;
        std::map<const Port *, Token> inputs_;
        const DecodedCommand         *command_    = nullptr;
        uint64_t                      command_id_ = 0;
    };

    bool ports_available(std::size_t index, Tick edge) const;
    bool basic_admission(std::size_t index, Tick edge) const;
    bool poppable(const LinkState &link, Tick edge) const;
    bool release(ModuleState &state, Tick edge);
    bool admit(std::size_t index, Tick edge);
    void pass(Tick edge);
    std::optional<Tick> next_edge() const;

    void emit(std::size_t module, const Port &port, Token token, Tick ready);
    void finish(uint64_t command_id, const uint64_t *value);
    void fault_now(uint64_t command_id, const char *reason);

    Elaborated                      design_;
    std::vector<ModuleState>        modules_;
    std::vector<LinkState>          links_;
    std::map<uint8_t, std::size_t>  by_funct_;
    std::vector<std::size_t>        entry_of_;
    std::optional<std::size_t>      stalled_entry_; // One host head; several opcodes may share its queue.
    std::map<uint64_t, Outstanding> outstanding_;
    std::map<uint64_t, std::size_t> owners_;
    std::deque<std::pair<std::size_t, npu::MemoryResponse>> responses_;
    std::vector<std::variant<Completion, npu::MemoryEvent>> effects_;
    npu::runtime::Reservations      reservations_;
    Context                         cycle_;
    std::optional<Tick>             last_pass_;
    std::optional<Tick>             scheduled_;
    bool                            faulted_ = false;
    uint64_t passes_ = 0, stalls_ = 0, retries_ = 0, resumes_ = 0, faults_ = 0;
};

} /* namespace diollama::hw */
