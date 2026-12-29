/*
 * sdk-toy: a two-stage pipe built with the SDK, for sdk_contract and
 * dio-describe. Every number comes from the hardware file (tests/sdk/toy.json):
 *
 *   entry --wire--> stage.0 --wire--> ... --wire--> stage.N-1 --fifo--> sink
 *                      ^                                  |
 *                      +------------- wire (feedback) ----+
 *
 * TOY_RUN (funct7 3) carries value in rs1[31:0] and a byte address in
 * rs2[31:0]. Each stage adds stage_add after stage_latency edges; the sink
 * writes the result to main memory and responds with it when the write is
 * done. sdk-toy-faulty is the same pipe whose last stage announces its
 * completion one tick in the past, which the SDK must refuse as a model
 * fault. Registered only in test executables.
 */
#include <memory>
#include <string>
#include <vector>

#include "diollama/hw/Model.h"

namespace
{

using namespace diollama::hw;

class Entry final : public Module
{
public:
    Entry(uint32_t bits, int64_t queue)
        : Module("entry", "ToyEntry", DIOLLAMA_HW_HERE),
          out_(out("out", Type::integer(bits), 2, DIOLLAMA_HW_HERE))
    {
        parameter("queue", queue, "fifo_depth");
    }

    Port &out_;

    void evaluate(Cycle &cycle) override
    {
        const DecodedCommand *command = cycle.command();
        if (!command)
            return;
        Token token;
        token.lanes      = {int64_t(int32_t(command->field("value"))), int64_t(command->field("dst"))};
        token.command_id = command->raw.command_id;
        cycle.emit(out_, std::move(token));
    }
};

class Stage final : public Module
{
public:
    Stage(unsigned index, uint32_t bits, int64_t latency, int64_t add, bool feedback, bool faulty)
        : Module("stage." + std::to_string(index), "ToyStage", DIOLLAMA_HW_HERE),
          in_(in("in", Type::integer(bits), 2, DIOLLAMA_HW_HERE)),
          out_(out("out", Type::integer(bits), 2, DIOLLAMA_HW_HERE)),
          seen_(*this, 0),
          add_(add),
          faulty_(faulty)
    {
        set_timing(uint32_t(latency), 1);
        set_coordinate({{int64_t(index)}});
        parameter("latency", latency, "stage_latency");
        parameter("add", add, "stage_add");
        if (feedback && index == 0)
            feedback_ = &in("feedback", Type::integer(bits), 2, DIOLLAMA_HW_HERE);
    }

    Port &in_;
    Port &out_;
    Port *feedback_ = nullptr;

    void evaluate(Cycle &cycle) override
    {
        if (feedback_)
            if (const Token *back = cycle.input(*feedback_))
                seen_.write(back->lanes[0]);
        const Token *token = cycle.input(in_);
        if (!token)
            return;
        Token result = *token;
        result.lanes[0] += add_;
        if (faulty_ && cycle.now() > 0)
            cycle.emit_at(out_, std::move(result), cycle.now() - 1);
        else
            cycle.emit(out_, std::move(result));
    }

private:
    Register<int64_t> seen_;
    int64_t           add_;
    bool              faulty_;
};

class Sink final : public Module
{
public:
    explicit Sink(uint32_t bits)
        : Module("sink", "ToySink", DIOLLAMA_HW_HERE),
          in_(in("in", Type::integer(bits), 2, DIOLLAMA_HW_HERE)),
          bytes_(bits / 8)
    {
        parameter("bytes", int64_t(bytes_), "value_bits");
    }

    Port &in_;

    bool admits(const Cycle &) const override { return memory_.outstanding() == 0; }

    void evaluate(Cycle &cycle) override
    {
        const Token *token = cycle.input(in_);
        if (!token)
            return;
        std::vector<uint8_t> bytes(bytes_);
        for (uint32_t i = 0; i < bytes_; ++i)
            bytes[i] = uint8_t(uint64_t(token->lanes[0]) >> (8 * i));
        if (!memory_.write(cycle, uint64_t(token->lanes[1]), std::move(bytes), token->command_id)) {
            cycle.fault("sink: the memory port is full");
            return;
        }
        command_ = token->command_id;
        value_   = token->lanes[0];
    }

    void on_memory(Cycle &cycle, const diollama::npu::MemoryResponse &response) override
    {
        memory_.completed(response.id);
        cycle.respond(command_, uint64_t(value_));
    }

private:
    uint32_t     bytes_;
    MemoryClient memory_;
    uint64_t     command_ = 0;
    int64_t      value_   = 0;
};

class ToyModel final : public Model
{
public:
    explicit ToyModel(bool faulty) : faulty_(faulty) {}

    std::string_view id() const override { return faulty_ ? "sdk-toy-faulty" : "sdk-toy"; }
    std::string_view version() const override { return "1"; }

    void build(Design &design, const Hardware &hardware) const override
    {
        const int64_t bits    = hardware.integer("value_bits");
        const int64_t stages  = hardware.integer("stages");
        const int64_t latency = hardware.integer("stage_latency");
        const int64_t add     = hardware.integer("stage_add");
        const int64_t depth   = hardware.integer("fifo_depth");
        const bool    feedback = hardware.boolean("feedback");
        if (bits < 8 || bits > 64 || bits % 8)
            throw HardwareError("value_bits", "value_bits must be whole bytes between 8 and 64");
        if (stages < 1 || stages > 64)
            throw HardwareError("stages", "stages must be between 1 and 64");
        if (latency < 0 || latency > 1024)
            throw HardwareError("stage_latency", "stage_latency must be between 0 and 1024 edges");
        if (depth < 1 || depth > 1024)
            throw HardwareError("fifo_depth", "fifo_depth must be between 1 and 1024");

        auto &entry = design.add<Entry>(uint32_t(bits), depth);
        std::vector<Stage *> chain;
        for (int64_t i = 0; i < stages; ++i)
            chain.push_back(&design.add<Stage>(unsigned(i), uint32_t(bits), latency, add, feedback,
                                               faulty_ && i == stages - 1));
        auto &sink = design.add<Sink>(uint32_t(bits));

        Port *previous = &entry.out_;
        for (Stage *stage : chain) {
            design.connect(*previous, stage->in_, LinkSpec::wire(), DIOLLAMA_HW_HERE);
            previous = &stage->out_;
        }
        design.connect(*previous, sink.in_, depth == 1 ? LinkSpec::reg() : LinkSpec::fifo(uint32_t(depth)),
                       DIOLLAMA_HW_HERE);
        if (feedback)
            design.connect(*previous, *chain.front()->feedback_, LinkSpec::wire(), DIOLLAMA_HW_HERE);

        CommandSpec run;
        run.name     = "TOY_RUN";
        run.funct7   = 3;
        run.fields   = {{"value", 1, 0, 32}, {"dst", 2, 0, 32}};
        run.queue    = uint32_t(depth);
        run.responds = true;
        design.command(run, entry, DIOLLAMA_HW_HERE);
    }

private:
    bool faulty_;
};

struct Registration
{
    Registration()
    {
        register_model(std::make_unique<ToyModel>(false));
        register_model(std::make_unique<ToyModel>(true));
    }
} registration;

} // anonymous namespace
