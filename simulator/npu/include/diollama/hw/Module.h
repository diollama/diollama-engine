/*
 * Module.h - one block of a hardware model: identity, ports, timing and
 * behaviour. The simulator runs the same object that dio-describe reports.
 *
 * A module is a C++ class derived from Module. Its constructor declares
 * ports (in/out with a Type and a lane count), its timing, where it sits
 * in an array (Coordinate) and the configuration values it was built from
 * (parameter). Its evaluate() hook is called at a clock edge with the
 * tokens delivered to its input ports; it emits tokens on output ports,
 * responds to or retires commands, asks main memory for data, or reports
 * a fault. Source carries the file and line of a declaration, relative to
 * the engine root, so Studio can open the model where a block is defined.
 */
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "diollama/hw/Timing.h"
#include "npu/MemoryPort.h"
#include "npu/NpuConfig.h"
#include "npu/isa/Command.h"

namespace diollama::hw
{

struct Source
{
    const char *path = nullptr;
    int         line = 0;

    /* The path under the engine root; empty when the file lies outside it
     * (dio-describe prints null then: no private absolute path leaves). */
    std::string relative() const;
    /* "path:line" for messages. */
    std::string text() const;
};

#define DIOLLAMA_HW_HERE (::diollama::hw::Source{__FILE__, __LINE__})

/*
 * The element type of a port, spelled as the engine spells it:
 *
 *   int<N>    a signed two's-complement integer of N bits (1..64), carried
 *             sign-extended in a token lane. The SDK carries no unsigned
 *             type: a model that needs one declares the next wider int, or
 *             bits<N> and masks.
 *   fp<E>_<S> a float with E exponent and S significand bits as Chisel's
 *             Float(e, s) and npu::Precision have them; fp32, fp16 and
 *             bf16 are the names of (8,24), (5,11) and (8,8)
 *             (npu/FloatFormat.h: float_name, float_type). Carried as raw
 *             encoding bits in a lane.
 *   bits<N>   N raw bits (1..64) with no arithmetic meaning.
 *
 * Two types are equal only when every part is: fp16 and bf16 are both 16
 * bits wide and are different types.
 */
struct Type
{
    enum class Kind : uint8_t { Int, Fp, Bits };

    Kind           kind = Kind::Int;
    uint32_t       bits = 0;
    npu::Precision precision{};   /* Fp only */

    static Type integer(uint32_t bits) { return {Kind::Int, bits, {}}; }
    static Type fp(uint8_t exponent, uint8_t significand)
    {
        return fp(npu::Precision{exponent, significand});
    }
    static Type fp(npu::Precision precision) { return {Kind::Fp, precision.bits(), precision}; }
    static Type raw(uint32_t bits) { return {Kind::Bits, bits, {}}; }

    /* The inverse of text(); throws std::invalid_argument for any other spelling. */
    static Type parse(std::string_view text);

    bool operator==(const Type &o) const
    {
        return kind == o.kind && bits == o.bits && (kind != Kind::Fp || precision == o.precision);
    }
    bool operator!=(const Type &o) const { return !(*this == o); }
    std::string text() const;
};

/* Position of an instance in an array of alike modules, e.g. {row, column}. */
struct Coordinate
{
    std::vector<int64_t> axes;
};

/* What travels over a link: one value per lane, sign-extended integers or
 * the raw bits of a float, with the command it belongs to. */
struct Token
{
    std::vector<int64_t> lanes;
    uint64_t             command_id = 0;
    uint64_t             sequence   = 0;
    bool                 last       = true;
};

enum class Direction : uint8_t { In, Out };

class Module;

struct Port
{
    const Module *module;
    std::string   name;
    Direction     direction;
    Type          type;
    uint32_t      lanes;
    Source        where;

    std::string path() const;   /* "module.port" */
};

struct Parameter
{
    std::string name;
    Value       value;
    std::string binding;   /* the Hardware key it came from; empty for a literal */
};

struct CommandSpec;

struct DecodedCommand
{
    const CommandSpec    *spec;
    npu::RawCommand       raw;
    std::vector<uint64_t> fields;   /* in the spec's field order */

    uint64_t field(std::string_view name) const;
};

/* What a module sees and may do while it is evaluated at one edge. */
class Cycle
{
public:
    virtual Tick now() const = 0;

    /* The token delivered to @port at this edge, or nullptr. */
    virtual const Token *input(const Port &port) const = 0;

    /* The command admitted to this (entry) module at this edge, or nullptr. */
    virtual const DecodedCommand *command() const = 0;

    /* Send @token out of @port after the module's latency. */
    virtual void emit(const Port &port, Token token) = 0;

    /* Send @token out of @port at @ready, rounded up to a clock edge. A
     * @ready before now() is a time-contract violation: the run faults. */
    virtual void emit_at(const Port &port, Token token, Tick ready) = 0;

    /* Write @value to the rd of @command_id and retire it. */
    virtual void respond(uint64_t command_id, uint64_t value) = 0;

    /* Finish @command_id without a value. */
    virtual void retire(uint64_t command_id) = 0;

    /* The model cannot simulate this faithfully; the run ends with no result. */
    virtual void fault(const char *reason) = 0;

    /* Ask the host for a main-memory transfer; the response reaches
     * Module::on_memory. nullopt: the port is full, try at a later edge. */
    virtual std::optional<uint64_t> request(const npu::MemoryRequest &request) = 0;

protected:
    ~Cycle() = default;
};

class RegisterBase
{
public:
    virtual void commit() = 0;
    virtual bool pending() const = 0;

protected:
    ~RegisterBase() = default;
};

/* State that reads its old value through an edge and takes the written one
 * when the edge ends. */
template<class T>
class Register final : public RegisterBase
{
public:
    Register(Module &owner, T initial);

    const T &read() const noexcept { return value_; }
    bool pending() const override { return written_; }
    void write(T next)
    {
        next_    = std::move(next);
        written_ = true;
    }
    void commit() override
    {
        if (written_)
            value_ = std::move(next_);
        written_ = false;
    }

private:
    T    value_;
    T    next_{};
    bool written_ = false;
};

class Module
{
public:
    Module(std::string id, std::string kind, Source where);
    virtual ~Module() = default;

    Module(const Module &)            = delete;
    Module &operator=(const Module &) = delete;

    const std::string &id() const noexcept { return id_; }
    const std::string &kind() const noexcept { return kind_; }
    const Source      &where() const noexcept { return where_; }
    const UnitTiming  &timing() const noexcept { return timing_; }
    bool host_latency() const noexcept { return host_latency_; }
    const std::optional<Coordinate> &coordinate() const noexcept { return coordinate_; }
    const std::vector<Parameter>    &parameters() const noexcept { return parameters_; }
    const std::vector<std::unique_ptr<Port>> &ports() const noexcept { return ports_; }
    const Port *port(std::string_view name) const noexcept;

    /* ---- hooks ---------------------------------------------------------- */

    /* Called at an edge with the tokens or the command admitted to the module. */
    virtual void evaluate(Cycle &cycle) = 0;

    /* First clock edge at or after host completion, in delivery order. */
    virtual void on_memory(Cycle &cycle, const npu::MemoryResponse &response)
    {
        (void)cycle;
        (void)response;
    }

    /* False while the module cannot take a token or command, e.g. until a
     * memory response arrives. Admission checks II, this gate, then ports. */
    virtual bool admits(const Cycle &cycle) const
    {
        (void)cycle;
        return true;
    }

    void commit_registers();
    bool has_pending_writes() const
    {
        for (const auto *reg : registers_)
            if (reg->pending())
                return true;
        return false;
    }

protected:
    Port &in(std::string name, Type type, uint32_t lanes, Source where);
    Port &out(std::string name, Type type, uint32_t lanes, Source where);
    void  set_timing(uint32_t latency, uint32_t ii);
    void  defer_latency() { host_latency_ = true; }
    void  use(npu::runtime::Reservation claim);
    void  set_coordinate(Coordinate coordinate);
    void  parameter(std::string name, Value value, std::string binding = {});

private:
    template<class T>
    friend class Register;
    void attach(RegisterBase &reg) { registers_.push_back(&reg); }
    Port &add_port(std::string name, Direction direction, Type type, uint32_t lanes, Source where);

    std::string                        id_;
    std::string                        kind_;
    Source                             where_;
    UnitTiming                         timing_{0, 1, {}};
    bool                               host_latency_ = false;
    std::optional<Coordinate>          coordinate_;
    std::vector<Parameter>             parameters_;
    std::vector<std::unique_ptr<Port>> ports_;
    std::vector<RegisterBase *>        registers_;
};

template<class T>
Register<T>::Register(Module &owner, T initial) : value_(std::move(initial))
{
    owner.attach(*this);
}

} /* namespace diollama::hw */
