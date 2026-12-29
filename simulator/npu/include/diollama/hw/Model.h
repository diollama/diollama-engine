/*
 * Model.h - a hardware model as source code compiled with the engine.
 *
 * A model is a Model subclass. It names its profile and version and, in
 * build(), adds modules to a Design, connects their ports and declares
 * its commands, reading every geometry value, type, width and mode from
 * the Hardware it is given: the SDK has no defaults. One registration
 * (register_model) serves the DeviceFactory, so gem5 and StandaloneHost
 * create the device from it, and dio-describe, which prints the elaborated
 * structure. Both read the same objects: a module that runs is a module
 * that is described, at the source line that declared it.
 *
 * Elaboration validates the structure and refuses, naming the module and
 * its source line: a duplicate module or port id, an input with two
 * drivers, a link between ports of different type or lane count, a
 * zero-cycle loop (Timing.h), or a reserved trace track name. Commands
 * sharing an entry must agree on queue depth. CommandSpec violations
 * identify the command and offending field, not a C++ source line.
 * The device the model becomes is a Device (npu/Device.h): the host owns
 * time, and the SDK runs the modules at the edges of the given clock
 * under the rules in Timing.h.
 */
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "diollama/hw/Command.h"
#include "diollama/hw/Memory.h"
#include "diollama/hw/Module.h"
#include "diollama/hw/Timing.h"
#include "npu/Device.h"
#include "npu/NpuConfig.h"
#include "npu/runtime/DeviceFactory.h"

namespace diollama::hw
{

inline constexpr char SDK_VERSION[]  = "1.0.0";
inline constexpr int  SCHEMA_VERSION = 1;

class HardwareError : public std::invalid_argument
{
public:
    HardwareError(std::string key, const std::string &message)
        : std::invalid_argument(message), key_(std::move(key))
    {
    }
    const std::string &key() const noexcept { return key_; }

private:
    std::string key_;
};

/*
 * The configuration a model is elaborated for, by key. Nested objects of a
 * hardware file flatten to dotted keys ("spad.banks"). A key a model asks
 * for and does not find throws HardwareError naming it; a key set twice
 * with different values is refused, so the binary geometry and a file can
 * never disagree silently.
 */
class Hardware
{
public:
    static Hardware parse(std::string_view json);
    /* The fields of an NpuConfig under their names. A field with no legal 0
     * (widths, dim, banks, rows, DMA sizes, ISA revision, PoTAL counts) is
     * left out when 0; dataflow, the element types (int8, fp32, fp16, bf16,
     * fp<e>_<s>) and the PoTAL queue flag are always present. */
    static Hardware from(const npu::NpuConfig &geometry);

    void set(const std::string &key, Value value);
    bool has(std::string_view key) const noexcept;

    int64_t     integer(std::string_view key) const;
    bool        boolean(std::string_view key) const;
    std::string text(std::string_view key) const;
    const Value &value(std::string_view key) const;

    const std::map<std::string, Value> &values() const noexcept { return values_; }

    /* Sorted keys, no whitespace: the same values give the same bytes. */
    std::string canonical() const;
    /* "sha256:" and the hex digest of canonical(). */
    std::string digest() const;

private:
    std::map<std::string, Value> values_;
};

struct Link
{
    const Port *from;
    const Port *to;
    LinkSpec    spec;
    Source      where;
};

class ElaborationError : public std::invalid_argument
{
public:
    ElaborationError(std::vector<std::string> modules, const std::string &message)
        : std::invalid_argument(message), modules_(std::move(modules))
    {
    }
    /* The ids of the modules the message is about, in the order named. */
    const std::vector<std::string> &modules() const noexcept { return modules_; }

private:
    std::vector<std::string> modules_;
};

class Design
{
public:
    // Only valid during build(). Null for a hardware-only description.
    const Timing *host_timing() const { return host_; }

    template<class M, class... Args>
    M &add(Args &&...args)
    {
        auto owned = std::make_unique<M>(std::forward<Args>(args)...);
        M &module  = *owned;
        adopt(std::move(owned));
        return module;
    }

    Link &connect(Port &from, Port &to, LinkSpec spec, Source where);
    Command &command(CommandSpec spec, Module &entry, Source where);

private:
    friend struct Elaborated;
    const Timing *host_ = nullptr;
    void adopt(std::unique_ptr<Module> module);

    std::vector<std::unique_ptr<Module>> modules_;
    std::vector<Link>                    links_;
    std::vector<Command>                 commands_;
};

class Model;

/* The validated structure, in a fixed order: modules by id, links by their
 * endpoints, commands by funct7. `order` lists module indices in the order
 * one edge evaluates them (a zero-latency module after its wire drivers). */
struct Elaborated
{
    const Model                         *model;
    Hardware                             hardware;
    std::vector<std::unique_ptr<Module>> modules;
    std::vector<Link>                    links;
    std::vector<Command>                 commands;
    std::vector<std::size_t>             order;

    static Elaborated of(const Model &model, const Hardware &hardware, const Timing *host = nullptr);
    const Module *module(std::string_view id) const noexcept;
};

class Model
{
public:
    virtual ~Model() = default;

    virtual std::string_view id() const      = 0;
    virtual std::string_view version() const = 0;

    virtual npu::ProfileCapabilities capabilities() const { return {npu::HostInterface::RoCC}; }

    virtual void build(Design &design, const Hardware &hardware) const = 0;
    // Native controllers can own the edge loop instead of the token scheduler.
    virtual std::unique_ptr<npu::Device> realize(Elaborated design, npu::DeviceHost &host,
                                                 const Timing &timing) const;
};

// During DeviceFactory construction, before the singleton is available.
void register_adapter(npu::DeviceFactory &factory, std::unique_ptr<Model> model, npu::DeviceProfile profile);

/* Also adds the model to DeviceFactory::instance() under its id. Its
 * construct() takes a hw::Timing as the profile timing and reads the
 * binary geometry plus Timing::parameters as the Hardware. */
void register_model(std::unique_ptr<Model> model);
const Model *find_model(std::string_view id) noexcept;
std::vector<std::string> model_ids();

/* A device of @model for @hardware, run by @host at the clock in @timing. */
std::unique_ptr<npu::Device> instantiate(const Model &model, const Hardware &hardware,
                                         npu::DeviceHost &host, const Timing &timing);

/* The structure of @model for @hardware as JSON; identical input gives
 * identical bytes. Schema: dio-describe --help. */
std::string describe(const Model &model, const Hardware &hardware, const Timing *host = nullptr);
std::string describe(const Elaborated &design);

} /* namespace diollama::hw */
