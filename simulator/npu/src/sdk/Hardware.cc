#include "diollama/hw/Model.h"

#include "Json.h"
#include "Sha256.h"
#include "npu/FloatFormat.h"

namespace diollama::hw
{

namespace
{

void flatten(Hardware &hardware, const std::string &prefix, const json::Value &value)
{
    if (value.is_object()) {
        if (value.object().empty())
            throw HardwareError(prefix, "hardware key '" + prefix + "' is an empty object");
        for (const auto &member : value.object())
            flatten(hardware, prefix.empty() ? member.first : prefix + "." + member.first, member.second);
        return;
    }
    if (value.is_array())
        throw HardwareError(prefix, "hardware key '" + prefix + "' is an array; the SDK takes scalars");
    if (value.is_null())
        throw HardwareError(prefix, "hardware key '" + prefix + "' is null");
    if (const auto *b = std::get_if<bool>(&value.data))
        hardware.set(prefix, *b);
    else if (const auto *i = std::get_if<int64_t>(&value.data))
        hardware.set(prefix, *i);
    else if (const auto *d = std::get_if<double>(&value.data))
        hardware.set(prefix, *d);
    else
        hardware.set(prefix, std::get<std::string>(value.data));
}

json::Value to_json(const Value &value)
{
    if (const auto *i = std::get_if<int64_t>(&value))
        return json::Value(*i);
    if (const auto *d = std::get_if<double>(&value))
        return json::Value(*d);
    if (const auto *b = std::get_if<bool>(&value))
        return json::Value(*b);
    return json::Value(std::get<std::string>(value));
}

std::string describe(const Value &value)
{
    return json::write(to_json(value));
}

/* The engine's spelling of an element type: int8 stands for integers of any
 * width (the width is input_bits), a float is spelled by npu::float_name. */
std::string type_name(npu::Precision precision)
{
    return precision.is_float() ? npu::float_name(precision) : "int8";
}

} // anonymous namespace

Hardware Hardware::parse(std::string_view text)
{
    json::Value document;
    try {
        document = json::parse(text);
    } catch (const std::invalid_argument &e) {
        throw HardwareError("", std::string("hardware file: ") + e.what());
    }
    if (!document.is_object())
        throw HardwareError("", "hardware file: the document is not an object");
    Hardware hardware;
    flatten(hardware, "", document);
    return hardware;
}

/*
 * The fields of the geometry under their names. A field whose legal range
 * has no 0 (NpuConfig::validate: the widths, dim, banks, rows, the DMA
 * sizes, the ISA revision, the PoTAL counts) is left out when it is 0,
 * because 0 is how the engine says "not given" for it. A field whose 0 is
 * a value (dataflow Both, an integer element type, the PoTAL queue flag) is
 * always there. The PoTAL block itself is present by type (std::optional).
 */
Hardware Hardware::from(const npu::NpuConfig &g)
{
    Hardware hardware;
    auto given = [&](const char *key, uint64_t value) {
        if (value)
            hardware.set(key, int64_t(value));
    };
    given("isa_revision", uint64_t(g.isa_revision));
    given("input_bits", g.input_bits);
    given("array_output_bits", g.array_output_bits);
    given("accumulator_bits", g.accumulator_bits);
    given("dim", g.dim);
    given("spad_banks", g.spad_banks);
    given("spad_bank_rows", g.spad_bank_rows);
    given("acc_banks", g.acc_banks);
    given("acc_rows", g.acc_rows);
    given("dma_max_bytes", g.dma_max_bytes);
    given("dma_bus_bits", g.dma_bus_bits);
    hardware.set("dataflow", std::string(g.dataflow == npu::Dataflow::Both ? "both"
                                         : g.dataflow == npu::Dataflow::WeightStationary ? "ws" : "os"));
    hardware.set("precision", type_name(g.precision));
    hardware.set("array_output", type_name(g.array_output));
    hardware.set("accumulator", type_name(g.accumulator));
    if (g.potal) {
        given("potal.scale_entries_per_column", g.potal->scale_entries_per_column);
        given("potal.index_entries_per_buffer", g.potal->index_entries_per_buffer);
        hardware.set("potal.index_queue_enabled", g.potal->index_queue_enabled);
    }
    return hardware;
}

void Hardware::set(const std::string &key, Value value)
{
    if (key.empty())
        throw HardwareError(key, "hardware key is empty");
    const auto it = values_.find(key);
    if (it == values_.end()) {
        values_.emplace(key, std::move(value));
        return;
    }
    if (!(it->second == value))
        throw HardwareError(key, "hardware key '" + key + "' is given twice with different values: " +
                                     describe(it->second) + " and " + describe(value));
}

bool Hardware::has(std::string_view key) const noexcept
{
    return values_.find(std::string(key)) != values_.end();
}

const Value &Hardware::value(std::string_view key) const
{
    const auto it = values_.find(std::string(key));
    if (it == values_.end())
        throw HardwareError(std::string(key), "hardware key '" + std::string(key) + "' is missing");
    return it->second;
}

int64_t Hardware::integer(std::string_view key) const
{
    const auto &v = value(key);
    if (const auto *i = std::get_if<int64_t>(&v))
        return *i;
    throw HardwareError(std::string(key),
                        "hardware key '" + std::string(key) + "' is not an integer: " + describe(v));
}

bool Hardware::boolean(std::string_view key) const
{
    const auto &v = value(key);
    if (const auto *b = std::get_if<bool>(&v))
        return *b;
    throw HardwareError(std::string(key), "hardware key '" + std::string(key) + "' is not a flag: " + describe(v));
}

std::string Hardware::text(std::string_view key) const
{
    const auto &v = value(key);
    if (const auto *s = std::get_if<std::string>(&v))
        return *s;
    throw HardwareError(std::string(key), "hardware key '" + std::string(key) + "' is not a name: " + describe(v));
}

std::string Hardware::canonical() const
{
    json::Object members;
    for (const auto &[key, value] : values_)
        members.emplace_back(key, to_json(value));
    return json::write(json::Value(std::move(members)));
}

std::string Hardware::digest() const
{
    return "sha256:" + sha256_hex(canonical());
}

} /* namespace diollama::hw */
