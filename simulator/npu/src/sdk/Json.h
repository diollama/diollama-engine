/*
 * Json.h - the small JSON reader and writer the SDK uses for hardware files
 * and dio-describe output. Objects keep insertion order, so the writer
 * emits exactly the order the caller built, and the reader keeps the
 * file's order. Internal to src/sdk.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace diollama::hw::json
{

struct Value;
using Array  = std::vector<Value>;
using Object = std::vector<std::pair<std::string, Value>>;

struct Value
{
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> data;

    Value() : data(nullptr) {}
    Value(std::nullptr_t) : data(nullptr) {}
    Value(bool b) : data(b) {}
    template<class I, std::enable_if_t<std::is_integral_v<I> && !std::is_same_v<I, bool>, int> = 0>
    Value(I i) : data(int64_t(i))
    {
    }
    Value(double d) : data(d) {}
    Value(const char *s) : data(std::string(s)) {}
    Value(std::string s) : data(std::move(s)) {}
    Value(std::string_view s) : data(std::string(s)) {}
    Value(Array a) : data(std::move(a)) {}
    Value(Object o) : data(std::move(o)) {}

    bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(data); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
    const Object &object() const { return std::get<Object>(data); }
    const Array  &array() const { return std::get<Array>(data); }

    const Value *get(std::string_view key) const noexcept;
};

/* Throws std::invalid_argument with the byte offset of the first error. */
Value parse(std::string_view text);

/* Compact when @indent is 0; otherwise one member per line, @indent spaces per level. */
std::string write(const Value &value, unsigned indent = 0);

std::string quote(std::string_view text);

} /* namespace diollama::hw::json */
