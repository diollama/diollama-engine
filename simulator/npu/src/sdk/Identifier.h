#pragma once

#include <string_view>

namespace diollama::hw
{

/* Studio's NAME rule (checks.py): a letter, then up to 62 letters, digits or _. */
inline bool is_identifier(std::string_view name)
{
    if (name.empty() || name.size() > 63)
        return false;
    auto letter = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
    auto digit  = [](char c) { return c >= '0' && c <= '9'; };
    if (!letter(name[0]))
        return false;
    for (const char c : name.substr(1))
        if (!letter(c) && !digit(c) && c != '_')
            return false;
    return true;
}

/* A module id: identifier segments joined by '.', each of letters, digits, _ and -.
 * The set a trace track name allows (ChromeTrace.cc). */
inline bool is_module_id(std::string_view id)
{
    if (id.empty() || id.size() > 127)
        return false;
    auto letter = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
    auto digit  = [](char c) { return c >= '0' && c <= '9'; };
    if (!letter(id[0]) && id[0] != '_')
        return false;
    char previous = 0;
    for (const char c : id) {
        if (!letter(c) && !digit(c) && c != '_' && c != '-' && c != '.')
            return false;
        if (c == '.' && (previous == '.' || previous == 0))
            return false;
        previous = c;
    }
    return previous != '.';
}

} /* namespace diollama::hw */
