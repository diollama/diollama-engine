#include "Json.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace diollama::hw::json
{

const Value *Value::get(std::string_view key) const noexcept
{
    if (!is_object())
        return nullptr;
    for (const auto &member : object())
        if (member.first == key)
            return &member.second;
    return nullptr;
}

namespace
{

class Parser
{
public:
    explicit Parser(std::string_view text) : text_(text) {}

    Value document()
    {
        Value value = element();
        skip();
        if (at_ != text_.size())
            fail("trailing characters");
        return value;
    }

private:
    [[noreturn]] void fail(const char *what) const
    {
        throw std::invalid_argument(std::string("JSON: ") + what + " at byte " + std::to_string(at_));
    }

    void skip()
    {
        while (at_ < text_.size() && (text_[at_] == ' ' || text_[at_] == '\t' || text_[at_] == '\n' ||
                                      text_[at_] == '\r'))
            ++at_;
    }

    bool take(char c)
    {
        if (at_ < text_.size() && text_[at_] == c) {
            ++at_;
            return true;
        }
        return false;
    }

    void expect(char c)
    {
        if (!take(c))
            fail(c == '"' ? "expected a string" : "unexpected character");
    }

    Value element()
    {
        skip();
        if (at_ >= text_.size())
            fail("unexpected end");
        const char c = text_[at_];
        if (c == '{')
            return object();
        if (c == '[')
            return array();
        if (c == '"')
            return Value(string());
        if (c == 't' && word("true"))
            return Value(true);
        if (c == 'f' && word("false"))
            return Value(false);
        if (c == 'n' && word("null"))
            return Value(nullptr);
        if (c == '-' || (c >= '0' && c <= '9'))
            return number();
        fail("unexpected character");
    }

    bool word(std::string_view w)
    {
        if (text_.substr(at_, w.size()) != w)
            return false;
        at_ += w.size();
        return true;
    }

    Value object()
    {
        expect('{');
        Object members;
        skip();
        if (take('}'))
            return Value(std::move(members));
        for (;;) {
            skip();
            std::string key = string();
            skip();
            expect(':');
            Value value = element();
            for (const auto &member : members)
                if (member.first == key)
                    fail("duplicate key");
            members.emplace_back(std::move(key), std::move(value));
            skip();
            if (take(','))
                continue;
            expect('}');
            return Value(std::move(members));
        }
    }

    Value array()
    {
        expect('[');
        Array items;
        skip();
        if (take(']'))
            return Value(std::move(items));
        for (;;) {
            items.push_back(element());
            skip();
            if (take(','))
                continue;
            expect(']');
            return Value(std::move(items));
        }
    }

    unsigned hex4()
    {
        if (at_ + 4 > text_.size())
            fail("truncated escape");
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[at_++];
            value <<= 4;
            if (c >= '0' && c <= '9')
                value |= unsigned(c - '0');
            else if (c >= 'a' && c <= 'f')
                value |= unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F')
                value |= unsigned(c - 'A' + 10);
            else
                fail("bad escape");
        }
        return value;
    }

    static void utf8(std::string &out, uint32_t cp)
    {
        if (cp < 0x80) {
            out += char(cp);
        } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }

    // Consume one shortest-form UTF-8 scalar, including in object keys.
    void raw_utf8(std::string &out, uint8_t lead)
    {
        if (lead < 0xc2 || lead > 0xf4)
            fail("invalid UTF-8 lead byte");
        const unsigned count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        uint32_t cp = lead & (0x3f >> count);
        for (unsigned i = 0; i < count; ++i) {
            if (at_ == text_.size() || (uint8_t(text_[at_]) & 0xc0) != 0x80)
                fail("invalid UTF-8 continuation");
            cp = (cp << 6) | (uint8_t(text_[at_++]) & 0x3f);
        }
        if ((count == 2 && cp < 0x800) || (count == 3 && cp < 0x10000) ||
            (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff)
            fail("invalid UTF-8 scalar");
        utf8(out, cp);
    }

    std::string string()
    {
        expect('"');
        std::string out;
        for (;;) {
            if (at_ >= text_.size())
                fail("unterminated string");
            const char c = text_[at_++];
            if (c == '"')
                return out;
            if (uint8_t(c) < 0x20)
                fail("control character in string");
            if (uint8_t(c) >= 0x80) {
                raw_utf8(out, uint8_t(c));
                continue;
            }
            if (c != '\\') {
                out += c;
                continue;
            }
            if (at_ >= text_.size())
                fail("unterminated escape");
            const char e = text_[at_++];
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                uint32_t cp = hex4();
                if (cp >= 0xD800 && cp < 0xDC00) {
                    if (!(take('\\') && take('u')))
                        fail("lone surrogate");
                    const uint32_t low = hex4();
                    if (low < 0xDC00 || low > 0xDFFF)
                        fail("bad surrogate pair");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    fail("lone low surrogate");
                }
                utf8(out, cp);
                break;
            }
            default: fail("bad escape");
            }
        }
    }

    Value number()
    {
        const std::size_t start = at_;
        bool real = false;
        take('-');
        if (at_ >= text_.size() || !(text_[at_] >= '0' && text_[at_] <= '9'))
            fail("bad number");
        if (text_[at_] == '0' && at_ + 1 < text_.size() && text_[at_ + 1] >= '0' && text_[at_ + 1] <= '9')
            fail("leading zero in number");
        while (at_ < text_.size() && text_[at_] >= '0' && text_[at_] <= '9')
            ++at_;
        if (take('.')) {
            real = true;
            if (at_ >= text_.size() || !(text_[at_] >= '0' && text_[at_] <= '9'))
                fail("bad number");
            while (at_ < text_.size() && text_[at_] >= '0' && text_[at_] <= '9')
                ++at_;
        }
        if (at_ < text_.size() && (text_[at_] == 'e' || text_[at_] == 'E')) {
            real = true;
            ++at_;
            if (at_ < text_.size() && (text_[at_] == '+' || text_[at_] == '-'))
                ++at_;
            if (at_ >= text_.size() || !(text_[at_] >= '0' && text_[at_] <= '9'))
                fail("bad number");
            while (at_ < text_.size() && text_[at_] >= '0' && text_[at_] <= '9')
                ++at_;
        }
        const std::string literal(text_.substr(start, at_ - start));
        if (!real) {
            errno = 0;
            char *end = nullptr;
            const long long value = std::strtoll(literal.c_str(), &end, 10);
            if (errno == ERANGE)
                fail("integer out of range");
            return Value(int64_t(value));
        }
        const double value = std::strtod(literal.c_str(), nullptr);
        if (!std::isfinite(value))
            fail("number out of range");
        return Value(value);
    }

    std::string_view text_;
    std::size_t      at_ = 0;
};

void write_value(std::string &out, const Value &value, unsigned indent, unsigned level);

void newline(std::string &out, unsigned indent, unsigned level)
{
    if (!indent)
        return;
    out += '\n';
    out.append(std::size_t(indent) * level, ' ');
}

void write_number(std::string &out, double d)
{
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.17g", d);
    out += buffer;
    bool plain = true;
    for (const char *p = buffer; *p; ++p)
        if (*p == '.' || *p == 'e' || *p == 'E' || *p == 'n' || *p == 'i')
            plain = false;
    if (plain)
        out += ".0";
}

void write_value(std::string &out, const Value &value, unsigned indent, unsigned level)
{
    struct Visitor
    {
        std::string &out;
        unsigned     indent, level;

        void operator()(std::nullptr_t) const { out += "null"; }
        void operator()(bool b) const { out += b ? "true" : "false"; }
        void operator()(int64_t i) const { out += std::to_string(i); }
        void operator()(double d) const { write_number(out, d); }
        void operator()(const std::string &s) const { out += quote(s); }
        void operator()(const Array &items) const
        {
            if (items.empty()) {
                out += "[]";
                return;
            }
            out += '[';
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i)
                    out += ',';
                newline(out, indent, level + 1);
                write_value(out, items[i], indent, level + 1);
            }
            newline(out, indent, level);
            out += ']';
        }
        void operator()(const Object &members) const
        {
            if (members.empty()) {
                out += "{}";
                return;
            }
            out += '{';
            for (std::size_t i = 0; i < members.size(); ++i) {
                if (i)
                    out += ',';
                newline(out, indent, level + 1);
                out += quote(members[i].first);
                out += indent ? ": " : ":";
                write_value(out, members[i].second, indent, level + 1);
            }
            newline(out, indent, level);
            out += '}';
        }
    };
    std::visit(Visitor{out, indent, level}, value.data);
}

} // anonymous namespace

Value parse(std::string_view text)
{
    return Parser(text).document();
}

std::string write(const Value &value, unsigned indent)
{
    std::string out;
    write_value(out, value, indent, 0);
    return out;
}

std::string quote(std::string_view text)
{
    std::string out = "\"";
    for (const char c : text) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (uint8_t(c) < 0x20) {
                char buffer[8];
                std::snprintf(buffer, sizeof buffer, "\\u%04x", unsigned(uint8_t(c)));
                out += buffer;
            } else {
                out += c;
            }
        }
    }
    out += '"';
    return out;
}

} /* namespace diollama::hw::json */
