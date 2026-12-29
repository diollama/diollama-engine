/*
 * Command.h - the commands a model accepts from the host.
 *
 * A command is a RoCC custom instruction: funct7 picks the command, and
 * each field is a bit slice of rs1 or rs2, read as (register >> low) &
 * mask(width), exactly as the Gemmini decoder and Studio's isa.py read
 * them. One CommandSpec is both the decoder the device runs and the
 * encoder a guest header is generated from, so the two sides cannot
 * drift. The rules Studio applies to a design's commands apply here:
 * names are identifiers of at most 63 characters, a register is rs1 or
 * rs2, a field lies within 64 bits, fields of one command do not overlap,
 * and no two commands of a model share a funct7 or a name.
 */
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "diollama/hw/Module.h"
#include "npu/isa/Command.h"

namespace diollama::hw
{

struct Field
{
    std::string name;
    uint8_t     reg;     /* 1: rs1, 2: rs2 */
    uint8_t     low;
    uint8_t     width;

    uint64_t mask() const noexcept
    {
        return (width >= 64 ? ~uint64_t{0} : (uint64_t{1} << width) - 1) << low;
    }
    uint64_t of(const npu::RawCommand &command) const noexcept
    {
        return ((reg == 1 ? command.rs1 : command.rs2) & mask()) >> low;
    }
    bool overlaps(const Field &other) const noexcept
    {
        return reg == other.reg && low < other.low + other.width && other.low < low + width;
    }
    std::string bits() const;   /* "rs1[31:0]" */
};

struct CommandSpec
{
    std::string        name;
    uint8_t            funct7 = 0;
    std::vector<Field> fields;
    uint32_t           queue    = 0;      /* commands the entry module holds before it stalls the host */
    bool               responds = false;  /* writes rd */

    const Field *field(std::string_view name) const noexcept;
    std::vector<uint64_t> decode(const npu::RawCommand &command) const;
    std::pair<uint64_t, uint64_t> encode(const std::map<std::string, uint64_t> &values) const;

    /* Throws CommandError with the first rule the spec breaks. */
    void validate() const;
};

struct Command
{
    CommandSpec   spec;
    const Module *entry;
    Source        where;
};

/* Throws CommandError when two commands share a funct7 or a name. */
void validate(const std::vector<Command> &commands);

class CommandError : public std::invalid_argument
{
public:
    CommandError(std::string command, const std::string &message)
        : std::invalid_argument(message), command_(std::move(command))
    {
    }
    const std::string &command() const noexcept { return command_; }

private:
    std::string command_;
};

} /* namespace diollama::hw */
