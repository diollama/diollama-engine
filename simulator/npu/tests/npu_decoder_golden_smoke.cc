/*
 * npu_decoder_golden_smoke.cc - decode real command streams from llama.cpp.
 *
 * Input: llama.cpp/ggml/src/ggml-gemmini/tests/golden/<geometry>.golden
 *
 *   GEOMETRY DIM=16 BANK_NUM=4 BANK_ROWS=2048 ACC_ROWS=512 MAX_BYTES=64
 *   CASE ...
 *     CMD f=<funct7> rs1=<value> rs2=<value>
 *     FENCE
 *
 * The files record funct7/rs1/rs2 only, not the 32-bit instruction word,
 * so each command is rebuilt with the canonical non-responding framing.
 * DRAM operands appear as "<buffer>+<offset>" (e.g. A+1024); their value
 * does not affect decoding, so they are mapped to arbitrary addresses.
 *
 * Passing means every command software actually sends is accepted and its
 * fields look plausible. Bit-exact field values are checked by
 * npu_decoder_smoke against hand-computed expectations.
 */
#include "npu/isa/Decoder.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace socmulator::npu;
using namespace socmulator::npu::isa;

/* "0x1234" -> 0x1234;  "A+1024" -> (1 << 40) + 1024. */
static uint64_t operand(const std::string &text)
{
    const auto plus = text.find('+');

    if (plus != std::string::npos)
        return (uint64_t(text[0] - 'A' + 1) << 40) + std::stoull(text.substr(plus + 1));
    return std::stoull(text, nullptr, 0);
}

/* value_of("f=8", "f=") -> "8"; throws if @token does not start with @key. */
static std::string value_of(const std::string &token, const std::string &key)
{
    if (token.rfind(key, 0) != 0)
        throw std::runtime_error("expected " + key + " in " + token);
    return token.substr(key.size());
}

/* Decode every CMD line of one file; return how many were checked. */
static size_t check_file(const std::string &path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);

    unsigned    dim      = 0;
    size_t      commands = 0;
    size_t      line_no  = 0;
    std::string line;

    while (std::getline(in, line)) {
        ++line_no;
        std::istringstream words(line);
        std::string        head;
        words >> head;

        if (head == "GEOMETRY") {
            std::string token;
            words >> token;
            dim = std::stoul(value_of(token, "DIM="));
            continue;
        }
        if (head != "CMD")
            continue;            /* CASE / SET_TILE_WS / FENCE / HASH lines */

        std::string f, a, b;
        words >> f >> a >> b;
        const auto funct7 = std::stoul(value_of(f, "f="));
        const auto rs1    = operand(value_of(a, "rs1="));
        const auto rs2    = operand(value_of(b, "rs2="));

        /* Canonical base framing: xd/xs1/xs2 = 0/1/1, rd = x0. */
        RawCommand c;
        c.instruction = uint32_t(funct7) << 25 | 1u << 13 | 1u << 12 | CUSTOM_OPCODE;
        c.rs1         = rs1;
        c.rs2         = rs2;

        const auto where   = path + ":" + std::to_string(line_no);
        const auto decoded = decode_command(c, Architecture::Gemmini);

        if (decoded.status != DecodeStatus::Ok ||
            static_cast<unsigned>(decoded.funct) != funct7)
            throw std::runtime_error(where + ": decode failed");

        /* Software never issues CONFIG_NORM on the default config. */
        if (decoded.funct == Funct::Config &&
            decode_config_kind(rs1) == ConfigKind::Normalization)
            throw std::runtime_error(where + ": unexpected CONFIG_NORM");

        /* Tile counts are positive; a padding never covers a whole tile. */
        if (decoded.funct == Funct::LoopWsBounds) {
            const auto bounds = decode_loop_ws_bounds(rs1, rs2);
            if (bounds.i == 0 || bounds.j == 0 || bounds.k == 0 ||
                bounds.pad_i >= dim || bounds.pad_j >= dim || bounds.pad_k >= dim)
                throw std::runtime_error(where + ": implausible LOOP_WS bounds");
        }
        ++commands;
    }

    if (dim == 0 || commands == 0)
        throw std::runtime_error(path + ": no GEOMETRY or commands");
    return commands;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        std::cerr << "usage: npu_decoder_golden_smoke <file.golden>...\n";
        return 2;
    }

    try {
        size_t total = 0;
        for (int i = 1; i < argc; ++i)
            total += check_file(argv[i]);
        std::cout << "GOLDEN_COMMANDS " << total << "\nNPU_DECODER_GOLDEN_PASS\n";
    } catch (const std::exception &e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
    return 0;
}
