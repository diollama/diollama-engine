#include <libriscv/machine.hpp>
#include <libriscv/rv32i_instr.hpp>
#include <cstdio>
#include <cstring>

using Machine = riscv::Machine<riscv::RISCV64>;
using Memory = riscv::Memory<riscv::RISCV64>;
using Page = riscv::Page;
using Translate = void *(*)(uint64_t);
using Event = int (*)(uint64_t, uint32_t);

bool ffr_exec_fp(riscv::Registers<riscv::RISCV64> &, uint32_t);

static auto options()
{
    riscv::MachineOptions<riscv::RISCV64> opts;
    opts.use_memory_arena = false;
    return opts;
}

struct Engine {
    Machine m{options()};
    Translate translate;
    bool stop = false;
    uint64_t retired = 0;
    uint64_t exec_page = UINT64_MAX;
    const uint8_t *exec_data = nullptr;

    const uint8_t *fetch(uint64_t va)
    {
        auto page = va / Page::size();
        if (page != exec_page) {
            const auto &p = m.memory.get_pageno(page);
            exec_data = p.data();
            exec_page = page;
        }
        return exec_data + va % Page::size();
    }

    riscv::rv32i_instruction instruction(uint64_t pc)
    {
        if (pc & 1)
            throw riscv::MachineException(riscv::INVALID_ALIGNMENT, "unaligned instruction", pc);
        riscv::rv32i_instruction insn{};
        auto *code = fetch(pc);
        if (pc % Page::size() != Page::size() - 2)
            std::memcpy(&insn.whole, code, 4);
        else {
            std::memcpy(&insn.half[0], code, 2);
            if (insn.is_long())
                std::memcpy(&insn.half[1], fetch(pc + 2), 2);
        }
        return insn;
    }

    Page &map(Memory &mem, uint64_t page)
    {
        const uint64_t va = page * Page::size();
        auto *p = translate(va);
        if (!p)
            throw riscv::MachineException(riscv::PROTECTION_FAULT, "unmapped page", va);
        return mem.allocate_page(page, riscv::PageAttributes{.exec = true, .non_owning = true},
                                 reinterpret_cast<riscv::PageData *>(p));
    }

    explicit Engine(Translate cb) : translate(cb)
    {
        m.memory.set_page_fault_handler([this](Memory &mem, uint64_t page, bool) -> Page & {
            return map(mem, page);
        });
        m.memory.set_page_readf_handler([this](const Memory &mem, uint64_t page) -> const Page & {
            return map(const_cast<Memory &>(mem), page);
        });
    }
};

extern "C" {

Engine *ffr_create(Translate translate, char *error, size_t n)
{
    try {
        return new Engine{translate};
    } catch (const std::exception &e) {
        std::snprintf(error, n, "%s", e.what());
        return nullptr;
    }
}

void ffr_destroy(Engine *e)
{
    delete e;
}

void ffr_unmap(Engine *e, uint64_t va, size_t n)
{
    e->exec_page = UINT64_MAX;
    e->m.memory.free_pages(va, n);
}

uint64_t ffr_read(Engine *e, unsigned reg)
{
    return reg == 32 ? e->m.cpu.pc() : e->m.cpu.reg(reg);
}

void ffr_write(Engine *e, unsigned reg, uint64_t value)
{
    if (reg == 32)
        e->m.cpu.registers().pc = value;
    else if (reg)
        e->m.cpu.reg(reg) = value;
}

void ffr_save(Engine *e, uint64_t *state)
{
    auto &r = e->m.cpu.registers();
    for (unsigned i = 0; i < 32; ++i) {
        state[i] = r.get(i);
        state[32 + i] = r.getfl(i).i64;
    }
    state[64] = r.fcsr().whole;
    state[65] = r.pc;
}

void ffr_load(Engine *e, const uint64_t *state)
{
    auto &r = e->m.cpu.registers();
    for (unsigned i = 0; i < 32; ++i) {
        r.get(i) = state[i];
        r.getfl(i).load_u64(state[32 + i]);
    }
    r.fcsr().whole = state[64];
}

void ffr_stop(Engine *e)
{
    e->stop = true;
}

uint64_t ffr_retired(Engine *e)
{
    return e->retired;
}

// No decode penalties or block-level overshoot in the retired-instruction quantum.
int ffr_run(Engine *e, uint64_t pc, uint64_t budget, Event event, char *error, size_t n)
{
    auto &cpu = e->m.cpu;
    auto &r = cpu.registers();
    r.pc = pc;
    e->stop = false;
    try {
        uint64_t i = 0;
        for (; !e->stop && i < budget; ++i) {
            const auto insn = e->instruction(r.pc);
            const uint32_t w = insn.whole, op = w & 0x7f;
            const bool ecall = w == 0x73;
            if (insn.is_long() && (ecall || op == 0x0b || op == 0x7b ||
                ((w & 0x000ff07f) == 0x00002073 && w >> 20 >= 0xc00 && w >> 20 <= 0xc02))) {
                const auto at = r.pc;
                if (ecall)
                    r.pc += 4;
                if (event(at, w))
                    break;
            } else {
                if (!insn.is_long() || (op != 0x53 && (op & 0x73) != 0x43) || !ffr_exec_fp(r, w))
                    cpu.execute(insn);
                r.pc += insn.length();
            }
        }
        e->retired = i;
        return 0;
    } catch (const riscv::MachineException &ex) {
        std::snprintf(error, n, "%s (data=%#llx)", ex.what(),
                      static_cast<unsigned long long>(ex.data()));
    } catch (const std::exception &ex) {
        std::snprintf(error, n, "%s", ex.what());
    }
    return -1;
}

}
