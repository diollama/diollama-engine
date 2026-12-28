// NPU for workloads/llama/fastforward.py: the same device as gem5, in functional mode
// by default (DIOLLAMA_FFG_TIMED=1 selects timed execution). A command runs
// to completion before ffg_issue returns; DMA addresses are guest virtual addresses translated
// by the caller (an absent page is a DMA fault; this shim allocates nothing, while gem5's NpuBridge
// can allocate through fixupFault, see docs/diollama-sdk.md 7.4), data moves in the caller's physical
// memory. Every model fault is kept with its command id and hart (ffg_fault_at).
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/runtime/DeviceFactory.h"

namespace npu = diollama::npu;

extern "C" typedef int64_t (*ffg_translate)(uint64_t vaddr, int write);

namespace {

class Host final : public npu::DeviceHost
{
  public:
    Host(uint8_t *phys, uint64_t phys_size, ffg_translate tr, npu::Tick period)
        : phys_(phys), size_(phys_size), tr_(tr), period_(period) {}

    // Python adds mappings lazily; only cache successful lookups. Unmap can
    // change an existing mapping and clears the cache before the guest resumes.
    void invalidate_translations() { translations_.fill({}); }

    npu::Device *device = nullptr;
    bool blocked = false;
    bool has_response = false;
    uint64_t response_id = 0, response_value = 0;
    struct Fault
    {
        uint64_t command_id;
        uint32_t hart;
        std::string reason;
    };
    uint64_t dma_faults = 0;
    uint32_t hart = 0; // hart of the command being run (a command completes before the next is issued)
    std::vector<Fault> faults;
    npu::Tick now = 0;

    void schedule_wakeup(npu::Tick when) override { push(when, Kind::Wakeup); }
    void memory_requests_pending(npu::Tick t) override
    {
        while (auto r = device->memory_port().take_request()) {
            push(t + period_, Kind::Memory, r->id);
            inflight_.push_back(std::move(*r));
        }
    }
    void command_unstalled(npu::Tick) override { blocked = false; }
    void response_ready(npu::Tick, uint64_t id, uint64_t value) override
    {
        has_response = true;
        response_id = id;
        response_value = value;
    }
    void model_fault(npu::Tick, uint64_t command_id, const char *reason) override
    {
        faults.push_back({command_id, hart, reason});
    }

    bool step()
    {
        if (events_.empty())
            return false;
        Event e = events_.top();
        events_.pop();
        now = std::max(now, e.when);
        if (e.kind == Kind::Wakeup) {
            device->run_until(now);
        } else {
            complete(e.id);
            device->on_memory_response(now);
        }
        return true;
    }

  private:
    enum class Kind : uint8_t { Wakeup, Memory };
    struct Event
    {
        npu::Tick when;
        uint64_t order;
        Kind kind;
        uint64_t id;
        bool operator>(const Event &o) const { return when != o.when ? when > o.when : order > o.order; }
    };
    void push(npu::Tick when, Kind kind, uint64_t id = 0) { events_.push({when, order_++, kind, id}); }

    int64_t translate(uint64_t page, bool write)
    {
        const uint64_t vpn = page >> 12;
        auto &entry = translations_[((vpn ^ (vpn >> 11)) * 2 + write) % translations_.size()];
        if (entry.pa >= 0 && entry.page == page)
            return entry.pa;
        const int64_t pa = tr_(page, write);
        if (pa >= 0 && size_ >= 4096 && uint64_t(pa) <= size_ - 4096)
            entry = {page, pa};
        else
            return -1;
        return pa;
    }

    bool span(uint64_t vaddr, uint32_t size, bool write)
    {
        pieces_.clear();
        for (uint32_t off = 0; off < size;) {
            const uint64_t va = vaddr + off;
            const uint32_t n = std::min<uint64_t>(size - off, 4096 - va % 4096);
            const int64_t pa = translate(va & ~uint64_t(4095), write);
            if (pa < 0)
                return false;
            pieces_.push_back({uint64_t(pa) + va % 4096, n});
            off += n;
        }
        return true;
    }

    void complete(uint64_t id)
    {
        auto it = inflight_.begin();
        while (it != inflight_.end() && it->id != id)
            ++it;
        const npu::MemoryRequest &req = it->request;
        npu::MemoryResponse resp{id, npu::MemoryStatus::Ok, {}};
        const bool write = req.op == npu::MemoryOp::Write;
        if (!span(req.address, req.size, write)) {
            ++dma_faults;
            resp.status = npu::MemoryStatus::Error;
        } else if (!write) {
            resp.data.resize(req.size);
            uint32_t at = 0;
            for (auto &[pa, n] : pieces_) {
                std::memcpy(resp.data.data() + at, phys_ + pa, n);
                at += n;
            }
        } else {
            uint32_t at = 0;
            for (auto &[pa, n] : pieces_) {
                std::memcpy(phys_ + pa, req.data.data() + at, n);
                at += n;
            }
        }
        inflight_.erase(it);
        device->memory_port().complete(std::move(resp));
    }

    uint8_t *phys_;
    uint64_t size_;
    ffg_translate tr_;
    struct Translation
    {
        uint64_t page = 0;
        int64_t pa = -1;
    };
    std::array<Translation, 4096> translations_{};
    std::vector<std::pair<uint64_t, uint32_t>> pieces_;
    npu::Tick period_;
    uint64_t order_ = 0;
    std::deque<npu::IssuedMemoryRequest> inflight_;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events_;
};

struct Shim
{
    Host host;
    std::unique_ptr<npu::Device> device;
    uint64_t next_id = 0;
    Shim(const char *profile, uint8_t *phys, uint64_t size, ffg_translate tr,
         const npu::ProfileConfig &config, const npu::gemmini::GemminiTiming &t)
        : host(phys, size, tr, t.clock.period),
          device(npu::DeviceFactory::instance().create(profile, npu::HostInterface::RoCC, host, config, t))
    {
        host.device = device.get();
    }
};

} // namespace

extern "C" {

// p: input_bits, array_output_bits, accumulator_bits, dim, spad_banks, spad_bank_rows, acc_banks,
// acc_rows, dma_max_bytes, dma_bus_bits, dataflow (0 both, 1 ws, 2 os), period, rs_entries_load,
// rs_entries_execute, rs_entries_store, serial, dma_requests_in_flight, xacts_per_stream,
// sp_read_delay, acc_scale_latency, config_cycles, load_commands_in_flight,
// store_commands_in_flight, ex_in_flight, ex_min_rows, ex_latency_cycles,
// precision (0 int8, 1 fp32, 2 fp16, 3 bf16, or for the inputs, the results and the accumulator, 16 bits
// each from the lowest: exponent bits << 8 | significand bits, 0 where it is left out), mesh_hop_cycles (0 auto), mesh_output_delay (-1 auto),
// acc_scale_units (0 one per lane)
void *ffg_create_profile(const char *profile, const int64_t *p, uint8_t *phys,
                         uint64_t phys_size, ffg_translate tr, char *err, int err_len)
{
    npu::ProfileConfig config;
    auto &c = config.geometry;
    c.input_bits = p[0];
    c.array_output_bits = p[1];
    c.accumulator_bits = p[2];
    c.dim = p[3];
    c.spad_banks = p[4];
    c.spad_bank_rows = p[5];
    c.acc_banks = p[6];
    c.acc_rows = p[7];
    c.dma_max_bytes = p[8];
    c.dma_bus_bits = p[9];
    c.dataflow = p[10] == 0 ? npu::Dataflow::Both : p[10] == 1 ? npu::Dataflow::WeightStationary
                                                                : npu::Dataflow::OutputStationary;
    npu::gemmini::GemminiTiming t;
    t.clock = npu::Clock{npu::Tick(p[11])};
    t.rs_entries_load = p[12];
    t.rs_entries_execute = p[13];
    t.rs_entries_store = p[14];
    t.serial = p[15];
    t.dma_requests_in_flight = p[16];
    t.xacts_per_stream = p[17];
    t.sp_read_delay = p[18];
    t.acc_scale_latency = p[19];
    t.config_cycles = p[20];
    t.load_commands_in_flight = p[21];
    t.store_commands_in_flight = p[22];
    t.ex_in_flight = p[23];
    t.ex_min_rows = p[24];
    t.ex_latency_cycles = p[25];
    using npu::Precision;
    constexpr Precision usual[] = {Precision::Int8, Precision::Fp32, Precision::Fp16, Precision::Bf16};
    if (p[26] >= 0 && p[26] < 4) {
        c.precision = usual[p[26]];
    } else {
        const auto type = [&](int at) { return Precision{uint8_t(p[26] >> (at * 16 + 8)), uint8_t(p[26] >> at * 16)}; };
        c.precision = type(0);
        c.array_output = type(1);
        if (type(2).is_float())
            c.accumulator = type(2);
    }
    const char *timed = std::getenv("DIOLLAMA_FFG_TIMED");
    t.functional = !timed || std::strcmp(timed, "1") != 0;
    try {
        if (p[27] < 0 || p[27] > UINT32_MAX)
            throw std::invalid_argument("mesh_hop_cycles must fit an unsigned 32-bit value");
        if (p[28] < -1 || p[28] >= UINT32_MAX)
            throw std::invalid_argument("mesh_output_delay must be -1 or in 0..4294967294");
        t.mesh_hop_cycles = static_cast<uint32_t>(p[27]);
        t.mesh_output_delay = static_cast<uint32_t>(p[28]);
        t.acc_scale_units = static_cast<uint32_t>(p[29]);
        return new Shim(profile ? profile : "", phys, phys_size, tr, config, t);
    } catch (const std::exception &e) {
        std::snprintf(err, err_len, "%s", e.what());
        return nullptr;
    }
}

void *ffg_create(const int64_t *p, uint8_t *phys, uint64_t phys_size, ffg_translate tr, char *err, int err_len)
{
    return ffg_create_profile("gemmini", p, phys, phys_size, tr, err, err_len);
}

// Run one RoCC command to completion. Returns 1 and sets *rd when the command answers.
int ffg_issue(void *h, uint32_t inst, uint64_t rs1, uint64_t rs2, uint32_t hart, uint64_t *rd)
{
    auto &s = *static_cast<Shim *>(h);
    npu::RawCommand cmd;
    cmd.command_id = s.next_id++;
    cmd.hart_id = hart;
    cmd.instruction = inst;
    cmd.rs1 = rs1;
    cmd.rs2 = rs2;
    s.host.has_response = false;
    s.host.hart = hart;
    while (s.device->try_accept(cmd, s.host.now) == npu::Accept::Stall) {
        s.host.blocked = true;
        while (s.host.blocked && s.host.step()) {
        }
    }
    while (s.host.step()) {
    }
    if (s.host.has_response && s.host.response_id == cmd.command_id) {
        *rd = s.host.response_value;
        return 1;
    }
    return 0;
}

uint64_t ffg_faults(void *h) { return static_cast<Shim *>(h)->host.faults.size(); }
uint64_t ffg_dma_faults(void *h) { return static_cast<Shim *>(h)->host.dma_faults; }
void ffg_invalidate_translations(void *h) { static_cast<Shim *>(h)->host.invalidate_translations(); }
const char *ffg_last_fault(void *h)
{
    const auto &f = static_cast<Shim *>(h)->host.faults;
    return f.empty() ? "" : f.back().reason.c_str();
}
uint64_t ffg_fault_count(void *h) { return ffg_faults(h); }

// Fault i (0 = first): its command id and hart, and its reason copied into reason_buf (NUL terminated,
// cut to len). Returns 0 when i is out of range.
int ffg_fault_at(void *h, uint64_t i, uint64_t *cmd_id, uint32_t *hart, char *reason_buf, int len)
{
    const auto &f = static_cast<Shim *>(h)->host.faults;
    if (i >= f.size())
        return 0;
    *cmd_id = f[i].command_id;
    *hart = f[i].hart;
    if (len > 0)
        std::snprintf(reason_buf, len, "%s", f[i].reason.c_str());
    return 1;
}
void ffg_destroy(void *h) { delete static_cast<Shim *>(h); }
}
