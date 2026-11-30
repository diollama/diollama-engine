/*
 * ChromeTrace.cc - Chrome trace JSON writer (see ChromeTrace.h).
 *
 * Track ids (tid): unit + 1 for the four command units, DMA_TID for memory
 * (one span per command and direction, or one per request),
 * HART_TID + hart for host threads (named on first use).
 * Every name written is a static ASCII mnemonic, so no JSON escaping is
 * needed.
 */
#include "npu/ChromeTrace.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <vector>

namespace socmulator::npu
{

namespace
{

constexpr int DMA_TID  = 5;
constexpr int HART_TID = 16;

const char *const TRACK_NAMES[] = {"CONFIG", "LOAD", "EXECUTE", "STORE", "DMA"};

int tid(Unit unit) { return int(unit) + 1; }

} /* anonymous namespace */

/* Earliest request of a command, over both directions. */
Tick ChromeTraceWriter::start(const std::array<DmaSpan, 2> &spans)
{
    if (!spans[0].requests)
        return spans[1].first;
    if (!spans[1].requests)
        return spans[0].first;
    return std::min(spans[0].first, spans[1].first);
}

ChromeTraceWriter::ChromeTraceWriter(std::ostream &out, double ticks_per_us, bool dma_requests)
    : out_(out), ticks_per_us_(ticks_per_us), dma_requests_(dma_requests)
{
    out_ << "[";
    char line[160];
    for (int t = 1; t <= DMA_TID; ++t) {
        std::snprintf(line, sizeof line,
                      "{\"ph\":\"M\",\"pid\":1,\"tid\":%d,\"name\":\"thread_name\","
                      "\"args\":{\"name\":\"%s\"}}",
                      t, TRACK_NAMES[t - 1]);
        emit(line);
    }
}

ChromeTraceWriter::~ChromeTraceWriter()
{
    finish();
}

void ChromeTraceWriter::finish()
{
    if (closed_)
        return;
    /*
     * A command's requests can outlive its Retired event (MVOUT posts
     * writes), so summary spans are complete only at the end of the run.
     */
    std::vector<uint64_t> ids;
    ids.reserve(dma_.size());
    for (const auto &[id, spans] : dma_)
        ids.push_back(id);
    std::sort(ids.begin(), ids.end(), [this](uint64_t a, uint64_t b) {
        return start(dma_[a]) < start(dma_[b]);
    });
    for (const uint64_t id : ids)
        for (int dir = 0; dir < 2; ++dir)
            if (dma_[id][dir].requests)
                emit_dma(id, dir == 0 ? MemoryOp::Read : MemoryOp::Write, dma_[id][dir]);
    dma_.clear();
    out_ << "\n]\n";
    out_.flush();
    closed_ = true;
}

void ChromeTraceWriter::emit(const char *json)
{
    if (closed_)
        return;
    out_ << (first_ ? "\n" : ",\n") << json;
    first_ = false;
}

/* Remember Accepted and Issued ticks; write one slice at Retired. */
void ChromeTraceWriter::command(const CommandEvent &e)
{
    switch (e.stage) {
    case Stage::Accepted:
        accepted_[e.command_id] = e.tick;
        return;
    case Stage::Issued:
        issued_[e.command_id] = e.tick;
        return;
    case Stage::Retired:
        break;
    }

    const auto issued   = issued_.find(e.command_id);
    const auto accepted = accepted_.find(e.command_id);
    const Tick start    = issued != issued_.end() ? issued->second : e.tick;
    const Tick queued   = accepted != accepted_.end() ? accepted->second : start;

    char line[320];
    std::snprintf(line, sizeof line,
                  "{\"ph\":\"X\",\"pid\":1,\"tid\":%d,\"name\":\"%s\","
                  "\"ts\":%.6f,\"dur\":%.6f,\"args\":{\"command_id\":%" PRIu64
                  ",\"hart\":%" PRIu32 ",\"queue_wait_us\":%.6f,\"faulted\":%s"
                  ",\"parent_id\":%" PRIu64 "}}",
                  tid(e.unit), e.name, us(start), us(e.tick - start),
                  e.command_id, e.hart_id, us(start - queued),
                  e.faulted ? "true" : "false", e.parent_id);
    emit(line);

    if (issued != issued_.end())
        issued_.erase(issued);
    if (accepted != accepted_.end())
        accepted_.erase(accepted);

}

void ChromeTraceWriter::hart_wait(uint32_t hart, const char *name, Tick start, Tick end)
{
    char line[240];
    if (!hart_named_[hart]) {
        std::snprintf(line, sizeof line,
                      "{\"ph\":\"M\",\"pid\":1,\"tid\":%" PRIu32 ",\"name\":\"thread_name\","
                      "\"args\":{\"name\":\"HART %" PRIu32 "\"}}",
                      HART_TID + hart, hart);
        emit(line);
        hart_named_[hart] = true;
    }
    std::snprintf(line, sizeof line,
                  "{\"ph\":\"X\",\"pid\":1,\"tid\":%" PRIu32 ",\"name\":\"%s\","
                  "\"ts\":%.6f,\"dur\":%.6f}",
                  HART_TID + hart, name, us(start), us(end - start));
    emit(line);
}

/*
 * Summary mode: fold each request into its command's span for that
 * direction; finish() writes the spans.
 */
void ChromeTraceWriter::memory(const MemoryEvent &e)
{
    if (dma_requests_) {
        memory_request(e);
        return;
    }
    DmaSpan &span = dma_[e.command_id][e.op == MemoryOp::Read ? 0 : 1];
    if (!e.done) {
        if (span.requests == 0)
            span.first = e.tick;
        ++span.requests;
        request_issued_[e.request_id] = e.tick;
        return;
    }
    const auto issued = request_issued_.find(e.request_id);
    if (issued != request_issued_.end()) {
        const Tick latency = e.tick - issued->second;
        span.latency_sum += latency;
        span.latency_max = latency > span.latency_max ? latency : span.latency_max;
        request_issued_.erase(issued);
    }
    span.bytes += e.size;
    span.last = e.tick > span.last ? e.tick : span.last;
}

/* One async slice per command and direction, args summarising its requests. */
void ChromeTraceWriter::emit_dma(uint64_t command_id, MemoryOp op, const DmaSpan &s)
{
    const char *name = op == MemoryOp::Read ? "DMA_READ" : "DMA_WRITE";
    const Tick  end  = s.last > s.first ? s.last : s.first;
    char        line[400];
    ++dma_id_;
    std::snprintf(line, sizeof line,
                  "{\"ph\":\"b\",\"cat\":\"dma\",\"pid\":1,\"tid\":%d,"
                  "\"id\":%" PRIu64 ",\"name\":\"%s\",\"ts\":%.6f,"
                  "\"args\":{\"command_id\":%" PRIu64 ",\"bytes\":%" PRIu64
                  ",\"requests\":%" PRIu32 ",\"mean_latency_us\":%.6f"
                  ",\"max_latency_us\":%.6f}}",
                  DMA_TID, dma_id_, name, us(s.first), command_id, s.bytes, s.requests,
                  us(s.latency_sum) / s.requests, us(s.latency_max));
    emit(line);
    std::snprintf(line, sizeof line,
                  "{\"ph\":\"e\",\"cat\":\"dma\",\"pid\":1,\"tid\":%d,"
                  "\"id\":%" PRIu64 ",\"name\":\"%s\",\"ts\":%.6f}",
                  DMA_TID, dma_id_, name, us(end));
    emit(line);
}

/* Per-request mode: one async slice per request, "b" when issued, "e" when handled. */
void ChromeTraceWriter::memory_request(const MemoryEvent &e)
{
    char line[320];
    std::snprintf(line, sizeof line,
                  "{\"ph\":\"%s\",\"cat\":\"dma\",\"pid\":1,\"tid\":%d,"
                  "\"id\":%" PRIu64 ",\"name\":\"%s\",\"ts\":%.6f,"
                  "\"args\":{\"command_id\":%" PRIu64 ",\"address\":%" PRIu64
                  ",\"bytes\":%" PRIu32 "}}",
                  e.done ? "e" : "b", DMA_TID, e.request_id,
                  e.op == MemoryOp::Read ? "DMA_READ" : "DMA_WRITE", us(e.tick),
                  e.command_id, e.address, e.size);
    emit(line);
}

} /* namespace socmulator::npu */
