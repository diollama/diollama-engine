/*
 * ChromeTrace.cc - Chrome trace JSON writer (see ChromeTrace.h).
 *
 * Track ids (tid): unit + 1 for the four command units, DMA_TID for memory,
 * HART_TID + hart for host threads (named on first use).
 * Every name written is a static ASCII mnemonic, so no JSON escaping is
 * needed.
 */
#include "npu/ChromeTrace.h"

#include <cinttypes>
#include <cstdio>

namespace socmulator::npu
{

namespace
{

constexpr int DMA_TID  = 5;
constexpr int HART_TID = 16;

const char *const TRACK_NAMES[] = {"CONFIG", "LOAD", "EXECUTE", "STORE", "DMA"};

int tid(Unit unit) { return int(unit) + 1; }

} /* anonymous namespace */

ChromeTraceWriter::ChromeTraceWriter(std::ostream &out, double ticks_per_us)
    : out_(out), ticks_per_us_(ticks_per_us)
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

/* One async slice per request: "b" when issued, "e" when handled. */
void ChromeTraceWriter::memory(const MemoryEvent &e)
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
