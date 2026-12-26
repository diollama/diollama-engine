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
#include <cstdarg>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace diollama::npu
{

namespace
{

constexpr int DMA_TID  = 5;
constexpr int HART_TID = 16;

const char *const TRACK_NAMES[] = {"CONFIG", "LOAD", "EXECUTE", "STORE", "DMA"};

int tid(Unit unit) { return int(unit) + 1; }

/* Append printf-style text to @out; any length fits. */
[[gnu::format(printf, 2, 3)]] void append(std::string &out, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    va_list copy;
    va_copy(copy, args);
    const int n = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if (n > 0) {
        const std::size_t at = out.size();
        out.resize(at + std::size_t(n) + 1);
        std::vsnprintf(&out[at], std::size_t(n) + 1, format, args);
        out.resize(at + std::size_t(n));
    }
    va_end(args);
}

void count_arg(std::string &out, const char *name, uint64_t value, bool always = false)
{
    if (value || always)
        append(out, ",\"%s\":%" PRIu64, name, value);
}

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
    /* Readers: count args were recorded, so an absent count is zero. */
    emit("{\"ph\":\"M\",\"pid\":1,\"name\":\"diollama_counts\",\"args\":{\"version\":1}}");
}

ChromeTraceWriter::~ChromeTraceWriter()
{
    finish();
}

void ChromeTraceWriter::finish()
{
    if (closed_)
        return;
    for (auto &[name, track] : tracks_)
        emit_run(track);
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

void ChromeTraceWriter::track(const UnitTrack &unit)
{
    if (unit.tid == DMA_TID)
        throw std::invalid_argument("NPU track tid 5 reserved for DMA");
    if (unit.tid < 6 || (unit.tid >= HART_TID && unit.tid < (uint64_t{1} << 33)))
        throw std::invalid_argument("reserved NPU track tid " + std::to_string(unit.tid));
    if (unit.name.empty() || unit.name.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != std::string::npos)
        throw std::invalid_argument("invalid NPU track name: " + unit.name);
    for (const auto *name : {"CONFIG", "LOAD", "EXECUTE", "STORE", "DMA", "DMA_READ", "DMA_WRITE",
                             "cpu", "cores", "harts", "npu", "waits"})
        if (unit.name == name)
            throw std::invalid_argument("reserved NPU track name: " + unit.name);
    for (const auto &[name, track] : tracks_)
        if (unit.tid == track.unit.tid || unit.unit_id == track.unit.unit_id || unit.name == name)
            throw std::invalid_argument("duplicate NPU track: " + unit.name);
    tracks_[unit.name].unit = unit;
    std::string line;
    append(line, "{\"ph\":\"M\",\"pid\":1,\"tid\":%" PRIu64 ",\"name\":\"thread_name\","
                 "\"args\":{\"name\":\"%s\",\"unit_id\":%" PRIu32 ",\"kind\":\"%s\"}}",
           unit.tid, unit.name.c_str(), unit.unit_id, unit.stage ? "stage" : "command");
    emit(line.c_str());
}

void ChromeTraceWriter::span(const UnitSpan &event)
{
    auto &track = tracks_.at(event.unit);
    if (track.rows && event.command_id == track.command_id && event.parent_id == track.parent_id &&
        event.begin >= track.begin && event.begin <= track.end) {
        track.end = std::max(track.end, event.end);
        ++track.rows;
        return;
    }
    emit_run(track);
    track.begin      = event.begin;
    track.end        = event.end;
    track.command_id = event.command_id;
    track.parent_id  = event.parent_id;
    track.rows       = 1;
}

void ChromeTraceWriter::emit_run(Track &track)
{
    if (!track.rows)
        return;
    std::string line;
    append(line, "{\"ph\":\"X\",\"pid\":1,\"tid\":%" PRIu64 ",\"name\":\"%s\","
                 "\"ts\":%.6f,\"dur\":%.6f,\"args\":{\"command_id\":%" PRIu64
                 ",\"parent_id\":%" PRIu64 ",\"rows\":%" PRIu64 "}}",
           track.unit.tid, track.unit.name.c_str(), us(track.begin), us(track.end - track.begin),
           track.command_id, track.parent_id, track.rows);
    emit(line.c_str());
    track.rows = 0;
}

/* Remember Accepted and Issued ticks; write one slice at Retired. */
void ChromeTraceWriter::command(const CommandEvent &e)
{
    switch (e.stage) {
    case Stage::Accepted:
        live_[e.command_id] = {e.command_id, e.parent_id, e.hart_id, e.name,
                               e.tick, e.post_tick, "pending", false};
        return;
    case Stage::Issued:
        issued_[e.command_id] = e.tick;
        return;
    case Stage::Retired:
        break;
    }

    const auto issued   = issued_.find(e.command_id);
    const auto accepted = live_.find(e.command_id);
    const Tick start    = issued != issued_.end() ? issued->second : e.tick;
    const Tick queued   = accepted != live_.end() ? accepted->second.accepted : start;

    std::string line;
    append(line,
           "{\"ph\":\"X\",\"pid\":1,\"tid\":%d,\"name\":\"%s\","
           "\"ts\":%.6f,\"dur\":%.6f,\"args\":{\"command_id\":%" PRIu64
           ",\"hart\":%" PRIu32 ",\"queue_wait_us\":%.6f,\"faulted\":%s"
           ",\"parent_id\":%" PRIu64,
           tid(e.unit), e.name, us(start), us(e.tick - start),
           e.command_id, e.hart_id, us(start - queued),
           e.faulted ? "true" : "false", e.parent_id);
    if (e.post_tick)
        append(line, ",\"posted\":%.6f", us(e.post_tick));
    /* Loops carry their totals (zeros included); a generated command
     * carries nothing, its work is in its loop's totals. */
    const bool loop = e.has_loop || e.conv;
    if (loop || e.parent_id == 0) {
        count_arg(line, "macs", e.macs, loop);
        count_arg(line, "spad_reads", e.spad_reads, loop);
        count_arg(line, "spad_writes", e.spad_writes, loop);
        count_arg(line, "acc_reads", e.acc_reads, loop);
        count_arg(line, "acc_writes", e.acc_writes, loop);
    }
    if (e.conv)
        line += ",\"conv\":1";
    if (e.has_loop) {
        append(line,
               ",\"i\":%" PRIu32 ",\"j\":%" PRIu32 ",\"k\":%" PRIu32
               ",\"pad_i\":%" PRIu32 ",\"pad_j\":%" PRIu32 ",\"pad_k\":%" PRIu32
               ",\"c\":%" PRIu64 ",\"c_stride\":%" PRIu64 ",\"full_c\":%d"
               ",\"resadd\":%d",
               e.i, e.j, e.k, e.pad_i, e.pad_j, e.pad_k, e.c_base, e.c_stride,
               int(e.full_c), int(e.resadd));
        if (e.df)
            append(line, ",\"df\":\"%s\"", e.df);
    }
    line += "}}";
    emit(line.c_str());

    if (issued != issued_.end())
        issued_.erase(issued);
    if (accepted != live_.end())
        live_.erase(accepted);
}

void ChromeTraceWriter::unfinished_event(const char *at, const UnfinishedCommand &c)
{
    std::string line;
    append(line,
           "{\"ph\":\"i\",\"s\":\"g\",\"pid\":1,\"name\":\"diollama_unfinished\","
           "\"ts\":%.6f,\"args\":{\"command_id\":%" PRIu64 ",\"parent_id\":%" PRIu64
           ",\"name\":\"%s\",\"hart\":%" PRIu32 ",\"reason\":\"%s\"",
           us(c.accepted), c.command_id, c.parent_id, c.name, c.hart_id, c.reason);
    if (c.posted)
        append(line, ",\"posted\":%.6f", us(c.posted));
    if (c.queued)
        line += ",\"queued\":true";
    if (at)
        append(line, ",\"at\":\"%s\"", at);
    line += "}}";
    emit(line.c_str());
}

void ChromeTraceWriter::mark_unfinished(Tick, const char *at,
                                        const std::vector<UnfinishedCommand> &others)
{
    std::vector<const UnfinishedCommand *> pending;
    pending.reserve(live_.size());
    for (const auto &[id, c] : live_)
        pending.push_back(&c);
    std::sort(pending.begin(), pending.end(), [](const auto *a, const auto *b) {
        return a->accepted != b->accepted ? a->accepted < b->accepted
                                          : a->command_id < b->command_id;
    });
    std::unordered_set<uint64_t> written;
    for (const auto *c : pending) {
        unfinished_event(at, *c);
        written.insert(c->command_id);
    }
    for (const auto &c : others)
        if (written.insert(c.command_id).second)
            unfinished_event(at, c);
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

} /* namespace diollama::npu */
