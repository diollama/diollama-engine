/*
 * ChromeTrace.h - TraceSink writing Chrome trace JSON (opens in Perfetto
 * and chrome://tracing).
 *
 * Layout of the timeline:
 *
 *   track      CONFIG / LOAD / EXECUTE / STORE   one slice per command,
 *                                                 Issued -> Retired
 *   track      DMA                                one async slice per
 *                                                 command and direction
 *                                                 (first issue -> last
 *                                                 completion; args: bytes,
 *                                                 requests, mean and max
 *                                                 request latency), or per
 *                                                 memory request with
 *                                                 @dma_requests
 *   track      HART n                             host-side waits, e.g. a
 *                                                 fence held by the device
 *
 * Slice args carry command_id, hart, the queue wait (Accepted -> Issued)
 * and whether the command faulted; "posted" when the post tick is known;
 * nonzero work counts (macs, *_rows) of standalone commands; loop totals
 * on LOOP_WS (plus its geometry) and LOOP_CONV_WS slices. A leading
 * diollama_counts metadata event says count args were recorded, so an
 * absent count means zero. A generated unit has one slice per unbroken run
 * of rows of a command (args.rows of them): one per row would be gigabytes
 * for a unit on the array's wires. Ticks are converted to microseconds, the unit
 * of the format, with @ticks_per_us.
 */
#pragma once

#include <array>
#include <cstdint>
#include <ostream>
#include <unordered_map>
#include <vector>

#include "npu/Trace.h"

namespace diollama::npu
{

class ChromeTraceWriter final : public TraceSink
{
public:
    ChromeTraceWriter(std::ostream &out, double ticks_per_us, bool dma_requests = false);
    ~ChromeTraceWriter();

    ChromeTraceWriter(const ChromeTraceWriter &)            = delete;
    ChromeTraceWriter &operator=(const ChromeTraceWriter &) = delete;

    void command(const CommandEvent &event) override;
    void track(const UnitTrack &unit) override;
    void span(const UnitSpan &event) override;
    void memory(const MemoryEvent &event) override;

    /* A host thread @hart waited on the device from @start to @end. */
    void hart_wait(uint32_t hart, const char *name, Tick start, Tick end);

    /*
     * The run is cut at @now (simulation does not advance): write one
     * diollama_unfinished instant event per command accepted but not
     * retired, and per entry of @others (commands still queued in the
     * frontend; from the device, retired stores with buffered packets or
     * outstanding write requests). @at (static string or nullptr) tags
     * the cut, e.g. "roi_end". A command is reported once.
     */
    void mark_unfinished(Tick now, const char *at,
                         const std::vector<UnfinishedCommand> &others = {});

    /* Close the JSON array; later events are dropped. Called by the dtor. */
    void finish();

private:
    struct DmaSpan
    {
        Tick     first       = 0;
        Tick     last        = 0;
        uint64_t bytes       = 0;
        uint32_t requests    = 0;
        Tick     latency_sum = 0;
        Tick     latency_max = 0;
    };

    struct Track
    {
        UnitTrack unit;
        /* A run of rows not written yet. */
        Tick      begin = 0, end = 0;
        uint64_t  command_id = 0, parent_id = 0;
        uint64_t  rows = 0;
    };

    void   emit(const char *json);
    void   emit_run(Track &track);
    void   memory_request(const MemoryEvent &event);
    void   emit_dma(uint64_t command_id, MemoryOp op, const DmaSpan &span);
    static Tick start(const std::array<DmaSpan, 2> &spans);
    double us(Tick tick) const noexcept { return double(tick) / ticks_per_us_; }

    std::ostream &out_;
    double        ticks_per_us_;
    bool          dma_requests_;
    bool          first_  = true;
    bool          closed_ = false;
    uint64_t      dma_id_ = 0;

    void unfinished_event(const char *at, const UnfinishedCommand &c);

    /* Accepted, not retired: command_id -> what a cut reports. */
    std::unordered_map<uint64_t, UnfinishedCommand> live_;
    std::unordered_map<uint64_t, Tick> issued_;
    std::unordered_map<uint32_t, bool> hart_named_;
    std::unordered_map<std::string, Track> tracks_;

    /* Summary mode: per command, one span per direction (0 read, 1 write). */
    std::unordered_map<uint64_t, std::array<DmaSpan, 2>> dma_;
    std::unordered_map<uint64_t, Tick>                   request_issued_;
};

} /* namespace diollama::npu */
