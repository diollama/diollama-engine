#pragma once

#include "npu/runtime/Stream.h"

namespace diollama::npu::runtime
{

// Timing oracle, one call per clock, no event skipping. Between two
// registers all combinational admissions must succeed or none do.
class StreamReference
{
    struct Gate {
        UnitTiming timing;
        Tick next = 0;
    };

    struct Boundary {
        Channel channel;
        std::vector<Gate> gates;
        bool drain = false;

        bool admit(Tick now, Reservations &ports)
        {
            auto trial = ports;
            for (const auto &gate : gates) {
                if (gate.next > now)
                    return false;
                for (auto use : gate.timing.uses) {
                    use.edge += now;
                    if (!trial.grant(use))
                        return false;
                }
            }
            ports = std::move(trial);
            for (auto &gate : gates)
                gate.next = now + gate.timing.ii;
            return true;
        }
    };

public:
    explicit StreamReference(EdgeMode mode) : mode_(mode) {}

    void unit(UnitTiming timing)
    {
        timing.validate(mode_);
        const auto latency = timing.latency;
        path_.back().gates.push_back({std::move(timing)});
        for (uint32_t i = 0; i < latency; ++i)
            channel(ChannelKind::Pipeline, 1);
    }

    void channel(ChannelKind kind, std::size_t depth = 0)
    {
        path_.back().channel = Channel(kind, depth);
        if (kind == ChannelKind::Pipeline)
            path_.push_back({Channel(ChannelKind::Comb), {}});
    }

    Transfer step(std::optional<Transaction> input, bool sink_ready)
    {
        ports_.expire(now_);
        bool transfer = sink_ready;
        // Resolve downstream capacity first. A bubble cannot reserve ports.
        for (std::size_t i = path_.size(); i-- > 0;) {
            auto &b = path_[i];
            b.drain = transfer;
            const bool valid = i ? path_[i - 1].channel.buffered() : input.has_value();
            transfer = valid && b.channel.ready(b.drain) && b.admit(now_, ports_);
            if (mode_ == EdgeMode::NonStallable && valid && !transfer)
                throw std::logic_error("NonStallable transfer blocked");
        }
        if (!transfer)
            input.reset();
        for (auto &b : path_)
            input = b.channel.step(std::move(input), b.drain).output;
        ++now_;
        return {transfer, std::move(input)};
    }

private:
    EdgeMode mode_;
    Tick now_ = 0;
    Reservations ports_;
    std::vector<Boundary> path_{{Channel(ChannelKind::Comb), {}}};
};

} // namespace diollama::npu::runtime
