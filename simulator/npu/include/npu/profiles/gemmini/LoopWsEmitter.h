#pragma once

#include "npu/profiles/gemmini/DatapathHelpers.h"
#include "npu/profiles/gemmini/Emitter.h"

namespace diollama::npu::gemmini
{

class LoopWsEmitter
{
public:
    /* LOOP_WS_CONFIG_* registers (RTL LoopMatmul loop_being_configured). */
    struct LoopConfig
    {
        isa::LoopWsBounds bounds;
        uint64_t a = 0, b = 0, d = 0, c = 0;              /* DRAM bases    */
        uint64_t a_stride = 0, b_stride = 0;               /* elements      */
        uint64_t d_stride = 0, c_stride = 0;
    };

    explicit LoopWsEmitter(bool apart = false) : apart_(apart)
    {
        static_assert(validate(emission::loop_ws), "LOOP_WS field sources incomplete");
    }

    const LoopConfig &config() const { return loop_; }
    void configure(WsRegister reg, const RawCommand &command);
    /* Faults precede the first emission. The device reports and retires the parent. */
    const char *expand_loop_ws(EmissionSink sink, const FootprintContext &ctx,
                               uint64_t &ignored_activation_commands);

private:
    bool       apart_; /* GeneratedProfile::loop_ws_apart */
    LoopConfig loop_;
    uint64_t   loops_started_ = 0;
    uint64_t   c_partition_   = 0;
};

} /* namespace diollama::npu::gemmini */
