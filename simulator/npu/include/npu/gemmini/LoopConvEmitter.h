#pragma once

#include "npu/profiles/gemmini/DatapathHelpers.h"
#include "npu/profiles/gemmini/Emitter.h"

namespace diollama::npu::gemmini
{

class LoopConvEmitter
{
public:
    void configure(uint8_t index, const RawCommand &command);
    /* Faults precede the first emission. The device retires the raw command. */
    const char *expand_loop_conv(EmissionSink sink, const FootprintContext &ctx,
                                 uint64_t &ignored_training_conv_commands);

private:
    /* Six architectural LOOP_CONV configuration pairs, packed as in
     * LoopConv.scala CONFIG_1..6. Expansion decodes a stable copy. */
    struct ConvConfig
    {
        uint64_t rs1[6] = {};
        uint64_t rs2[6] = {};
    } conv_;
    uint64_t conv_started_     = 0;
    uint64_t conv_c_partition_ = 0;
};

} /* namespace diollama::npu::gemmini */
