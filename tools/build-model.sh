#!/usr/bin/env bash
# Run inside diollama-gem5-dev with the pinned gem5 checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
(
    cd gem5
    if [[ ! -f build/RISCV/gem5.build/config ]]; then
        scons defconfig build/RISCV build_opts/RISCV
    fi
    scons build/RISCV/gem5.fast EXTRAS="$root/simulator" -j8 --linker=gold
)

# Compile only the SoftFloat subset used by fast-forward. Keep objects out
# of the submodule so unrelated builds cannot supply stale objects.
objects=$(mktemp -d)
trap 'rm -rf "$objects"' EXIT
(
    cd "$objects"
    softfloat="$root/gem5/ext/softfloat"
    sources=(
        f16_mulAdd.c f32_mulAdd.c f16_to_f32.c f32_to_f16.c f32_lt_quiet.c
        s_mulAddF16.c s_mulAddF32.c s_roundPackToF16.c s_roundPackToF32.c
        s_normSubnormalF16Sig.c s_normSubnormalF32Sig.c
        s_propagateNaNF16UI.c s_propagateNaNF32UI.c
        s_countLeadingZeros8.c s_countLeadingZeros16.c
        s_countLeadingZeros32.c s_countLeadingZeros64.c
        s_shiftRightJam32.c s_shiftRightJam64.c s_shortShiftRightJam64.c
        softfloat_raiseFlags.c softfloat_state.c
    )
    gcc -O3 -fPIC -DSOFTFLOAT_FAST_INT64 -I"$softfloat" -c "${sources[@]/#/$softfloat/}"
)
g++ -std=c++20 -O3 -shared -fPIC -Isimulator/npu/include \
    -Igem5/ext/softfloat -DSOFTFLOAT_FAST_INT64 "$objects"/*.o \
    simulator/npu/src/FloatFormat.cc workloads/llama/ffgemmini.cc \
    simulator/npu/src/Device.cc simulator/npu/src/LocalMemory.cc \
    simulator/npu/src/MemoryPort.cc simulator/npu/src/profiles/gemmini/Commands.cc \
    simulator/npu/src/runtime/DeviceFactory.cc simulator/npu/src/profiles/Builtin.cc \
    simulator/npu/src/profiles/gemmini/Register.cc \
    simulator/npu/src/profiles/gemmini/GemminiDevice.cc \
    simulator/npu/src/profiles/gemmini/Validation.cc \
    simulator/npu/src/profiles/gemmini/Footprint.cc \
    simulator/npu/src/profiles/gemmini/IssuePolicy.cc \
    simulator/npu/src/profiles/gemmini/DmaFabric.cc \
    simulator/npu/src/profiles/gemmini/LocalPorts.cc \
    simulator/npu/src/profiles/gemmini/LoadController.cc \
    simulator/npu/src/profiles/gemmini/StoreController.cc \
    simulator/npu/src/profiles/gemmini/ExecuteController.cc \
    simulator/npu/src/profiles/gemmini/DatapathHelpers.cc \
    simulator/npu/src/profiles/gemmini/Emitter.cc \
    simulator/npu/src/profiles/gemmini/LoopWsEmitter.cc \
    simulator/npu/src/profiles/gemmini/LoopConvEmitter.cc \
    simulator/npu/src/profiles/gemmini/Decoder.cc simulator/npu/src/profiles/potal/Decoder.cc \
    -o workloads/llama/libffgemmini.so
