#!/usr/bin/env bash
# Run inside diollama-gem5-dev with the pinned gem5 checkout.
set -euo pipefail
if (($#)) && [[ $* != --ff-only ]]; then
    exec python3 "$(dirname "$0")/model_builder.py" "$@"
fi
cd "$(dirname "$0")/.."
root=$PWD
build_gem5() (
    cd gem5
    variant=RISCV
    flags=()
    if [[ -n ${DIOLLAMA_PROFILE_CC:-} ]]; then
        variant=${MODEL_VARIANT:?}
        flags+=(--debug=time)
        if [[ $variant == RISCV_LTO ]]; then flags+=(--with-lto); fi
    fi
    if [[ ! -f build/$variant/gem5.build/config ]]; then
        scons defconfig "build/$variant" build_opts/RISCV
    fi
    scons "build/$variant/gem5.fast" EXTRAS="$root/simulator" -j8 --linker=gold "${flags[@]}"
)
# The runtime image already contains gem5.fast, not the gem5 build tree.
if [[ ${1:-} != --ff-only ]]; then
    build_gem5
fi

# Both paths use exactly the same fast-forward sources. SCons keeps content
# signatures in the builder, including for header changes in local workspaces.
softfloat=(
        f16_mulAdd.c f32_mulAdd.c f16_to_f32.c f32_to_f16.c f32_lt_quiet.c
        i32_to_f32.c f32_mul.c f32_to_i32.c s_normRoundPackToF32.c s_roundToI32.c
        s_mulAddF16.c s_mulAddF32.c s_roundPackToF16.c s_roundPackToF32.c
        s_normSubnormalF16Sig.c s_normSubnormalF32Sig.c
        s_propagateNaNF16UI.c s_propagateNaNF32UI.c
        s_countLeadingZeros8.c s_countLeadingZeros16.c
        s_countLeadingZeros32.c s_countLeadingZeros64.c
        s_shiftRightJam32.c s_shiftRightJam64.c s_shortShiftRightJam64.c
        f64_mulAdd.c f64_lt_quiet.c f64_to_f32.c s_mulAddF64.c s_commonNaNToF64UI.c
        s_propagateNaNF64UI.c s_normSubnormalF64Sig.c s_roundPackToF64.c s_normRoundPackToF64.c
        s_mul64To128.c s_add128.c s_sub128.c s_shiftRightJam128.c s_shortShiftLeft128.c
        s_shortShiftRightJam128.c s_shortShiftRightJam128Extra.c s_shiftRightJam64Extra.c
        s_f64UIToCommonNaN.c s_commonNaNToF32UI.c
        softfloat_raiseFlags.c softfloat_state.c
)
fast_sources=(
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
    simulator/npu/src/profiles/gemmini/Decoder.cc simulator/npu/src/profiles/potal/Decoder.cc
)
while IFS= read -r src || [[ -n $src ]]; do
    fast_sources+=("simulator/npu/$src")
done < simulator/npu/sdk-sources.txt
if [[ -n ${DIOLLAMA_PROFILE_CC:-} ]]; then
    fast_sources+=("$DIOLLAMA_PROFILE_CC")
    cache=$root/.model/ff
    # The replay gate and the quick checks run these same objects under StandaloneHost.
    export FFG_RUNNER="simulator/npu/src/StandaloneHost.cc simulator/npu/tests/npu_trace_replay.cc"
else
    cache=$(mktemp -d)
    trap 'rm -rf "$cache"' EXIT
fi
mkdir -p "$cache"
export FFG_CACHE=$cache
export FFG_SOURCES="${fast_sources[*]} ${softfloat[*]/#/gem5/ext/softfloat/}"
scons -f tools/ffgemmini.scons -j8
if [[ -z ${DIOLLAMA_PROFILE_CC:-} ]]; then
    cp "$cache/libffgemmini.so" workloads/llama/
fi
