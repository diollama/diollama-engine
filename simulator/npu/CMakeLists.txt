cmake_minimum_required(VERSION 3.15)
project(diollama_npu LANGUAGES C CXX)

# Standalone builds use a subset of gem5's SoftFloat.
# gem5 itself links its own copy through ext/softfloat/SConscript.
set(softfloat_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../gem5/ext/softfloat")
set(softfloat_sources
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
list(TRANSFORM softfloat_sources PREPEND "${softfloat_dir}/")
add_library(diollama_softfloat STATIC ${softfloat_sources})
target_compile_definitions(diollama_softfloat PRIVATE SOFTFLOAT_FAST_INT64)
target_include_directories(diollama_softfloat PUBLIC "${softfloat_dir}")
set_target_properties(diollama_softfloat PROPERTIES POSITION_INDEPENDENT_CODE ON)

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS sdk-sources.txt)
file(STRINGS sdk-sources.txt sdk_sources)
add_library(diollama_npu STATIC
    src/ChromeTrace.cc
    src/Device.cc
    src/FloatFormat.cc
    src/LocalMemory.cc
    src/MemoryPort.cc
    src/StandaloneHost.cc
    src/TogsimTrace.cc
    src/runtime/DeviceFactory.cc
    src/profiles/Builtin.cc
    src/profiles/gemmini/Register.cc
    src/profiles/gemmini/Commands.cc
    src/profiles/gemmini/GemminiDevice.cc
    src/profiles/gemmini/LoopConvEmitter.cc
    src/profiles/gemmini/Validation.cc
    src/profiles/gemmini/Footprint.cc
    src/profiles/gemmini/IssuePolicy.cc
    src/profiles/gemmini/DmaFabric.cc
    src/profiles/gemmini/LocalPorts.cc
    src/profiles/gemmini/LoadController.cc
    src/profiles/gemmini/StoreController.cc
    src/profiles/gemmini/ExecuteController.cc
    src/profiles/gemmini/DatapathHelpers.cc
    src/profiles/gemmini/Emitter.cc
    src/profiles/gemmini/LoopWsEmitter.cc
    src/profiles/gemmini/Decoder.cc
    src/profiles/potal/Decoder.cc
    ${sdk_sources}
)

target_include_directories(diollama_npu PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# Source locations in dio-describe output are relative to the engine root.
get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
target_compile_definitions(diollama_npu PRIVATE "DIOLLAMA_HW_SOURCE_ROOT=\"${engine_root}\"")

target_link_libraries(diollama_npu PUBLIC diollama_softfloat)
target_compile_features(diollama_npu PUBLIC cxx_std_17)

set_target_properties(diollama_npu PROPERTIES
    CXX_EXTENSIONS NO
    POSITION_INDEPENDENT_CODE ON
)

option(DIOLLAMA_NPU_BUILD_TESTS "Build NPU smoke tests" ON)

# dio-describe prints the structure of every SDK model linked into it. A
# product build links the model translation units named here; a test build
# also links the toy of tests/sdk, which is registered nowhere else.
set(DIOLLAMA_SDK_MODELS "" CACHE STRING "SDK model translation units linked into dio-describe")
set(describe_models ${DIOLLAMA_SDK_MODELS})
if(DIOLLAMA_NPU_BUILD_TESTS)
    list(APPEND describe_models tests/sdk/toy_profile.cc)
endif()
add_executable(dio_describe tools/dio_describe.cc ${describe_models})
set_target_properties(dio_describe PROPERTIES OUTPUT_NAME dio-describe)
target_link_libraries(dio_describe PRIVATE diollama_npu)

if(DIOLLAMA_NPU_BUILD_TESTS)
    enable_testing()

    # Independent of the emitters: stale field names must produce a diff
    # even when the emitter's compile-time coverage check would also fail.
    add_executable(gemmini_catalog tools/gemmini_catalog.cc src/profiles/gemmini/Commands.cc)
    target_include_directories(gemmini_catalog PRIVATE include)
    target_compile_features(gemmini_catalog PRIVATE cxx_std_17)
    add_test(NAME gemmini_catalog_consistency
             COMMAND bash -o pipefail -c "\"$1\" | diff -u \"$2\" -" catalog
                     "$<TARGET_FILE:gemmini_catalog>"
                     "${CMAKE_CURRENT_SOURCE_DIR}/profiles/gemmini/catalog.json")

    # Self-contained tests: one executable per file, run by ctest.
    foreach(test_name memory_port_smoke npu_config_smoke npu_decoder_smoke
                     npu_time_smoke npu_local_memory_smoke npu_float_smoke npu_float_helpers
                     npu_gemmini_smoke npu_refactor_guards npu_generated_profile npu_stream
                     npu_row_stage npu_pe_stage npu_block npu_bank npu_stage_time npu_command_encoding
                     npu_stage_chain npu_memory_unit)
        add_executable(${test_name} tests/${test_name}.cc)
        target_link_libraries(${test_name} PRIVATE diollama_npu)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
    add_test(NAME npu_ws_partial_rows COMMAND npu_gemmini_smoke --partial-rows)
    add_test(NAME npu_mesh_writeback COMMAND npu_gemmini_smoke --mesh-writeback)
    add_test(NAME npu_mesh_inputs COMMAND npu_gemmini_smoke --mesh-inputs)
    add_executable(npu_round_shift tests/s2/standalone.cc tests/s2/profile.cc)
    target_link_libraries(npu_round_shift PRIVATE diollama_npu)
    add_test(NAME npu_round_shift COMMAND npu_round_shift)
    add_executable(npu_requant tests/s3/standalone.cc tests/s3/profile.cc)
    target_link_libraries(npu_requant PRIVATE diollama_npu)
    add_test(NAME npu_requant COMMAND npu_requant)
    add_executable(npu_time_skipping tests/npu_time_skipping.cc tests/s3/profile.cc)
    # Inspect in-flight rows and calendars without adding runtime debug hooks.
    target_compile_options(npu_time_skipping PRIVATE -fno-access-control)
    target_link_libraries(npu_time_skipping PRIVATE diollama_npu)
    add_test(NAME npu_time_skipping COMMAND npu_time_skipping)

    add_executable(npu_device_profile tests/npu_device_profile.cc tests/test_profile.cc)
    target_link_libraries(npu_device_profile PRIVATE diollama_npu)
    add_test(NAME npu_device_profile COMMAND npu_device_profile)

    # The SDK contract on the toy model, and dio-describe on the same fixtures.
    add_executable(sdk_contract tests/sdk/sdk_contract.cc tests/sdk/toy_profile.cc)
    target_link_libraries(sdk_contract PRIVATE diollama_npu)
    add_test(NAME sdk_contract
             COMMAND sdk_contract "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/toy.json"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/cycle.json" "$<TARGET_FILE:dio_describe>")

    add_executable(sdk_examples tests/sdk/examples.cc)
    target_link_libraries(sdk_examples PRIVATE diollama_npu)
    add_executable(sdk_native tests/sdk/bound.cc tests/sdk/bind_pe.cc)
    target_link_libraries(sdk_native PRIVATE diollama_npu)

    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_library(npu_ff_profile SHARED tests/test_profile.cc ../../workloads/llama/ffgemmini.cc)
    target_link_libraries(npu_ff_profile PRIVATE diollama_npu)
    set(ff_python "${Python3_EXECUTABLE}")
    if(APPLE AND CMAKE_CXX_FLAGS MATCHES "-fsanitize=[^ ]*address")
        # ASan must precede ctypes' dlopen. The framework launcher strips
        # DYLD_INSERT_LIBRARIES, so start its interpreter directly.
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import sys; print(sys.base_prefix)"
                        OUTPUT_VARIABLE prefix OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(EXISTS "${prefix}/Resources/Python.app/Contents/MacOS/Python")
            set(ff_python "${prefix}/Resources/Python.app/Contents/MacOS/Python")
        endif()
        execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-resource-dir
                        OUTPUT_VARIABLE resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()
    add_test(NAME npu_ff_profile
             COMMAND "${ff_python}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ff_profile.py"
                     "$<TARGET_FILE:npu_ff_profile>")
    if(resource_dir)
        set_tests_properties(npu_ff_profile PROPERTIES ENVIRONMENT
            "DYLD_INSERT_LIBRARIES=${resource_dir}/lib/darwin/libclang_rt.asan_osx_dynamic.dylib")
    endif()

    # Replay the captured command streams without a llama.cpp checkout.
    set(DIOLLAMA_GEMMINI_GOLDEN_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden"
        CACHE PATH "llama.cpp Gemmini golden command streams")
    file(GLOB gemmini_golden_files "${DIOLLAMA_GEMMINI_GOLDEN_DIR}/*.golden")

    # A design build's generated profile.cc (one translation unit registering
    # gemmini@<digest>), added as the gem5 bridge SConscript and tools/build-model.sh add it.
    set(DIOLLAMA_PROFILE_CC "" CACHE FILEPATH "Generated Gemmini profile linked into npu_trace_replay")

    # Behaviour fingerprints: every model change must reproduce these exactly.
    add_executable(npu_trace_replay tests/npu_trace_replay.cc ${DIOLLAMA_PROFILE_CC})
    target_link_libraries(npu_trace_replay PRIVATE diollama_npu)
    add_test(NAME sdk_examples
             COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/examples.sh"
                     "$<TARGET_FILE:sdk_examples>" "$<TARGET_FILE:sdk_native>"
                     "$<TARGET_FILE:npu_trace_replay>" ${gemmini_golden_files})
    set_tests_properties(sdk_examples PROPERTIES FAIL_REGULAR_EXPRESSION "SKIPPED [1-9][0-9]*")
    add_test(NAME npu_trace_replay
             COMMAND npu_trace_replay --check
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/replay/baseline.sha256"
                     ${gemmini_golden_files})
    add_test(NAME npu_trace_replay_order
             COMMAND npu_trace_replay --order --check
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/replay/baseline-order.sha256"
                     ${gemmini_golden_files})
    # The CLI permits builtin-only runs, but the suite requires full coverage.
    set_tests_properties(npu_trace_replay npu_trace_replay_order PROPERTIES
                         FAIL_REGULAR_EXPRESSION "SKIPPED [1-9][0-9]*")

    add_executable(npu_decoder_golden_smoke tests/npu_decoder_golden_smoke.cc)
    target_link_libraries(npu_decoder_golden_smoke PRIVATE diollama_npu)
    add_test(NAME npu_decoder_golden_smoke
             COMMAND npu_decoder_golden_smoke ${gemmini_golden_files})

    # Only the optional FP guest needs a separate llama.cpp checkout.
    set(DIOLLAMA_FP_GUEST_SRC "" CACHE PATH "llama.cpp source for the FP guest test inside diollama-engine")
    if(DIOLLAMA_FP_GUEST_SRC)
        add_test(NAME gemmini_fp_direct_output
                 COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../../workloads/llama/tests/fp_direct_output.sh"
                         "${DIOLLAMA_FP_GUEST_SRC}")
    endif()
endif()
