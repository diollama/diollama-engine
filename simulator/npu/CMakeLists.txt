cmake_minimum_required(VERSION 3.15)
project(socmulator_npu LANGUAGES CXX)

# ISA-driven NPU model. No third-party dependencies and no forced C++ ABI,
# so it can be linked into gem5 or built standalone.
add_library(socmulator_npu STATIC
    src/ChromeTrace.cc
    src/Device.cc
    src/LocalMemory.cc
    src/MemoryPort.cc
    src/StandaloneHost.cc
    src/TogsimTrace.cc
    src/gemmini/GemminiDevice.cc
    src/gemmini/LoopConv.cc
    src/isa/Decoder.cc
)

target_include_directories(socmulator_npu PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_features(socmulator_npu PUBLIC cxx_std_17)

set_target_properties(socmulator_npu PROPERTIES
    CXX_EXTENSIONS NO
    POSITION_INDEPENDENT_CODE ON
)

option(SOCMULATOR_NPU_BUILD_TESTS "Build NPU smoke tests" ON)

if(SOCMULATOR_NPU_BUILD_TESTS)
    enable_testing()

    # Self-contained tests: one executable per file, run by ctest.
    foreach(test_name memory_port_smoke npu_config_smoke npu_decoder_smoke
                     npu_time_smoke npu_local_memory_smoke
                     npu_gemmini_smoke)
        add_executable(${test_name} tests/${test_name}.cc)
        target_link_libraries(${test_name} PRIVATE socmulator_npu)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()

    # Real command streams from the llama.cpp submodule. Skipped (not failed)
    # when the submodule is absent, so the library never depends on llama.cpp.
    set(SOCMULATOR_GEMMINI_GOLDEN_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/../../llama.cpp/ggml/src/ggml-gemmini/tests/golden"
        CACHE PATH "llama.cpp Gemmini golden command streams")
    file(GLOB gemmini_golden_files "${SOCMULATOR_GEMMINI_GOLDEN_DIR}/*.golden")

    add_executable(npu_decoder_golden_smoke tests/npu_decoder_golden_smoke.cc)
    target_link_libraries(npu_decoder_golden_smoke PRIVATE socmulator_npu)
    if(gemmini_golden_files)
        add_test(NAME npu_decoder_golden_smoke
                 COMMAND npu_decoder_golden_smoke ${gemmini_golden_files})
    else()
        message(STATUS "Gemmini golden streams not found; golden decoder test skipped")
    endif()
endif()
