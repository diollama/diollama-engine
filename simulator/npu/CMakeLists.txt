cmake_minimum_required(VERSION 3.15)
project(socmulator_npu LANGUAGES CXX)

# ISA-driven NPU model. No third-party dependencies and no forced C++ ABI,
# so it can be linked into gem5 or built standalone.
add_library(socmulator_npu STATIC
    src/MemoryPort.cc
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

    foreach(test_name memory_port_smoke npu_config_smoke)
        add_executable(${test_name} tests/${test_name}.cc)
        target_link_libraries(${test_name} PRIVATE socmulator_npu)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()
