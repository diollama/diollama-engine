cmake_minimum_required(VERSION 3.20)
project(diollama_ffriscv LANGUAGES C CXX)

include(FetchContent)
set(RISCV_32I OFF CACHE BOOL "" FORCE)
set(RISCV_EXT_V OFF CACHE BOOL "" FORCE)
set(RISCV_FCSR ON CACHE BOOL "" FORCE)
set(RISCV_FLAT_RW_ARENA OFF CACHE BOOL "" FORCE)
set(RISCV_BINARY_TRANSLATION OFF CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
FetchContent_Declare(libriscv
    GIT_REPOSITORY https://github.com/libriscv/libriscv.git
    GIT_TAG eee13a66061a3b2b8cb7f04c954f8f8e8d7ea082
    SOURCE_SUBDIR lib)
FetchContent_MakeAvailable(libriscv)

set(softfloat_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../../gem5/ext/softfloat")
# Compile the same fast-int64 source set as gem5, not every file in the vendor tree.
file(READ "${softfloat_dir}/SConscript" softfloat_manifest)
string(FIND "${softfloat_manifest}" "\nelse:" softfloat_fast_end)
string(SUBSTRING "${softfloat_manifest}" 0 ${softfloat_fast_end} softfloat_manifest)
string(REGEX MATCHALL "SoftfloatFile\\('[a-zA-Z0-9_]+\\.c'\\)" softfloat_entries "${softfloat_manifest}")
foreach(entry IN LISTS softfloat_entries)
    string(REGEX REPLACE "SoftfloatFile\\('([^']+)'\\)" "\\1" source "${entry}")
    list(APPEND softfloat_sources "${softfloat_dir}/${source}")
endforeach()
add_library(ffr_softfloat STATIC ${softfloat_sources})
set_target_properties(ffr_softfloat PROPERTIES C_VISIBILITY_PRESET hidden)
target_compile_definitions(ffr_softfloat PRIVATE SOFTFLOAT_FAST_INT64 THREAD_LOCAL=_Thread_local)

add_library(ffriscv SHARED ../ffriscv.cc fp.cc)
target_compile_features(ffriscv PRIVATE cxx_std_20)
target_include_directories(ffriscv PRIVATE "${softfloat_dir}")
target_link_libraries(ffriscv PRIVATE riscv ffr_softfloat)
configure_file("${libriscv_SOURCE_DIR}/LICENSE" libriscv-LICENSE COPYONLY)
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/SoftFloat-LICENSE" SoftFloat-LICENSE COPYONLY)
