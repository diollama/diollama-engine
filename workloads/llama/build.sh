#!/bin/bash
# Builds diollama-bench against a llama.cpp source tree for SE-mode gem5.
#
#   workloads/llama/build.sh <llama.cpp source> <out dir> [-DVAR=VALUE ...]
#
# llama.cpp is built by its own build-riscv.sh (static libraries, RISC-V
# toolchain) with NPU_PRESET (default gemmini-int8-d16-rocc) and every extra
# argument passed through to its CMake configure, e.g. the NPU_* hardware
# contract or -DGGML_GEMMINI_ACTIVATION_QUANT=TENSOR. LOG_CYCLE and LOG_DEBUG
# default to 0 so llama.cpp's own logging does not perturb the measurement.
# DIO=1 builds the DioLlama SDK instrumented variant: the bench gets -DDIO_INSTRUMENTATION=1 and
# -I<repo>/sdk/include, llama.cpp gets -DGGML_GEMMINI_DIO=ON -DDIOLLAMA_SDK_INCLUDE=<repo>/sdk/include,
# and the output is <out dir>/diollama-bench-dio (libraries in <out dir>/llama-dio), so the legacy
# binary is untouched.
# The harness is then compiled with the same C++ compiler and linked
# statically against the resulting libraries; it needs only llama.h.
# Run it where the RISC-V toolchain lives (the diollama-engine image).
set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n '2,17p' "$0" >&2
    exit 2
fi
src=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
shift 2
here=$(cd "$(dirname "$0")" && pwd)
lib_dir=$out/llama
bench=diollama-bench
dio=()
dio_cxx=()
if [ "${DIO:-0}" = 1 ]; then
    sdk=$(cd "$here/../../sdk/include" && pwd)
    lib_dir=$out/llama-dio
    bench=diollama-bench-dio
    dio=(-DGGML_GEMMINI_DIO=ON -DDIOLLAMA_SDK_INCLUDE="$sdk")
    dio_cxx=(-DDIO_INSTRUMENTATION=1 -I"$sdk")
fi
NPU_PRESET=${NPU_PRESET:-gemmini-int8-d16-rocc}

NPU_PRESET=$NPU_PRESET BUILD_DIR=$lib_dir \
    LOG_CYCLE=${LOG_CYCLE:-0} LOG_DEBUG=${LOG_DEBUG:-0} \
    bash "$src/build-riscv.sh" static "$@" "${dio[@]}"

cxx=$(sed -n 's/^set(CMAKE_CXX_COMPILER "\(.*\)")$/\1/p' "$lib_dir"/CMakeFiles/*/CMakeCXXCompiler.cmake | head -1)
mapfile -t libs < <(find "$lib_dir" -name 'lib*.a' | sort)
# A build with OpenMP on (GGML_GEMMINI_ENABLE_OPENMP) needs libgomp in the link; others link as before.
omp=()
if grep -qa GOMP_parallel "${libs[@]}"; then
    omp=(-fopenmp)
fi
# With GGML_GEMMINI_DEDICATED_ISSUER the backend runs the application's main on a worker and keeps
# hart 0 for RoCC issue only; that takes over the process entry, which only the final link can do.
issuer=()
if grep -qx 'GGML_GEMMINI_DEDICATED_ISSUER:BOOL=ON' "$lib_dir/CMakeCache.txt"; then
    issuer=(-Wl,--wrap=main)
    if [ "${DIO:-0}" = 1 ]; then
        issuer+=(-include "$src/ggml/src/ggml-gemmini/issuer-dio.h")
    fi
fi
"$cxx" -O2 -std=c++17 -static "${omp[@]}" "${dio_cxx[@]}" "${issuer[@]}" \
    -I"$src/include" -I"$src/ggml/include" -I"$here" \
    "$here/diollama_bench.cpp" -o "$out/$bench" \
    -Wl,--start-group "${libs[@]}" -Wl,--end-group -lpthread -lm

{
    echo "llama_src=$src"
    echo "llama_rev=$(git -C "$src" describe --always --dirty 2>/dev/null || echo unknown)"
    echo "npu_preset=$NPU_PRESET"
    echo "cmake_args=$*"
} > "$out/build-info.txt"
echo "built $out/$bench"
