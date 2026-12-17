#!/usr/bin/env bash
# Inside diollama-engine: bash fp_direct_output.sh /opt/diollama/llama.cpp
set -euo pipefail
src=$(cd "$1" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Static RV64GC like build-riscv.sh, but build only the backend and its dependencies.
cmake -S "$src" -B "$work/build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$src/cmake/toolchains/riscv64-linux.cmake" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DGGML_RVV=OFF -DGGML_RV_ZFH=OFF -DGGML_RV_ZICBOP=OFF -DGGML_RV_ZIHINTPAUSE=OFF \
    -DGGML_GEMMINI=ON -DGGML_GEMMINI_NUMBER=FP -DGGML_GEMMINI_BITS=32 -DGGML_GEMMINI_QUANT_ACTIVATION=OFF \
    -DGGML_GEMMINI_ENABLE_OPENMP=OFF \
    -DGGML_GEMMINI_DEDICATED_ISSUER=OFF -DGGML_GEMMINI_OFFLOAD_ATTENTION=ON
cmake --build "$work/build" --target ggml-gemmini -j6
riscv64-linux-gnu-g++ -O2 -std=c++17 -static -I"$src/ggml/include" -I"$src/ggml/src/ggml-gemmini" \
    -I"$src/ggml/src/ggml-gemmini/api/include" \
    "$here/fp_direct_output.cpp" "$work/build/ggml/src/ggml-gemmini/libggml-gemmini.a" \
    "$work/build/ggml/src/libggml-base.a" -o "$work/guest"

mkdir "$work/cwd"
cd "$work/cwd"
"$root/gem5/build/RISCV/gem5.fast" -re --outdir="$work/start" "$root/configs/soc/riscv_gemmini_se.py" \
    --gemmini-precision fp32 --gemmini-dataflow ws --checkpoint-raw --checkpoint-at-start \
    --checkpoint-dir "$work/start" "$work/guest"
python3 -B "$root/workloads/llama/fastforward.py" "$work/start/cpt.0" \
    --config "$work/start/config.json" --exe "$work/guest"
