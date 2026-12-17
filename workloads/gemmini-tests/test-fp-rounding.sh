#!/usr/bin/env bash
# Run inside diollama-engine. Change only the CPU oracle, never the PE input.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../.. && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R include "$work/headers"
for variant in wrong correct; do
    header=$work/headers/gemmini_params_fp.h
    if [[ $variant == wrong ]]; then
        sed -i 's/0x7fff + ((x >> 16) \& 1)/0x8000/' "$header"
        grep -q 'return (x + 0x8000)' "$header"
    else
        cp include/gemmini_params_fp.h "$header"
    fi
    out=$work/$variant
    make -s -j8 PRECISION=bf16 DATAFLOW=ws GEMMINI_INCLUDE="$work/headers" \
        OUT="$out" TESTS=fp_matmul LOCAL_TESTS=
    mkdir "$out/cwd"
    code=0
    (cd "$out/cwd" && "$root/gem5/build/RISCV/gem5.fast" -re --outdir="$out/run" \
        "$root/configs/soc/riscv_gemmini_se.py" --gemmini-precision bf16 --gemmini-dataflow ws \
        "$out/fp_matmul") || code=$?
    if [[ $variant == wrong ]]; then
        test "$code" = 1
        grep -F 'fp_matmul[0,0] acc=3f800000 expected=3f810000' "$out/run/simout.txt"
    else
        test "$code" = 0
        grep -F 'exiting with last active thread context (code 0)' "$out/run/simout.txt"
    fi
done
