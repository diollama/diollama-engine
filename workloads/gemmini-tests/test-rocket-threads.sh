#!/usr/bin/env bash
# Exercise C++ startup, pthread creation, interleaved writes and joins.
# A fresh compile does not guarantee a specific speculative instruction path.
set -euo pipefail
root=$(cd "$(dirname "$0")"/../.. && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
sim=$(realpath "${1:-$root/gem5/build/RISCV/gem5.fast}")
riscv64-linux-gnu-g++ -O2 -static -pthread \
    "$root/gem5/tests/test-progs/threads/src/threads.cpp" -o "$work/threads"
for cores in 1 2 4; do
    mkdir "$work/guest-$cores"
    cd "$work/guest-$cores"
    out="$work/output-$cores"
    timeout -k 10s 180s "$sim" -re --outdir="$out" \
        "$root/configs/soc/riscv_gemmini_se.py" --cpu minor --num-cores "$cores" \
        --rocket --caches --clock 1GHz --mem-size 2GiB --iocache-latency 1 \
        "$work/threads"
    test ! -e diollama_records.tsv
    grep -F "Running on $cores cores. with 100 values" "$out/simout.txt"
    grep -Fx 'Validating...Success!' "$out/simout.txt"
    grep -F 'exiting with last active thread context (code 0)' "$out/simout.txt"
done
