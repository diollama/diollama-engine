#!/usr/bin/env bash
# DMA reads of dirty L1 lines must not exhaust the Rocket D-cache write queue.
#
#   test-rocket-dma-clean.sh <gemmini-rocc-tests> [gem5]
set -euo pipefail
root=$(cd "$(dirname "$0")"/../.. && pwd)
tests=$(realpath "$1")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
sim=$(realpath "${2:-$root/gem5/build/RISCV/gem5.fast}")
for cores in 1 4; do
    make -s -C "$root/workloads/gemmini-tests" GEMMINI_TESTS="$tests" OUT="$work/elf-$cores" \
        CC="riscv64-linux-gnu-gcc -pthread -DTHREADS=$cores" \
        TESTS= LOCAL_TESTS=dma_dirty_lines
    mkdir "$work/guest-$cores"
    cd "$work/guest-$cores"
    out="$work/output-$cores"
    timeout -k 10s 300s "$sim" -re --outdir="$out" \
        "$root/configs/soc/riscv_gemmini_se.py" --cpu minor --num-cores "$cores" \
        --rocket --caches --clock 1GHz --mem-size 2GiB --iocache-latency 1 \
        "$work/elf-$cores/dma_dirty_lines" || { tail -n 12 "$out/simerr.txt" >&2; exit 1; }
    test ! -e diollama_records.tsv
    grep -Fx 'dirty lines ok' "$out/simout.txt"
    grep -F 'exiting with last active thread context (code 0)' "$out/simout.txt"
    # 1024 lines are read. Without cleans the run would prove nothing.
    awk '$1 ~ /l2bus.transDist::(CleanSharedReq|WriteClean)$/ && $2 >= 512 { n++; print $1, $2 }
         END { exit n != 2 }' "$out/stats.txt"
done
