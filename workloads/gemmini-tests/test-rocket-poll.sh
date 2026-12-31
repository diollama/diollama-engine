#!/usr/bin/env bash
# Run in the RISC-V development image, from a clean guest directory.
set -euo pipefail
root=$(cd "$(dirname "$0")"/../.. && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
sim=$(realpath "${1:-$root/gem5/build/RISCV/gem5.fast}")
mkdir "$work/guest"
riscv64-unknown-elf-gcc -march=rv64gc -mabi=lp64d -nostdlib -nostartfiles \
    -Wl,-Ttext=0x80000000,--no-relax -o "$work/poll" \
    "$root/workloads/gemmini-tests/rocket-poll.S"
cd "$work/guest"
# The producer/consumer must finish within 10,000 simulated cycles.
# A host backstop also catches a hang inside a single simulated tick.
timeout -k 30s 5m "$sim" \
    -re --outdir="$work/output" "$root/configs/soc/riscv_gemmini_se.py" \
    --cpu minor --num-cores 2 --rocket --bare-metal --caches --clock 1GHz \
    --max-tick 10000000 --mem-size 2GiB --iocache-latency 1 "$work/poll"
test ! -e diollama_records.tsv
grep -F 'semi:ADP_Stopped_ApplicationExit (code 0)' "$work/output/simout.txt"
