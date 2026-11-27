#!/usr/bin/env bash
# Run each built gemmini-rocc-test under gem5 SE and print exit code and
# Gemmini stats per test.
#
#   run-gem5.sh <gem5.opt> <test dir> <out dir> [config args...] -- [tests...]
set -u

GEM5=$1 TESTS_DIR=$2 OUT=$3
shift 3
CONFIG_ARGS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do CONFIG_ARGS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
TESTS=("$@")
[ ${#TESTS[@]} -eq 0 ] && TESTS=($(ls "$TESTS_DIR" | grep -v '^inc$'))

CONFIG="$(dirname "$0")/../../configs/soc/riscv_gemmini_se.py"
pass=0
for t in "${TESTS[@]}"; do
    "$GEM5" -re --outdir="$OUT/$t" "$CONFIG" "${CONFIG_ARGS[@]}" \
        "$TESTS_DIR/$t" > /dev/null 2>&1
    code=$?
    [ $code -eq 0 ] && pass=$((pass + 1))
    stats=$(grep -E "system.gemmini.(commands|fences|stalls|modelFaults) " \
                "$OUT/$t/stats.txt" 2>/dev/null | awk '{printf "%s=%s ", $1, $2}')
    echo "$t exit=$code $stats"
done
echo "PASSED $pass/${#TESTS[@]}"
