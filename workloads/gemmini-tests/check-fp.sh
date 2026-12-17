#!/usr/bin/env bash
# Studio SE: run the built suite serially in one cancellable container.
# Keep the first run at the usual location for the config.json comparison.
set -euo pipefail
out=$1
gem5=$2
shift 2
suite=$(dirname "${!#}")
args=("${@:1:$#-1}")
for test in mvin_mvout fp_matmul; do
    grep -Fxq "$test" "$suite/checks.list" || exit 1
done
while read -r test; do
    [[ $test == diollama_idle ]] && continue
    [[ $test =~ ^[a-zA-Z0-9_]+$ ]] || exit 1
    dir=$out/$test
    [[ $test == mvin_mvout ]] && dir=$out
    cd "$(mktemp -d)"
    if ! "$gem5" -re --outdir="$dir" "${args[@]}" "$suite/$test" ||
       ! grep -Eq '^Exiting @ tick [0-9]+ because exiting with last active thread context \(code 0\)' "$dir/simout.txt" ||
       ! awk '/^system\.gemmini\.commands / {commands=$2}
              /^system\.gemmini\.modelFaults / {ok=($2 == 0)}
              /^system\.gemmini\.macs / {macs=$2}
              END {exit !(commands && ok && (test != "fp_matmul" || macs))}' test="$test" "$dir/stats.txt"; then
        echo "Hardware check failed: $test" >&2
        exit 1
    fi
    echo "Passed $test"
done < "$suite/checks.list"
