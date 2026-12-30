#!/usr/bin/env bash
# Runs inside a disposable copy of the builder. No source or SDK bind mounts.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
test ! -e .git
test ! -e gem5/.git
test ! -e sdk
# Docker Desktop exposes dormant tunnel devices even under --network none.
# Reject any non-loopback interface with IFF_UP or an external route.
test -r /sys/class/net/lo/flags
for interface in /sys/class/net/*/flags; do
    read -r flags < "$interface"
    if [[ $interface != /sys/class/net/lo/flags ]] && ((flags & 1)); then
        echo "unexpected active interface: $interface" >&2
        exit 1
    fi
done
awk 'NR > 1 && $1 != "lo" {exit 1}' /proc/net/route
if [[ -e /proc/net/ipv6_route ]]; then
    awk '$NF != "lo" {exit 1}' /proc/net/ipv6_route
fi
echo 'offline: no active external interface or route'
disk() {
    df -h /dyn
    df -k /dyn | awk 'NR==2 {ok=($4 >= 5242880)} END {exit !ok}'
}
g++ --version
cmake --version
python3 --version
scons --version
disk
python3 -B simulator/npu/tests/gates/build_lists.py
# /tmp can be noexec. Build the native tests in the job's private volume.
awk '$2 == "/tmp" || $2 == "/dyn" {print $2, $4}' /proc/mounts
cmake -S simulator/npu -B /dyn/npu -DCMAKE_BUILD_TYPE=Release
disk
cmake --build /dyn/npu -j8
cd /dyn/npu
ctest -N | awk '/Test +#[0-9]+:/{print $NF}' | sort > expected
test -s expected
pids=()
for i in 1 2 3; do
    mkdir -p "$i/tmp" "$i/data"
    cp CTestTestfile.cmake "$i/"
    TMPDIR="$PWD/$i/tmp" DIOLLAMA_STUDIO_DATA="$PWD/$i/data" \
        ctest --test-dir "$i" -I "$i,,3" --output-on-failure > "$i/log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
for i in 1 2 3; do cat "$i/log"; done
test "$status" = 0
awk '/Test +#[0-9]+: .* Passed/{print $4}' ./?/log | sort > actual
diff -u expected actual
cd - >/dev/null
TMPDIR=/dyn/npu bash simulator/npu/tests/sdk/command-record.sh
disk
tools/build-sdk.sh --profile gemmini --hardware tests/hardware.json --out /out
cat /out/replay.log
python3 -B - <<'PY'
import hashlib, json, os
from pathlib import Path
out = Path("/out")
record = json.loads((out / "manifest.json").read_text())
assert record["builderImageId"] == os.environ["BUILDER_IMAGE_ID"]
assert record["exitCode"] == 0 and record["profile"] == "gemmini"
assert [g["name"] for g in record["gates"]] == ["replay", "replay-order"]
for gate, count in zip(record["gates"], (168, 240)):
    assert gate["passed"] and gate["result"] == f"REPLAY_PASS {count} SKIPPED 0"
assert {"gem5.fast", "libffgemmini.so", "npu_trace_replay"} <= record["artifacts"].keys()
for name, digest in record["artifacts"].items():
    assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
PY
disk
config=$PWD/gem5/configs/learning_gem5/part1/simple-riscv.py
cd "$(mktemp -d)"
test -z "$(ls -A)"
/out/gem5.fast -re --outdir=/out/smoke "$config"
cd /out/smoke
cat simout.txt simerr.txt
grep -Fx 'Hello world!' simout.txt
grep -E 'Exiting @ tick [1-9][0-9]* because exiting with last active thread context' simout.txt
awk '$1=="simInsts" && $2>0 {print; ok=1} END {exit !ok}' stats.txt
