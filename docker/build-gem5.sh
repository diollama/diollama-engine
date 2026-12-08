#!/usr/bin/env bash
# Build gem5/build/RISCV/gem5.fast, the binary docker/build-engine.sh ships, with LTO and
# profile-guided optimisation, in the diollama-gem5-dev image.
#
#   docker/build-gem5.sh instrument     # build/RISCV_PGOGEN/gem5.fast, writing profiles to gem5/build/pgo
#   docker/build-gem5.sh train SCRIPT   # run SCRIPT (sh) in diollama-engine:latest with this checkout at
#                                       # /dyn/SoCmulator, TRAIN_DATA (if set) at /data and the instrumented gem5
#                                       # at $GEM5; it writes the profiles
#   docker/build-gem5.sh use            # rebuild build/RISCV_PGOGEN with LTO and the profiles, copy it to build/RISCV
#   docker/build-gem5.sh lto            # LTO only, no profiles, straight into build/RISCV
#
# A training run is any gem5 run of the timed CPU that matters (one llama segment, Minor, ~4 min uninstrumented,
# ~20 min instrumented). LTO+PGO measured 14-15% faster than the plain build on a trained and on an untrained
# segment with identical simTicks; LTO alone 4.5%.
#
# gem5 reads CCFLAGS_EXTRA / LINKFLAGS_EXTRA only from the environment. The profile file names embed the build
# directory, so the profile-use build must run in the same directory as the instrumented one (RISCV_PGOGEN).
# The instrumented build's large generated files exhaust an 8 GB Docker VM at -j14: hence -j4 there.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC=/dyn/SoCmulator
PGO=$SRC/gem5/build/pgo
JOBS=${JOBS:-}

scons_in() {  # variant, jobs, extra scons args...; CCFLAGS_EXTRA/LINKFLAGS_EXTRA from the caller
    local variant=$1 jobs=$2
    shift 2
    docker run --rm -v "$REPO:$SRC" -e CCFLAGS_EXTRA="${CCFLAGS_EXTRA:-}" -e LINKFLAGS_EXTRA="${LINKFLAGS_EXTRA:-}" \
        -w "$SRC/gem5" diollama-gem5-dev sh -c "
            set -e
            [ -f build/$variant/gem5.build/config ] || scons defconfig build/$variant build_opts/RISCV > /dev/null
            yes '' | scons build/$variant/gem5.fast EXTRAS=$SRC/simulator -j$jobs --linker=gold $*"
}

case ${1:-} in
instrument)
    mkdir -p "$REPO/gem5/build/pgo"
    CCFLAGS_EXTRA="-fprofile-generate=$PGO -fprofile-update=prefer-atomic" LINKFLAGS_EXTRA="-fprofile-generate=$PGO" \
        scons_in RISCV_PGOGEN "${JOBS:-4}"
    ;;
train)
    [ -f "${2:-}" ] || { echo "usage: $0 train SCRIPT" >&2; exit 2; }
    # Empty the profile directory in place: a directory removed and made again on the host while Docker
    # Desktop shares it can leave the container writing into the old one, and no profile arrives.
    mkdir -p "$REPO/gem5/build/pgo" && chmod 777 "$REPO/gem5/build/pgo"
    find "$REPO/gem5/build/pgo" -name '*.gcda' -delete
    docker run --rm -v "$REPO:$SRC" -v "$(cd "$(dirname "$2")" && pwd)/$(basename "$2"):/train.sh:ro" \
        ${TRAIN_DATA:+-v "$TRAIN_DATA:/data"} -e GEM5="$SRC/gem5/build/RISCV_PGOGEN/gem5.fast" -w /opt/diollama/DioLlama \
        diollama-engine:latest sh /train.sh
    n=$(find "$REPO/gem5/build/pgo" -name '*.gcda' | wc -l)
    [ "$n" -gt 0 ] || { echo "the training run wrote no profiles" >&2; exit 1; }
    echo "PGO_PROFILES $n"
    ;;
use)
    [ -n "$(find "$REPO/gem5/build/pgo" -name '*.gcda' 2> /dev/null | head -1)" ] \
        || { echo "no profiles in gem5/build/pgo: run instrument and train first" >&2; exit 1; }
    CCFLAGS_EXTRA="-fprofile-use=$PGO -fprofile-correction -fprofile-partial-training -Wno-missing-profile" \
        LINKFLAGS_EXTRA="-fprofile-use=$PGO" scons_in RISCV_PGOGEN "${JOBS:-6}" --with-lto
    mkdir -p "$REPO/gem5/build/RISCV"
    cp "$REPO/gem5/build/RISCV_PGOGEN/gem5.fast" "$REPO/gem5/build/RISCV/gem5.fast"
    echo "GEM5 $REPO/gem5/build/RISCV/gem5.fast (LTO+PGO)"
    ;;
lto)
    scons_in RISCV "${JOBS:-14}" --with-lto
    echo "GEM5 $REPO/gem5/build/RISCV/gem5.fast (LTO)"
    ;;
*)
    sed -n '2,14p' "$0" >&2
    exit 2
    ;;
esac
