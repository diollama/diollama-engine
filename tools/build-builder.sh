#!/usr/bin/env bash
# Run from the engine root. The parent may request an older recorded pair.
set -euo pipefail
source "$(dirname "$0")/builder-common.sh"
engine=$(git rev-parse --verify "${1:-HEAD}^{commit}")
gem5=$(git rev-parse --verify "$engine:gem5")
if [[ ${2:-$gem5} != "$gem5" ]]; then
    echo "$engine requires gem5 $gem5" >&2
    exit 1
fi
require_gem5 gem5 "$gem5"
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
disk "$ctx"
variant=RISCV_OPT
tag=diollama-engine-builder:$engine
dev=diollama-gem5-dev
flags=(--network=none --pull=false)
if [[ $# == 3 && $3 =~ ^proof-[a-z0-9-]+$ ]]; then
    # A proof uses the new, disposable recursive clone, never a developer's tree.
    tag=diollama-engine-builder:$3
    dev=diollama-gem5-dev:$3
    flags+=(--no-cache)
    [[ $(git rev-parse HEAD) == "$engine" && $(git -C gem5 rev-parse HEAD) == "$gem5" ]]
    git -C gem5 diff --quiet HEAD
    git archive "$engine" | tar -xf - -C "$ctx"
    mkdir -p "$ctx/tests"
    cp docker/{builder,gem5-dev}.Dockerfile "$ctx/docker/"
    cp tests/hardware.json "$ctx/tests/"
    cp tools/{build-builder,builder-common}.sh "$ctx/tools/"
    # The proof image must not advertise a released builder pin before commit.
    engine=$3
elif [[ $# == 0 || $# == 2 ]]; then
    git archive "$engine" | tar -xf - -C "$ctx"
    if [[ -n ${BUILDER_SEED:-} ]]; then
        test -s "$BUILDER_SEED/$variant/gem5.build/sconsign.dblite"
        mkdir -p "$ctx/gem5/build"
        cp -a "$BUILDER_SEED/$variant" "$ctx/gem5/build/"
    fi
else
    echo 'usage: tools/build-builder.sh [engine-sha gem5-sha [proof-id]]' >&2
    exit 2
fi
git -C gem5 archive "$gem5" | tar -xf - -C "$ctx/gem5"
if [[ $# == 3 ]]; then
    test ! -e "$ctx/.model" && test ! -e "$ctx/gem5/build" || exit 1
    echo "cold context: no .model or gem5/build; Docker layer cache disabled"
fi

if [[ $dev != diollama-gem5-dev || $# == 0 ]]; then
    base=${LOCAL_TOOLCHAIN:-ubuntu:24.04}
    docker_job 30s image inspect --format '{{.Id}}' "$base"
    network=default
    installed=0
    if [[ -n ${LOCAL_TOOLCHAIN:-} ]]; then
        network=none
        installed=1
    fi
    if [[ $# == 0 ]]; then dev=diollama-gem5-dev:$engine; fi
    docker_job 30m build --pull=false --network="$network" --build-arg DEV_BASE="$base" \
        --build-arg PACKAGES_INSTALLED="$installed" -t "$dev" - < "$ctx/docker/gem5-dev.Dockerfile"
fi
abi=$(docker_job 2m run --rm --pull=never --init --network none --name "${BUILDER_JOB:-diollama-builder}-abi-$$" \
    "$dev" sh -c "echo \"\$(g++ -dumpmachine) gcc-\$(g++ -dumpfullversion) c++20\"")
docker_job 3h build "${flags[@]}" --build-arg DEV_IMAGE="$dev" \
    --build-arg ENGINE_COMMIT="$engine" --build-arg GEM5_COMMIT="$gem5" \
    --build-arg MODEL_VARIANT="$variant" --build-arg COMPILER_ABI="$abi" \
    -t "$tag" -f "$ctx/docker/builder.Dockerfile" "$ctx"
echo "$tag"
