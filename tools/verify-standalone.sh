#!/usr/bin/env bash
# Prove local reproducibility, not remote availability or permission to publish.
set -euo pipefail
if [[ $# != 4 || $1 != --dest || $3 != --evidence ]]; then
    echo "usage: $0 --dest NEW_DIRECTORY --evidence DIRECTORY" >&2
    exit 2
fi
mkdir -p "$4"
evidence=$(cd "$4" && pwd -P)
mkdir "$2"
dest=$(cd "$2" && pwd -P)
cd "$(dirname "$0")/.."
source tools/builder-common.sh
export GIT_ALLOW_PROTOCOL=file GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export BUILDKIT_PROGRESS=plain

verify() {
    disk "$dest"
    engine=$(git rev-parse HEAD)
    gem5=$(git rev-parse "$engine:gem5")
    echo "engine base $engine gem5 $gem5"
    require_gem5 gem5 "$gem5"
    bash tests/standalone.sh
    # Use upload-pack even for local paths: the original repos can have alternates.
    git clone -q --no-local --bare . "$dest/engine.git"
    git clone -q --no-local --bare gem5 "$dest/gem5.git"
    require_gem5 "$dest/gem5.git" "$gem5"
    git -c "submodule.gem5.url=$dest/gem5.git" clone --recurse-submodules \
        "$dest/engine.git" "$dest/source"
    [[ $(git -C "$dest/source" rev-parse HEAD) == "$engine" ]]
    [[ $(git -C "$dest/source/gem5" rev-parse HEAD) == "$gem5" ]]
    git -C "$dest/source" submodule status --recursive

    # Before a release commit exists, apply only the packaging files being tested.
    # No source, generated files, build caches or extra untracked files are copied.
    mkdir -p "$dest/source/tests"
    for file in tools/{build-builder,builder-common,verify-standalone}.sh \
                docker/{builder,gem5-dev}.Dockerfile tests/{hardware.json,standalone.sh,unexpected-docker.sh,offline.sh}; do
        test ! -L "$file" && test -f "$file" || exit 1
        cp -p "$file" "$dest/source/$file"
    done
    cd "$dest/source"
    git status --short -uall
    id=proof-$(date +%s)-$$
    builder=diollama-engine-builder:$id
    echo "local builder $builder"
    bash tools/build-builder.sh "$engine" "$gem5" "$id"
    image=$(docker_job 30s image inspect --format '{{.Id}}' "$builder")
    echo "builder image $image"
    mkdir "$dest/out"
    docker_job 1h run --rm --pull=never --network none --name "$id" \
        --read-only --cap-drop=ALL --security-opt=no-new-privileges \
        --mount type=tmpfs,dst=/tmp --mount type=volume,dst=/dyn \
        --mount "type=bind,src=$dest/out,dst=/out" -e BUILDER_IMAGE_ID="$image" \
        -i --entrypoint bash "$image" -s < tests/offline.sh
    mkdir -p "$evidence/runs"
    cp -R "$dest/out/smoke" "$evidence/runs/$id"
    cp "$dest/out"/{architecture.json,replay.log,manifest.json} "$evidence/"
    echo "PASS $builder $image"
}
verify 2>&1 | tee "$evidence/standalone.log"
