#!/usr/bin/env bash
# Missing gitlink objects must fail before even inspecting Docker.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pin=$(git rev-parse HEAD:gem5)
git clone -q --local --no-recurse-submodules . "$tmp/engine"
git init -q "$tmp/engine/gem5"
mkdir "$tmp/bin"
ln -s "$PWD/tests/unexpected-docker.sh" "$tmp/bin/docker"
export PATH="$tmp/bin:$PATH" DOCKER_CALLED="$tmp/called"
if message=$(cd "$tmp/engine" && bash "$OLDPWD/tools/build-builder.sh" 2>&1); then
    echo "accepted missing gem5 $pin" >&2
    exit 1
fi
echo "$message"
[[ $message == *"missing gem5 commit $pin"* && ! -e $DOCKER_CALLED ]]
