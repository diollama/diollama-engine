#!/usr/bin/env bash
# Shared by the builder and its offline verification. Do not poll via the wrapper.
disk() {
    df -h "$1"
    df -k "$1" | awk 'NR==2 {ok=($4 >= 5242880)} END {exit !ok}' ||
        { echo "need 5 GiB free on $1" >&2; exit 1; }
}

docker_job() {
    local limit=$1 deadline=$((SECONDS + 21600)) running
    shift
    while :; do
        running=$(timeout -k 30s 30s docker ps --format '{{.Names}}') || return
        if ! awk 'NF && !/^aisa-/{busy=1} END{exit !busy}' <<< "$running"; then break; fi
        if ((SECONDS >= deadline)); then echo "Docker is busy" >&2; return 124; fi
        sleep 30
    done
    case $1 in build|run) disk "${TMPDIR:-/tmp}" >&2 ;; esac
    timeout -k 30s "$limit" docker "$@"
}

require_gem5() {
    if ! git -C "$1" cat-file -e "$2^{commit}" 2>/dev/null; then
        echo "missing gem5 commit $2" >&2
        exit 1
    fi
}
