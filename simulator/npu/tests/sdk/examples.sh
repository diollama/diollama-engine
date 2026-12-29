#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"$1"
"$1" "$here/gemmini.json"
"$2"
replay=$3
shift 3
for profile in baseline pe-round; do
    echo "$profile: original streams and ordered host callbacks"
    "$replay" --profile "$profile" --check "$here/../replay/baseline.sha256" "$@"
    "$replay" --profile "$profile" --order --check "$here/../replay/baseline-order.sha256" "$@"
done
