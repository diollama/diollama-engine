#!/usr/bin/env bash
# Run in a private, writable checkout. The offline builder supplies the toolchain.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -B tools/sdk_builder.py "$@"
