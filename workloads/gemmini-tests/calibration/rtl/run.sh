#!/bin/bash
set -euo pipefail
export PATH=/opt/homebrew/bin:/usr/bin:/bin
[[ $# == 3 && -f $2 ]] || exit 2
dest=$(cd "$1" && pwd -P)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
elf=$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")
log=$(cd "$(dirname "$3")" && pwd -P)/$(basename "$3")
chip=$dest/chipyard
# stdout is reserved for the supervisor-to-collector pipe.
(cd "$chip" && awk '$1=="input" {print $2 "  " $3}' "$here/sources.lock" | shasum -a 256 -c -) >&2
exec "$(command -v python3)" -I -S "$here/launch.py" "$0" "$dest" "$elf" "$log"
