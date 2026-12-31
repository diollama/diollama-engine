#!/bin/bash
# Same simulator arguments as run.sh, with debug capture from reset through exit.
source "$(cd "$(/usr/bin/dirname "$0")" && pwd -P)/run.sh" "$@"
