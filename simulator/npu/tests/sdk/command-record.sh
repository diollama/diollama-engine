#!/usr/bin/env bash
# Run with bash in the engine builder. No RISC-V emulator required.
set -euo pipefail
sdk=$(cd "$(dirname "$0")/../../examples/hw" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
mkdir moved
awk '{sub(/F\(shift, 2, 48,/, "F(shift, 2, 49,"); print}' "$sdk/dio_shift.h" > moved/dio_shift.h

source_code=$(cat <<'EOF'
#include "dio_shift.h"
volatile struct dio_shift_words result;
int main(void)
{
    struct dio_shift_words words;
    if (!dio_encode_shift(&words, 7, 8, 1, 4))
        return 1;
    result.rs1 = words.rs1;
    result.rs2 = words.rs2;
#ifdef EXPECT_LOW
    if (result.rs1 != 7 || result.rs2 != ((4ULL << EXPECT_LOW) | (1ULL << 32) | 8))
        return 2;
#endif
    return 0;
}
EOF
)

probe() {
    local cc=$1 header=$2 low=$3
    local flags=(-O2 -Wall -Wextra -Werror -I"$header" -x "$lang" -)
    "$cc" "${flags[@]}" -static -Wl,--build-id=none -o guest <<<"$source_code"
    riscv64-linux-gnu-objdump -d --disassemble=main guest
    riscv64-linux-gnu-objcopy -O binary guest image
    if [[ $low == original ]]; then
        mv image original
        return
    fi
    "${cc#riscv64-linux-gnu-}" "${flags[@]}" -DEXPECT_LOW="$low" -o native <<<"$source_code"
    ./native
    riscv64-linux-gnu-readelf -SW -p .diollama.commands guest
    riscv64-linux-gnu-objcopy --dump-section .diollama.commands=record guest
    printf 'SAT_SHIFT 63 0 src:1:0:32 dst:2:0:32 rows:2:32:16 shift:2:%s:6\0' "$low" | cmp - record
    riscv64-linux-gnu-objdump -h guest | awk '
        $2 == ".diollama.commands" { getline; ok = !/ALLOC|LOAD/ }
        END { exit !ok }'
    if [[ $low == 48 && -f original ]]; then
        cmp original image
        echo "$lang: loadable image unchanged"
    fi
}

for lang in c c++; do
    cc=riscv64-linux-gnu-gcc
    if [[ $lang == c++ ]]; then cc=riscv64-linux-gnu-g++; fi
    "$cc" --version
    if [[ $# == 1 ]]; then probe "$cc" "$1" original; fi
    probe "$cc" "$sdk" 48
    mv image baseline
    probe "$cc" moved 49
    if cmp -s baseline image; then echo "encoder did not change" >&2; exit 1; fi
done
