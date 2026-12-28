#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 GeekerwanLab
# Additional permission under GPL section 7: Madeira Converter Exception, see LICENSE-MADEIRA.md.
set -euo pipefail
test "$#" -eq 1 || { echo 'Usage: check-pressure.sh /path/to/bcd-games' >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd)
bcd=$(cd "$1" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
grep -Fq 'deck_arch_pressure_begin(enabled);' "$root/src/winemetal/unix/winemetal_unix.c"
grep -Fq 'gladios_metal_pressure_begin(madeira_cfg_bool("adaptive-gpu-pressure", 0))' "$bcd/app/Madeira/WineProcessBridge.m"
xcrun --sdk macosx clang -mmacosx-version-min=27.0 -fno-objc-arc -O1 -g \
    -Wall -Wextra -Werror -Wno-unused-function -Wno-deprecated-declarations \
    -fsanitize=address,undefined -fno-sanitize-recover=all \
    -I"$bcd/build" -I"$root/src/winemetal/unix" \
    "$root/tests/winemetal/DeckArchivePressureTest.m" -framework Foundation -framework Metal -o "$tmp/archive-pressure"
"$tmp/archive-pressure"
