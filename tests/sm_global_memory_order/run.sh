#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for mode in O0 O3 sanitizer; do
 flags=("-$mode")
 if [[ "$mode" == sanitizer ]]; then flags=(-O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie); fi
 g++ -std=c++14 -Wall -Wextra -Werror "${flags[@]}" -I"$root/src" "$root/tests/sm_global_memory_order/test.cc" -o "$tmp/test"
 "$tmp/test"
done
