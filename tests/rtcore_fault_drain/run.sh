#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_tmp="$(mktemp -d)"
trap 'rm -rf "$rt_tmp"' EXIT
for rt_opt in 0 3; do
  g++ -std=c++14 -O"$rt_opt" -Wall -Wextra -Werror -D_GLIBCXX_DEBUG \
    -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
    -I"$rt_root/src/cuda-sim" "$rt_root/tests/rtcore_fault_drain/drain_test.cc" \
    -o "$rt_tmp/drain-O$rt_opt"
  "$rt_tmp/drain-O$rt_opt"
done
