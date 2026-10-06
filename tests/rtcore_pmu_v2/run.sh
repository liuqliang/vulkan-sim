#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for mode in O0 O3 sanitizer; do
  flags=(-"${mode}")
  if [[ "$mode" == sanitizer ]]; then
    flags=(-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -D_GLIBCXX_ASSERTIONS)
  fi
  taskset -c 0-7 g++ -std=c++14 -Wall -Wextra -Werror "${flags[@]}" \
    -I "$root/src/cuda-sim" "$root/tests/rtcore_pmu_v2/core_test.cc" -o "$work/$mode"
  "$work/$mode"
done
