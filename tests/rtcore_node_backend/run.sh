#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_tmp="$(mktemp -d)"
trap 'rm -rf "$rt_tmp"' EXIT
for rt_mode in O0 O3 sanitizer; do
  rt_flags=("-$rt_mode")
  if [[ "$rt_mode" == sanitizer ]]; then
    rt_flags=(-O1 -D_GLIBCXX_DEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  fi
  g++ -std=c++11 -Wall -Wextra -Werror "${rt_flags[@]}" -I"$rt_root/src/cuda-sim" \
    "$rt_root/tests/rtcore_node_backend/schedule_test.cc" -o "$rt_tmp/test"
  "$rt_tmp/test"
  g++ -std=c++11 -Wall -Wextra -Werror "${rt_flags[@]}" -I"$rt_root/src/cuda-sim" \
    "$rt_root/tests/rtcore_node_backend/frontier_ring_test.cc" \
    "$rt_root/src/cuda-sim/rtcore_v05_short_stack_replay.cc" -o "$rt_tmp/ring-test"
  "$rt_tmp/ring-test"
done
