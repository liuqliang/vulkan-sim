#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
build="$root/.build/rtcore-shared-inverse"
mkdir -p "$build"
for mode in O0 O3 san; do
  flags=(-O0)
  if [[ "$mode" == O3 ]]; then flags=(-O3); fi
  if [[ "$mode" == san ]]; then flags=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie); fi
  c++ -std=c++11 "${flags[@]}" -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$root/src/cuda-sim" \
    "$root/tests/rtcore_shared_inverse/test.cc" \
    "$root/src/cuda-sim/rtcore_v05_private_state_352_codec.cc" \
    "$root/src/cuda-sim/rtcore_v05_private_state_352_live_bridge.cc" \
    "$root/src/cuda-sim/rtcore_v05_private_state_384_codec.cc" \
    "$root/src/cuda-sim/rtcore_v05_short_stack_replay.cc" -o "$build/$mode"
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$build/$mode"
done
