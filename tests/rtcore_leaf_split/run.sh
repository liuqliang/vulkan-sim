#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_tmp="$(mktemp -d)"
trap 'rm -rf "$rt_tmp"' EXIT
rt_sources=()
for rt_src in rtcore_v05_request_control rtcore_v05_private139_address_prefetch rtcore_v05_private_state_139_codec rtcore_v05_fetch_target_queue rtcore_v05_typed_node_kernel rtcore_v05_typed_stack_kernel rtcore_v05_typed_blas_decode_context rtcore_v05_private_frontier_layout rtcore_v05_short_stack_replay rtcore_v05_short_stack_shared_codec rtcore_v05_private_state_352_codec rtcore_v05_private_state_352_live_bridge rtcore_v05_private_state_384_codec rtcore_v05_primitive_timing_driver rtcore_v05_functional_primitive_driver rtcore_v05_typed_primitive_kernel rtcore_v05_request_owner_binding rtcore_v05_timing_driver rtcore_v05_stall_attribution; do
  rt_sources+=("$rt_root/src/cuda-sim/$rt_src.cc")
done
for rt_mode in O0 O3 sanitizer; do
  rt_flags=("-$rt_mode")
  if [[ "$rt_mode" == sanitizer ]]; then
    rt_flags=(-O1 -D_GLIBCXX_DEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  fi
  for rt_test in queue compute scheduler; do
  g++ -std=c++11 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -Wl,--gc-sections "${rt_flags[@]}" -I"$rt_root/src/cuda-sim" \
    "$rt_root/tests/rtcore_leaf_split/${rt_test}_test.cc" "${rt_sources[@]}" -o "$rt_tmp/test"
  "$rt_tmp/test"
  if [[ "$rt_test" == compute ]]; then "$rt_tmp/test" post; "$rt_tmp/test" post burst; "$rt_tmp/test" post burst carrier; "$rt_tmp/test" post burst carrier gate; fi
  done
done
