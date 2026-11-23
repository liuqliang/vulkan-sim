#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_tmp="$(mktemp -d)"
trap 'rm -rf "$rt_tmp"' EXIT
for rt_test in "$rt_root"/tests/rtcore_backend_contract_v1/*_test.cc; do
  rt_name="$(basename "$rt_test" .cc)"
  rt_sources=()
  if [[ "$rt_name" == resident_checkpoint_test ]]; then
    rt_sources+=("$rt_root/src/cuda-sim/rtcore_v05_context_480_codec.cc")
  fi
  if [[ "$rt_name" == commit_capture_test || "$rt_name" == commit_pool_test ]]; then
    for rt_source in rtcore_v05_result_commit rtcore_v05_private_state_352_codec rtcore_v05_private_state_384_codec rtcore_v05_short_stack_replay; do
      rt_sources+=("$rt_root/src/cuda-sim/$rt_source.cc")
    done
  fi
  g++ -std=c++14 -Wall -Wextra -Werror -D_GLIBCXX_DEBUG \
    -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
    -I"$rt_root/src/cuda-sim" "$rt_test" "${rt_sources[@]}" -o "$rt_tmp/$rt_name"
  "$rt_tmp/$rt_name"
done
