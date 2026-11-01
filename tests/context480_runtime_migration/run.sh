#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_tmp="$(mktemp -d)"
trap 'rm -rf "$rt_tmp"' EXIT
rt_src="$rt_root/src/cuda-sim"
g++ -std=c++14 -Wall -Wextra -Werror -D_GLIBCXX_DEBUG \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -I"$rt_src" "$rt_root/tests/context480_runtime_migration/model_test.cc" \
  "$rt_src/rtcore_v05_pre_submit_publication_bridge.cc" \
  "$rt_src/rtcore_v05_allocation_identity_authority.cc" \
  "$rt_src/rtcore_v05_address_range_registry.cc" \
  "$rt_src/rtcore_v05_context_480_codec.cc" \
  "$rt_src/rtcore_v05_context_192_codec.cc" -o "$rt_tmp/model_test"
VULKAN_SIM_RTCORE_CONTEXT512_LAYOUT=0 "$rt_tmp/model_test"
VULKAN_SIM_RTCORE_CONTEXT512_LAYOUT=1 "$rt_tmp/model_test"
