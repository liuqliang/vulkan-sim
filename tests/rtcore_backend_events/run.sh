#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "$0")/../.." && pwd)"
rt_tmp=$(mktemp -d)
trap 'rm -rf "$rt_tmp"' EXIT
for rt_opt in O0 O3 sanitizer; do
  rt_flags=(-"$rt_opt")
  if [[ "$rt_opt" == sanitizer ]]; then rt_flags=(-O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie -no-pie); fi
  g++ -std=c++11 -Wall -Wextra -Werror "${rt_flags[@]}" -I"$rt_root/src/cuda-sim" "$rt_root/tests/rtcore_backend_events/test.cc" -o "$rt_tmp/test"
  for rt_mode in shadow on; do VULKAN_SIM_RTCORE_BACKEND_EVENTS=$rt_mode "$rt_tmp/test"; done
done
