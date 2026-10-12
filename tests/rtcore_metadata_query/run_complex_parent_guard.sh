#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_out="${1:?output required}"
mkdir -p "$rt_out"
for rt_mode in O0 O3; do
  g++ -std=c++14 -"$rt_mode" -Wall -Wextra -Werror -I"$rt_root/src/cuda-sim" "$rt_root/tests/rtcore_metadata_query/complex_parent_guard.cc" -o "$rt_out/guard-$rt_mode"
  for rt_pmu in 0 1; do
    for rt_query in 0 1; do
      rt_expected=disabled
      [[ "$rt_query" == 0 ]] || rt_expected=requested
      env -i PATH="$PATH" VULKAN_SIM_RTCORE_BACKEND_V1=1 VULKAN_SIM_RTCORE_BACKEND_V1_METADATA_PUBLICATION=1 VULKAN_SIM_RTCORE_PMU_V2="$rt_pmu" VULKAN_SIM_RTCORE_BACKEND_V1_COMPLEX_PARENT_MEMORY="$rt_query" "$rt_out/guard-$rt_mode" "$rt_expected" valid
    done
  done
  for rt_missing in publication reads schedule; do
    rt_dependencies=(VULKAN_SIM_RTCORE_BACKEND_V1_COMPLEX_PARENT_MEMORY=1)
    [[ "$rt_missing" == publication ]] || rt_dependencies+=(VULKAN_SIM_RTCORE_BACKEND_V1_METADATA_PUBLICATION=1)
    [[ "$rt_missing" == reads ]] || rt_dependencies+=(VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS=1)
    [[ "$rt_missing" == schedule ]] || rt_dependencies+=(VULKAN_SIM_RTCORE_BACKEND_V1_COMPLEX_SLOTS=1)
    env -i PATH="$PATH" "${rt_dependencies[@]}" "$rt_out/guard-$rt_mode" requested invalid
  done
  env -i PATH="$PATH" "$rt_out/guard-$rt_mode" disabled valid
done
