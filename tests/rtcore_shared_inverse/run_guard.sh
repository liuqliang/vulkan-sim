#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?output required};mkdir -p "$out"
for opt in O0 O3; do
 c++ -std=c++14 -"$opt" -Wall -Wextra -Werror -I"$root/src/cuda-sim" "$root/tests/rtcore_shared_inverse/guard.cc" -o "$out/guard-$opt"
 for pmu in 0 1; do
  for enable in 0 1; do
   requested=disabled;[[ $enable == 0 ]] || requested=requested
   env -i PATH="$PATH" VULKAN_SIM_RTCORE_BACKEND_V1=1 VULKAN_SIM_RTCORE_PMU_V2="$pmu" VULKAN_SIM_RTCORE_BACKEND_V1_SHARED_INVERSE="$enable" "$out/guard-$opt" "$requested" valid
  done
 done
 env -i PATH="$PATH" VULKAN_SIM_RTCORE_BACKEND_V1=1 VULKAN_SIM_RTCORE_BACKEND_V1_SHARED_INVERSE=1 VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT=rtcore_sram "$out/guard-$opt" requested invalid
 for missing in MEMORY_READS NODE_SCHEDULE INSTANCE_POST COMPLEX_SLOTS; do
  deps=(VULKAN_SIM_RTCORE_BACKEND_V1_SHARED_INVERSE=1)
  for flag in MEMORY_READS NODE_SCHEDULE INSTANCE_POST COMPLEX_SLOTS; do
   [[ $flag == "$missing" ]] || deps+=("VULKAN_SIM_RTCORE_BACKEND_V1_$flag=1")
  done
  env -i PATH="$PATH" "${deps[@]}" "$out/guard-$opt" requested invalid
 done
 env -i PATH="$PATH" "$out/guard-$opt" disabled valid
done
