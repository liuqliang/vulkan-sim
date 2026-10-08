#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_output="${1:?fresh output directory required}"
mkdir -p "$rt_output"
rt_output="$(cd "$rt_output" && pwd)"
python3 - <<'PY'
import os,resource,pathlib
assert set(os.sched_getaffinity(0))==set(range(34)) and resource.getrlimit(resource.RLIMIT_CORE)[0]==0
cg=next(l.split(':',2)[2] for l in pathlib.Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0:'))
quota,period=pathlib.Path('/sys/fs/cgroup'+cg+'/cpu.max').read_text().split();assert quota!='max' and int(quota)<=34*int(period)
print('LIMITS_PASS affinity0-33 core0 quota3400')
PY
for rt_mode in O0 O3; do
  rt_flags=(-std=c++14 "-$rt_mode" -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie -Wall -Wextra -Werror -I"$rt_root/src/cuda-sim")
  rt_common=("$rt_root/src/cuda-sim/rtcore_v05_metadata_sidecar.cc" "$rt_root/src/cuda-sim/rtcore_v05_genrt_replay_metadata.cc" "$rt_root/src/cuda-sim/rtcore_v05_typed_blas_decode_context.cc")
  g++ "${rt_flags[@]}" "$rt_root/../rtl/rt_producer/tests/optimized_backend/metadata_memory_vectors.cc" "${rt_common[@]}" -o "$rt_output/vectors-$rt_mode" > "$rt_output/vector-compile-$rt_mode.log" 2>&1
  "$rt_output/vectors-$rt_mode" "$rt_output/memory-$rt_mode.hex" "$rt_output/queries-$rt_mode.hex" > "$rt_output/vectors-$rt_mode.log" 2>&1
  g++ "${rt_flags[@]}" "$rt_root/tests/rtcore_metadata_query/test.cc" "$rt_root/src/cuda-sim/rtcore_v05_metadata_query.cc" "${rt_common[@]}" -o "$rt_output/test-$rt_mode" > "$rt_output/compile-$rt_mode.log" 2>&1
  "$rt_output/test-$rt_mode" "$rt_output/memory-$rt_mode.hex" "$rt_output/queries-$rt_mode.hex" > "$rt_output/test-$rt_mode.log" 2>&1
  cat "$rt_output/test-$rt_mode.log"
  g++ "${rt_flags[@]}" "$rt_root/tests/rtcore_metadata_query/address_model.cc" -o "$rt_output/address-$rt_mode" > "$rt_output/address-compile-$rt_mode.log" 2>&1
  "$rt_output/address-$rt_mode" > "$rt_output/address-$rt_mode.log" 2>&1
  g++ "${rt_flags[@]}" "$rt_root/tests/rtcore_metadata_query/profile_guard.cc" -o "$rt_output/guard-$rt_mode" > "$rt_output/guard-compile-$rt_mode.log" 2>&1
  for rt_gate in 0 1; do
    for rt_pmu in 0 1; do
      rt_expected=disabled
      if [[ "$rt_gate" == 1 ]]; then rt_expected=requested; fi
      env -i PATH="$PATH" VULKAN_SIM_RTCORE_BACKEND_V1=1 VULKAN_SIM_RTCORE_BACKEND_V1_METADATA_PUBLICATION=1 VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_METADATA_MEMORY="$rt_gate" VULKAN_SIM_RTCORE_PMU_V2="$rt_pmu" "$rt_output/guard-$rt_mode" "$rt_expected" valid >> "$rt_output/guard-$rt_mode.log" 2>&1
    done
  done
  # Explicit query alone cannot imply its publication/read/post dependencies.
  for rt_missing in publication reads post; do
    rt_dependencies=(VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_METADATA_MEMORY=1)
    [[ "$rt_missing" == publication ]] || rt_dependencies+=(VULKAN_SIM_RTCORE_BACKEND_V1_METADATA_PUBLICATION=1)
    [[ "$rt_missing" == reads ]] || rt_dependencies+=(VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS=1)
    [[ "$rt_missing" == post ]] || rt_dependencies+=(VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_POST=1)
    env -i PATH="$PATH" "${rt_dependencies[@]}" "$rt_output/guard-$rt_mode" requested invalid >> "$rt_output/guard-$rt_mode.log" 2>&1
  done
  env -i PATH="$PATH" "$rt_output/guard-$rt_mode" disabled valid >> "$rt_output/guard-$rt_mode.log" 2>&1
  env -i PATH="$PATH" VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_METADATA_MEMORY=1 VULKAN_SIM_RTCORE_BACKEND_V1_METADATA_PUBLICATION=1 VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS=1 VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_POST=1 "$rt_output/guard-$rt_mode" requested valid >> "$rt_output/guard-$rt_mode.log" 2>&1
done
cmp "$rt_output/address-O0.log" "$rt_output/address-O3.log"
cmp "$rt_output/test-O0.log" "$rt_output/test-O3.log"
cmp "$rt_output/memory-O0.hex" "$rt_output/memory-O3.hex"
cmp "$rt_output/queries-O0.hex" "$rt_output/queries-O3.hex"
cmp "$rt_output/guard-O0.log" "$rt_output/guard-O3.log"
