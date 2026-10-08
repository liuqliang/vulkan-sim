#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_output="${1:?fresh output directory required}"
mkdir -p "$rt_output"
rt_output="$(cd "$rt_output" && pwd)"
python3 - <<'PY'
import os,resource,pathlib
assert set(os.sched_getaffinity(0))==set(range(34))
assert resource.getrlimit(resource.RLIMIT_CORE)[0]==0
cg=next(l.split(':',2)[2] for l in pathlib.Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0:'))
quota,period=pathlib.Path('/sys/fs/cgroup'+cg+'/cpu.max').read_text().split()
assert quota!='max' and int(quota)<=34*int(period)
print('LIMITS_PASS affinity0-33 core0 quota3400')
PY
rt_sources=()
for rt_src in rtcore_v05_instance_result_semantic_applier rtcore_v05_typed_instance_kernel rtcore_v05_typed_blas_decode_context rtcore_v05_typed_node_kernel rtcore_v05_typed_stack_kernel rtcore_v05_private_frontier_layout rtcore_v05_private_state_352_codec rtcore_v05_short_stack_replay rtcore_v05_short_stack_shared_codec rtcore_v05_request_control rtcore_v05_private_state_139_codec; do
  rt_sources+=("$rt_root/src/cuda-sim/$rt_src.cc")
done
for rt_mode in O0 O3; do
  g++ -std=c++11 "-$rt_mode" -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$rt_root/src/cuda-sim" \
    "$rt_root/tests/rtcore_instance_leaf_root/test.cc" "${rt_sources[@]}" -o "$rt_output/test-$rt_mode" > "$rt_output/compile-$rt_mode.log" 2>&1
  "$rt_output/test-$rt_mode" > "$rt_output/test-$rt_mode.log" 2>&1
  cat "$rt_output/test-$rt_mode.log"
done
cmp "$rt_output/test-O0.log" "$rt_output/test-O3.log"
