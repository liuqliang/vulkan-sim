#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "$0")/../.." && pwd)"
rt_out="${1:?output directory}"
mkdir -p "$rt_out"
for opt in 0 3; do
 g++ -std=c++11 -O"$opt" -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie -Wall -Wextra -Werror -I"$rt_root/src/cuda-sim" \
 "$rt_root/tests/rtcore_bvh_parent32/test.cc" "$rt_root/src/cuda-sim/rtcore_v05_typed_node_kernel.cc" \
 "$rt_root/src/cuda-sim/rtcore_v05_genrt_replay_metadata.cc" "$rt_root/src/cuda-sim/rtcore_v05_metadata_query.cc" "$rt_root/src/cuda-sim/rtcore_v05_metadata_sidecar.cc" \
 -o "$rt_out/test$opt"
 "$rt_out/test$opt" | tee "$rt_out/test$opt.log"
done
