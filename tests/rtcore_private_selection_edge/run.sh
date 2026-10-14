#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_out="${1:?fresh output directory required}"
mkdir "$rt_out"
for rt_opt in 0 3; do
 taskset -c 0-7 g++ -std=c++14 -O"$rt_opt" -Wall -Wextra -Werror -fsanitize=address,undefined -fno-pie -no-pie -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$rt_root/src/cuda-sim" "$rt_root/tests/rtcore_private_selection_edge/test.cc" "$rt_root/src/cuda-sim/rtcore_v05_primitive_timing_driver.cc" "$rt_root/src/cuda-sim/rtcore_v05_instance_timing_driver.cc" "$rt_root/src/cuda-sim/rtcore_v05_node_timing_driver.cc" -o "$rt_out/test$rt_opt"
 "$rt_out/test$rt_opt" | tee "$rt_out/test$rt_opt.log"
done
