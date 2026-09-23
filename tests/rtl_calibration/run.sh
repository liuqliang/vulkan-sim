#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_tmp="$(mktemp -d)"
trap 'rm -rf "$rt_tmp"' EXIT
rt_src="$rt_root/src/cuda-sim"
g++ -std=c++14 -O2 -Wall -Wextra -ffunction-sections -fdata-sections -Wl,--gc-sections \
 -I "$rt_src" "$rt_root/tests/rtl_calibration/profile_test.cc" \
 "$rt_src/rtcore_v05_node_timing_driver.cc" "$rt_src/rtcore_v05_instance_timing_driver.cc" \
 "$rt_src/rtcore_v05_primitive_timing_driver.cc" "$rt_src/rtcore_v05_complex_stack_timing.cc" \
 -o "$rt_tmp/test"
"$rt_tmp/test"
