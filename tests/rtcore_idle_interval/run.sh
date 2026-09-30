#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out_dir="${TMPDIR:-/tmp}/vulkan-sim-rtcore-idle-interval"
mkdir -p "$out_dir"

"${CXX:-g++}" -std=c++14 -O2 -Wall -Wextra -Werror \
  -I"$repo_root/src/cuda-sim" \
  "$repo_root/tests/rtcore_idle_interval/test_pmu_idle_interval.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_pmu_attribution.cc" \
  -o "$out_dir/test_pmu_idle_interval"
"$out_dir/test_pmu_idle_interval"
