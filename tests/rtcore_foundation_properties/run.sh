#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir="$repo_root/.build/rtcore-foundation-properties"
mkdir -p "$build_dir"

c++ -std=c++11 -O2 -Wall -Wextra -Werror -ffunction-sections \
  -Wl,--gc-sections -I"$repo_root/src/cuda-sim" \
  "$repo_root/tests/rtcore_foundation_properties/test.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_request_owner_binding.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_timing_driver.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_result_commit.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_boundary_publication.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_private_state_352_codec.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_private_state_384_codec.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_short_stack_replay.cc" \
  -o "$build_dir/test"
"$build_dir/test"
