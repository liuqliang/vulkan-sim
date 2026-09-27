#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir="$repo_root/.build/rtcore-resource-reuse"
mkdir -p "$build_dir"

c++ -std=c++11 -Wall -Wextra -Werror -I"$repo_root/src/cuda-sim" \
  "$repo_root/tests/rtcore_resource_reuse/test.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_request_owner_binding.cc" \
  -o "$build_dir/test"
"$build_dir/test"
