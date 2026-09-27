#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
build_dir=${TMPDIR:-/tmp}/rtcore_v05_traversal_boundaries
mkdir -p "$build_dir"

${CXX:-g++} -std=c++14 -O2 -ffunction-sections -fdata-sections \
  -Wl,--gc-sections -I "$repo_root/src/cuda-sim" \
  "$repo_root/tests/rtcore_v05_traversal_boundaries/test_contract.cc" \
  -o "$build_dir/test_contract"
"$build_dir/test_contract"
