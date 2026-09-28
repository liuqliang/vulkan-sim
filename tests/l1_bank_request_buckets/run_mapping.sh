#!/bin/sh
set -eu
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir=$(mktemp -d "${TMPDIR:-/tmp}/l1-bank-mapping.XXXXXX")
trap 'rm -rf "$build_dir"' EXIT HUP INT TERM
# Link the real Cache implementation, discarding unrelated Simulator methods.
c++ -std=c++11 -O0 -ffunction-sections -fdata-sections \
  -DCUDART_VERSION=11080 -I"${CUDA_INSTALL_PATH:-/usr/local/cuda-11.8}/include" \
  -I"$repo_root/src/gpgpu-sim" \
  "$repo_root/tests/l1_bank_request_buckets/mapping.cc" \
  "$repo_root/src/gpgpu-sim/gpu-cache.cc" \
  "$repo_root/src/gpgpu-sim/hashing.cc" \
  "$repo_root/src/gpgpu-sim/gpu-misc.cc" \
  -Wl,--gc-sections -o "$build_dir/test"
"$build_dir/test" baseline
"$build_dir/test" candidate
