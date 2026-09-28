#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
lib=${SIMULATOR_LIBRARY_DIR:-$root/lib/gcc-13.3.0/cuda-11080/release}
build=$(mktemp -d /tmp/cache-injection.XXXXXX)
trap 'rm -rf "$build"' EXIT
extra=()
if [[ ${CACHE_INJECTION_SANITIZE:-0} == 1 ]]; then
  # Instrument Cache, partitions, DRAM scheduler, local ICNT and mem_fetch.
  extra=(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer "$root/src/gpgpu-sim/gpu-cache.cc"
    "$root/src/gpgpu-sim/l2cache.cc" "$root/src/gpgpu-sim/dram.cc"
    "$root/src/gpgpu-sim/dram_sched.cc" "$root/src/gpgpu-sim/local_interconnect.cc"
    "$root/src/gpgpu-sim/mem_fetch.cc")
  # The full Simulator context owns process-lifetime global parser objects.
  export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0}"
fi
c++ -std=c++11 -O0 -g -DCUDART_VERSION=11080 -I"${CUDA_INSTALL_PATH:-/usr/local/cuda-11.8}/include" -I"$root/src" -I"$root/src/gpgpu-sim" -I"$root/src/cuda-sim" "$root/tests/cache_request_injection/hierarchy.cc" "${extra[@]}" -L"$lib" -Wl,-rpath,"$lib" -lcudart -lz -o "$build/test"
if [[ $# == 0 ]]; then
  python3 "$root/tests/cache_request_injection/hierarchy_suite.py" "$build/test"
else
  "$build/test" "$@"
fi
