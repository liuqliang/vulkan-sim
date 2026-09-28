#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
lib=${SIMULATOR_LIBRARY_DIR:-$root/lib/gcc-13.3.0/cuda-11080/release}
build=$(mktemp -d /tmp/cache-injection.XXXXXX)
trap 'rm -rf "$build"' EXIT
extra=()
if [[ ${CACHE_INJECTION_SANITIZE:-0} == 1 ]]; then
  # Instrument the actual Cache implementation too, not just the driver.
  extra=(-fsanitize=address,undefined -fno-omit-frame-pointer "$root/src/gpgpu-sim/gpu-cache.cc")
  # The full Simulator context owns process-lifetime global parser objects.
  export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0}"
fi
c++ -std=c++11 -O0 -g -DCUDART_VERSION=11080 -I"${CUDA_INSTALL_PATH:-/usr/local/cuda-11.8}/include" -I"$root/src" -I"$root/src/gpgpu-sim" -I"$root/src/cuda-sim" "$root/tests/cache_request_injection/probe.cc" "${extra[@]}" -L"$lib" -Wl,-rpath,"$lib" -lcudart -o "$build/test"
if [[ $# != 0 ]]; then
  "$build/test" "$@"
else
  "$build/test"
  "$build/test" "$root/tests/cache_request_injection/example.trace"
  # A deliberately incorrect read expectation must be detected.
  python3 - "$root/tests/cache_request_injection/example.trace" "$build/bad.trace" <<'PY'
import pathlib,sys
text=pathlib.Path(sys.argv[1]).read_text().replace('00'*32,'ff'*32,1)
pathlib.Path(sys.argv[2]).write_text(text)
PY
  if "$build/test" "$build/bad.trace" > "$build/negative.log" 2>&1; then
    echo 'FAIL: incorrect external read expectation was accepted' >&2; exit 1
  fi
  if ! grep -q 'FAIL: read value mismatch' "$build/negative.log"; then
    cat "$build/negative.log"; exit 1
  fi
  echo 'PASS negative-read-oracle: incorrect expected payload rejected'
fi
