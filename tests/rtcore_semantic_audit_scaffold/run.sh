#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir="$repo_root/.build/rtcore-semantic-audit-scaffold"
mkdir -p "$build_dir"

c++ -std=c++11 -O2 -Wall -Wextra -Werror -ffunction-sections \
  -Wl,--gc-sections \
  -DRTCORE_SEMANTIC_AUDIT=0 -I"$repo_root/src/cuda-sim" \
  "$repo_root/tests/rtcore_semantic_audit_scaffold/test.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_conservation_recorder.cc" \
  -o "$build_dir/off"
VULKAN_SIM_RTCORE_SEMANTIC_AUDIT_MODE=boundary \
  "$build_dir/off" >"$build_dir/off.log"
if grep -Eq 'RT_SEMANTIC_AUDIT_|RT_FOUNDATION_CLOSURE ' "$build_dir/off.log"; then
  echo "off build emitted semantic-audit output" >&2
  exit 1
fi
if nm -C "$build_dir/off" | grep -q 'rtcore::v05::conservation::'; then
  echo "off build retained semantic-audit recorder symbols" >&2
  exit 1
fi

c++ -std=c++11 -O2 -Wall -Wextra -Werror -ffunction-sections \
  -Wl,--gc-sections \
  -DRTCORE_SEMANTIC_AUDIT=1 -I"$repo_root/src/cuda-sim" \
  "$repo_root/tests/rtcore_semantic_audit_scaffold/test.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_conservation_recorder.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_continuation_lifecycle.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_request_owner_binding.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_typed_blas_decode_context.cc" \
  "$repo_root/src/cuda-sim/rtcore_v05_typed_instance_kernel.cc" \
  -o "$build_dir/boundary"
VULKAN_SIM_RTCORE_SEMANTIC_AUDIT_MODE=boundary \
  "$build_dir/boundary" >"$build_dir/boundary.log"
test "$(grep -c 'RT_SEMANTIC_AUDIT_EVENT ' "$build_dir/boundary.log")" -eq 10
test "$(grep -c 'RT_SEMANTIC_AUDIT_CERTIFICATE ' "$build_dir/boundary.log")" -eq 2
test "$(grep -c 'RT_FOUNDATION_CLOSURE ' "$build_dir/boundary.log")" -eq 1
if grep -q 'RTCORE_V04_CONSERVATION ' "$build_dir/boundary.log"; then
  echo "boundary mode emitted diagnostic transaction records" >&2
  exit 1
fi
cat "$build_dir/boundary.log"
