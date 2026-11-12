#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
bin=$(mktemp)
trap 'rm -f "$bin"' EXIT
src="$root/src/cuda-sim"
g++ -std=c++14 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$src" "$root/tests/rtcore_context_sram/pipeline_test.cc" "$src/rtcore_v05_private139_atomic_sram.cc" "$src/rtcore_v05_private139_field_contract.cc" "$src/rtcore_v05_private_state_139_codec.cc" -o "$bin"
"$bin"
