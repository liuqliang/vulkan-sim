#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
root=$(cd "$(dirname "$0")/../.." && pwd)
out=$(mktemp -d);trap 'rm -rf "$out"' EXIT
for opt in 0 3;do
 c++ -std=c++14 -O"$opt" -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-pie -no-pie -I"$root/src/cuda-sim" "$root/tests/context192_timing/test.cc" "$root/src/cuda-sim/rtcore_v05_context_192_codec.cc" -o "$out/test"
 "$out/test"
done
