#!/usr/bin/env bash
set -euo pipefail
rt_root="$(cd "$(dirname "$0")/../.." && pwd)";rt_out="${1:-$(mktemp -d)}";mkdir -p "$rt_out"
for opt in 0 3;do
 g++ -std=c++11 -O"$opt" -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-pie -no-pie -I"$rt_root/src/cuda-sim" "$rt_root/tests/instance_shared_timing/test.cc" -o "$rt_out/test$opt"
 ASAN_OPTIONS=detect_leaks=1 "$rt_out/test$opt"
done
