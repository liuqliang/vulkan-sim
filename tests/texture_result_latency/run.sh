#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
test_tmp="$(mktemp -d)"
trap 'rm -rf "$test_tmp"' EXIT

g++ -std=c++14 -O2 -Wall -Wextra -Werror \
  -I "$repo_root/src" \
  "$repo_root/tests/texture_result_latency/test_delay_queue.cc" \
  -o "$test_tmp/test_delay_queue"
"$test_tmp/test_delay_queue"
