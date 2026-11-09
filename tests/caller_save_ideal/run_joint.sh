#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
bin=$(mktemp)
trap 'rm -f "$bin"' EXIT
g++ -std=c++14 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie -I"$root/src/gpgpu-sim" "$root/tests/caller_save_ideal/joint_config.cc" -o "$bin"
"$bin"
bash "$root/tests/caller_save_ideal/run_stack.sh"
