#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
bin=$(mktemp /tmp/rt-completion-contract.XXXXXX)
trap 'rm -f "$bin"' EXIT
c++ -std=c++14 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-pie -no-pie -I"$root/src/cuda-sim" "$root/tests/rtcore_completion_contract/test.cc" -o "$bin"
"$bin"
