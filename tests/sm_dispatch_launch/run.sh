#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
work=$(mktemp -d /tmp/sm-dispatch-launch.XXXXXX)
trap 'rm -rf "$work"' EXIT
c++ -std=c++11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I"$root/src/cuda-sim" "$root/tests/sm_dispatch_launch/test.cc" -o "$work/test"
"$work/test"
printf 'SM_DISPATCH_LAUNCH_ABI_PASS\n'
