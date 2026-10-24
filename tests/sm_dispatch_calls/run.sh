#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
work=$(mktemp -d /tmp/sm-dispatch-calls.XXXXXX)
trap 'rm -rf "$work"' EXIT
c++ -std=c++17 -fsanitize=address,undefined -fno-sanitize-recover=all \
  -I"$root/src/cuda-sim" -I/usr/local/cuda-11.8/include \
  "$root/tests/sm_dispatch_calls/arg_buffer.cc" -o "$work/test"
"$work/test"
printf 'SM_DISPATCH_CALL_ARGUMENT_OWNERSHIP_PASS\n'
