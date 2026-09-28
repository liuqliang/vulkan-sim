#!/bin/sh
set -eu
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir=$(mktemp -d "${TMPDIR:-/tmp}/l1-bank-request-buckets.XXXXXX")
trap 'rm -rf "$build_dir"' EXIT HUP INT TERM
c++ -std=c++11 -Wall -Wextra -Werror -D_GLIBCXX_DEBUG \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -I"$repo_root/src/gpgpu-sim" \
  "$repo_root/tests/l1_bank_request_buckets/test.cc" -o "$build_dir/test"
"$build_dir/test"
c++ -std=c++11 -Wall -Wextra -Werror -D_GLIBCXX_DEBUG \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -I"$repo_root/src/gpgpu-sim" \
  "$repo_root/tests/l1_bank_request_buckets/shared.cc" -o "$build_dir/shared"
"$build_dir/shared"
