#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
dir=$(mktemp -d /tmp/memory-write-buffer.XXXXXX)
trap 'rm -rf "$dir"' EXIT
c++ -std=c++11 -Wall -Wextra -Werror -D_GLIBCXX_DEBUG -fsanitize=address,undefined -fno-omit-frame-pointer -I"$root/src/cuda-sim" "$root/tests/memory_write_buffer/test.cc" -o "$dir/test"
"$dir/test"
c++ -std=c++14 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie -I"$root/src/cuda-sim" "$root/tests/memory_write_buffer/block.cc" -o "$dir/block"
"$dir/block"
