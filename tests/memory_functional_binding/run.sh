#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
dir=$(mktemp -d /tmp/memory-functional-binding.XXXXXX)
trap 'rm -rf "$dir"' EXIT
c++ -std=c++11 -Wall -Wextra -Werror -D_GLIBCXX_DEBUG -fsanitize=address,undefined -fno-omit-frame-pointer -I"$root/src/cuda-sim" -I"$root/src/gpgpu-sim" "$root/tests/memory_functional_binding/test.cc" -o "$dir/test"
"$dir/test"
for effect_opt in 0 3; do
  c++ -std=c++14 -O"$effect_opt" -Wall -Wextra -Werror -D_GLIBCXX_DEBUG \
    -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
    -I"$root/src/cuda-sim" "$root/tests/memory_functional_binding/effect_test.cc" -o "$dir/effect"
  "$dir/effect"
done
