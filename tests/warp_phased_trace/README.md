# V0.5 warp-phased TraceRay contract test

This fixture checks the carrier-independent TraceRay phase state used by both
the bounded resident dispatcher and the continuation Context/frame carrier.
It does not enable phased dispatch in either production path.

Run from the Vulkan-Sim repository root:

```sh
mkdir -p .build/warp-phased-trace
c++ -std=c++11 -Wall -Wextra -Werror -pedantic \
  -fsanitize=address,undefined -fno-omit-frame-pointer -Isrc \
  tests/warp_phased_trace/test_contract.cc \
  -o .build/warp-phased-trace/test_contract
ASAN_OPTIONS=detect_leaks=1 .build/warp-phased-trace/test_contract
c++ -std=c++11 -Wall -Wextra -Werror -pedantic \
  -fsanitize=address,undefined -fno-omit-frame-pointer -Isrc \
  tests/warp_phased_trace/test_boundary_archive.cc \
  src/cuda-sim/rtcore_v05_boundary_publication.cc \
  src/cuda-sim/rtcore_v05_private_frontier_layout.cc \
  src/cuda-sim/rtcore_v05_typed_stack_kernel.cc \
  -o .build/warp-phased-trace/test_boundary_archive
ASAN_OPTIONS=detect_leaks=1 .build/warp-phased-trace/test_boundary_archive
```

After a gated production run, validate the ordered SERVICE/FINAL events:

```sh
python3 tests/warp_phased_trace/check_runtime_log.py --summary run.log
```

The checker rejects terminal shaders during SERVICE, AH/IS during FINAL,
overlapping or missing FINAL cohorts, incomplete terminal/result/done masks,
missing same-call resubmission, and any V0.5 runtime fault event.
