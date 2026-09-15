# Continuation-megakernel foundation tests

Run from the Vulkan-Sim root with assertions enabled:

```sh
mkdir -p .build/continuation-megakernel
cc -std=c11 -Wall -Wextra -Werror -Isrc \
  tests/continuation_megakernel/test_mode_c.c \
  -o .build/continuation-megakernel/test_mode_c
.build/continuation-megakernel/test_mode_c
g++ -std=c++11 -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer -g -Isrc \
  tests/continuation_megakernel/test_foundation.cc \
  -o .build/continuation-megakernel/test_foundation
ASAN_OPTIONS=detect_leaks=1 .build/continuation-megakernel/test_foundation
python3 -m unittest \
  tests/continuation_megakernel/test_analyze_stage_latency.py \
  tests/continuation_megakernel/test_analyze_frame_interference.py
```

The suite covers immutable per-kernel modes; the C mode interface; explicit
little-endian private139, Context, checkpoint, frame footer, SIMT image, and
compiler-layout codecs; checked relative addressing; semantic POST_DOMINATOR
export/import including CALL and RETURN records; invalid-image atomicity; the
finite CF protocol and shared control port; all 64 handoff rows and both
RT-completion/SM-unbind orders; the 64-row dispatch table; 32 RT headers; 256
lane requests; finite private-state bank ports; RF interval allocation; and
dynamic componentwise recovery protection including dirty rescans.

`analyze_stage_latency.py <simulator.log>` reconstructs detached lifecycle
latencies from fixed timestamp events and reports exact count/min/mean/P50/P95/
max summaries.  The simulator retains only fixed per-task round guards; sample
history and percentile calculation remain offline.

`analyze_frame_interference.py <simulator.log>` aggregates the mutually
exclusive per-SM `none`/`save`/`restore`/`both` bins.  It reports actual frame
L1D transactions and byte-mask efficiency, frame grants consumed while RT
demand remained unserved, RT-memory frontend acceptance and each RT compute
target's issue/capture/commit progress, including the distinct Stack and
Complex-stack services.  This separates direct shared-resource contention from
broad timestamp correlation.

These are component and protocol tests. Connected compiler and rendering
evidence is recorded in the worktree-root `CONTINUATION_MEGAKERNEL.md` and is
run with `VULKAN_SIM_RTCORE_EXECUTION_MODE=continuation-megakernel`. The
resident mode remains the no-selector default.
