# Candidate metadata query protocol

The C++ controller uses the same little-endian directory16B, descriptor32B and
parent8B images as `RtBackendV1MetadataQuery`. It never queries a host registry.
The independent old registry/root oracle is used only by the test publisher.

Run from the Vulkan-Sim repository root with a fresh output directory.
The example uses the workspace host limits.

```sh
ulimit -c 0
systemd-run --user --scope -p CPUQuota=3400% \
  /usr/bin/taskset -c 0-33 /bin/bash \
  "$PWD/tests/rtcore_metadata_query/run.sh" \
  /absolute/fresh/output
```

Both O0/O3 use strict ASan/UBSan and the shared 81-query corpus. Six additional
negative cases exercise empty or malformed directories, overflow and incomplete
response masks. Rejected offers and held results remain stable; a
response requires an accepted request. The caller enforces next-cycle reuse. A separate process-level configuration
regression confirms aggregate/PMU switches cannot implicitly enable this runtime
extension. An explicit request requires publication, bounded reads and Instance
post; each missing prerequisite is rejected. The relocation test checks
forward/backward/high-address mappings, partial overlaps, corruption and retirement.

| Information | Hardware carrier | C++ classification |
|---|---|---|
| Query search, address, payload block, parent intent | Original RTL FSM4, four64-bit addresses, lo/hi/mid32, block58, parent1 | Functional view; C++ enum/bool/byte offset widths are not FF estimates |
| Result root/type/size/parent/status/slot | Original RTL result206-bit bundle | Functional result; descriptor parent_base reuses RTL parent_base storage and is not an extra output buffer |
| Sector offer | Original address59/mask32/read-route18/write1 | Functional combinational view, stable while denied |
| Outstanding match | Existing Memory read128 tag7 | Caller-owned; controller does not allocate tags or a response array |
| Owner identities/operation/cycle, trace and expected vectors | None added | V/M/O only |

The source has an explicit AS-base-plus-extent overflow check matching RTL.
Hardware declaration remains the original621-bit controller upper bound; no
new metadata Cache, generation or data FIFO is implied by C++ object size.

This qualification covers the controller, not runtime Instance/Node/Complex
integration. The original GEN_RT Instance byte64 relative-address ABI is preserved. A separate
M relocation map adapts host-mapped functional read snapshots to GPU-relative
bytes; the query uses the original absolute RAW address plus that displacement.
Actual integration evidence is recorded separately from these component tests.
