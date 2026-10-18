# CAR / ROBOT three-path comparison

Status: performance testing paused by user on 2026-10-14. One of six runs completed;
the queue stopped on its load gate before the memory-only CAR run and is inactive.
The completed original CAR took 98.371 seconds wall, 147.142 seconds cumulative CPU,
and 21.101 GiB peak RSS. No comparison pair completed. The memory-only upstream
candidate is not part of the optimized-main adoption. Functional integration is
tracked in [the main integration report](simulator_main_integration_20261014.md).
Process mode: l2_lite. User authorized the memory-only upstream variant and local
tests after a CPU-load check. No production default or hardware contract changes.

## Question and groups

Compare peak host memory, cumulative process CPU time and end-to-end wall time
using CAR (scene 9) and ROBOT (scene 10), complete geometry, 16×16 pixels,
2 samples/pixel, shader 0, detailed simulation, 4 SMs. Run each scene through:

1. Original Vulkan-Sim a3056d18 with original Mesa and renderer.
2. The same original stack with only the host Vulkan buffer address index
   represented by ranges. Candidate commit a43ee737bad61bafafa826e983f53dae2abca96d,
   branch `codex/pristine-memory-interval-20261014`, independent worktree
   `baselines/pristine-memory/vulkan-sim`.
3. Latest optimized stack, Context480 + Private139, 4 SM Workers and one
   coordinator, H100 causal windows, replay events and DRAM quiet fastpath on.

The first two groups isolate host index representation. Group 3 has a different
RTcore/compiler model; its comparison measures the complete stacks and is not
an equal-model, host-only acceleration claim. The existing optimized 1/2/4-worker
same-model results on 5060 remain separate evidence.

## Memory-only implementation and bounded verification

Original registration creates one std::map node per 16 bytes. The candidate stores
one range per binding, splitting older ranges on overlaps. Lookup uses upper_bound
and an offset from the original host pointer. Original final partial 16-byte blocks
remain fully queryable; unaligned device bindings remain unqueryable. Native
read/write memcpy, fallback behavior, sparse-memory behavior, and threading are
unchanged. This deliberately does not import the latest version's allocation-bounds
checks into the original model. These are host metadata structures, not hardware
storage or new simulated interface fields.

An independent original per-block oracle passes 320,368 lookups with random
overlaps/rebindings, short tails, zero/unaligned bindings and address wrap. Release
and ASan/UBSan fixtures pass; a synthetic maximum unsigned-size binding uses one
range. Full release build passes. The first build attempt failed because the old
Makefile expects a sibling Mesa directory; a symlink in the isolated baseline
directory supplies the existing original Mesa headers. No pristine source changes.

Full-scene correctness is still pending. For groups 1 and 2 require exact equality
of image bytes, simulated cycles, instructions, generated PTX, normalized per-line
instruction statistics and selected RT/cache/network model counters. A mismatch
stops the queue with raw evidence retained. These upstream counters do not constitute
the newer V0.5 PMU acceptance suite.

## Host controls and evidence

Fresh local runs use six physical cores, logical CPUs 54,57,62,64,80,82, all on one
package. Three initial one-second samples including their SMT siblings reported
0% busy; loadavg was 21.85/24.93/32.95 across the whole machine. The subsequent
pre-run gate also passed. Affinity is inherited and affinity changes are denied;
cgroup CPU quota is 600%, memory cap 64 GiB, swap cap zero. At most 4 simulation
Workers plus coordinator are used; loader/helper threads share the same controls.
Each case is bounded at 1,800 seconds. Runs are sequential, with three new load
samples before each run (mean ≤20%, maximum ≤50% over selected physical cores).
A failed gate stops the queue without an automatic retry.

The six runs are CAR original → CAR memory-only → CAR latest → ROBOT original →
ROBOT memory-only → ROBOT latest. All share frozen local scene files and directory
iteration order, config and CPU affinity. This is a one-run screen per group, not
statistical performance certification. The older local CAR partial run is retained
but is not mixed into this fresh set. Original Mesa retains its historical debug /
b_ndebug=true build; latest uses its pinned existing build.

Evidence root: `tmp/car-robot-three-paths-20261014/` in the workspace.
`manifest.json`, `frozen.json`, `load-order.json` pin the runtime and inputs;
`memory-only.patch`, fixture logs and both build-attempt logs preserve bring-up.
The runtime libraries are:

| Group | libcudart SHA-256 |
|---|---|
| Original | 2f6a3e13639bc4ad16b382d089ab2453e32138242450f350ae157ba9e76f6046 |
| Memory-only | 67046f471bc53e99e4d44db440d4a462539e54d8b116f50112c25eef0fea1428 |
| Latest | b66e2a081e168c6e0b094cb2f0e6ee2af37a34e9274915233ab03d0b02e2f035 |

Systemd user service: `codex-car-robot-three-paths-20261014.service`.
`status.json` records queue state, each result.json records time/CPU/RSS and
qualification, and comparison JSONs record image differences and same-model
equality. Raw stdout is retained for every group. `host-load.jsonl` records load
during each run for later interference review. Inspect progress when the user asks;
no recurring chat monitoring is installed.
