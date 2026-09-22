# Host scan-elimination work plan

Status: registered implementation plan. No modeled hardware behavior is
changed by this document.

For the current remaining-work explanation and next steps, see
[当前重复工作与优化方案](host_sim_redundant_work_plan.md)
([HTML preview](host_sim_redundant_work_plan.html), reviewed 2026-09-22).
The S1–S9 identifiers below belong to this original implementation plan;
01–08 in the new document describe the remaining work.

This plan follows the host-runtime profile for LumiBench scene 1, shader 18,
32 x 16, one simulated SM, Context480 plus Private139, and four Private139
banks. The measured cycle-time shares at this plan's historical starting point were:

- RT unit: 69.89%;
- replay advance: 55.91%;
- Node: 22.27%, including result commit at 18.08%;
- Private139: 21.18%;
- RT-unit completion: 5.89%;
- replay-result consumption: 4.92%;
- root control: 3.13%.

The objective is to remove host-container traversal and repeated derived-state
calculation that are not part of modeled hardware timing. Modeled cycle
advancement, fixed-width resource arbitration, bank conflicts, queue capacity,
issue width, result backpressure, memory timing, and scheduling order remain
unchanged.

## Current starting point

Commit `aa006482` added the default-off
`VULKAN_SIM_RTCORE_V05_EVENT_INDEX_CANDIDATE` path. It indexes fixed-latency
Private139 result-write, Frontier-read, checkpoint-read, and target-read
returns, and keeps an active collection for target reads waiting to issue. The
qualification workload is cycle-, event-, and image-identical with the gate
off and on. Its wall-time result is approximately neutral under current server
noise, so it is infrastructure for the following slices rather than an
established speedup.

## Implementation checkpoint (2026-09-22)

The following slices have been implemented behind the existing default-off
event-index candidate and qualified with exact cycle, event, and image checks:

- S1: inactive legacy Private139 scans, commit `7408e214`;
- S2: ready result-commit index, commit `39da4a87`, with stable-iterator
  lookup correction in `0a2f4422`;
- S3: active Private139 service-state indexes, commit `048ee37a`;
- S4: cached warp scheduling inputs with a full-recomputation oracle, commit
  `13db7e9e`;
- S5: generation-validated owner-to-resident-lane lookup with a full-scan
  oracle, commit `d5fcdfa6`;
- S6 first step: removal of the read-only full `warp_inst_t` copy, commit
  `450014b7`;
- S7: queue-owned Global request counting with a full-deque oracle, commit
  `0fe3923b`.

The cumulative S1-S6 profile reduced estimated Private139 host CPU time by
24.94% and RT-unit completion host CPU time by 35.08% relative to the recorded
starting profile. The first S2 representation stored operation keys and caused
an extra map lookup during result collection; the stable-iterator correction
reduced that stage from a 438.620 ms two-run mean to 156.533 ms and 197.960 ms
in the two subsequent samples. These are sampled CPU-time results. Current
server contention prevents a reliable end-to-end wall-time claim.

S6 completion-candidate indexing remains pending. Completion eligibility can
change through a timed completion, RTcore completion publication, memory
response, intersection-delay completion, write acknowledgement, retire
acknowledgement, or scoreboard writeback availability. A candidate index must
cover all of these transitions and preserve the existing per-cycle blocked
accounting before it can replace the full scan.

S8 is deliberately deprioritized: the refreshed profile attributes only
0.20% of total sampled cycle CPU time to PMU finalization. S9 remains last and
requires the per-component transition hooks plus a multi-SM workload with idle
SM intervals; the single-SM qualification workload is active for 97.86% of its
cycles and cannot establish the intended benefit.

## Required qualification

Every kept slice must preserve all of the following on the qualification
workload:

- 233,238 simulated cycles;
- 36,864 completed result commits;
- key boundary-event count and ordering;
- output image SHA-256
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`;
- release build success from a clean validation checkout.

Performance runs must interleave the old and new paths. A change is retained
for speed only when the measured reduction exceeds run-to-run noise. A
correctness-preserving neutral result may be retained when it is required by a
later indexed path, but it must be reported as infrastructure rather than a
speedup.

## Registered slices

### HSIM-S1: remove inactive legacy Private139 scans

The active address-prefetch path still enters legacy payload-service loops.
Those loops traverse result-commit transactions, live operations, and pause
checkpoints before rejecting every entry because the address-prefetch gate is
active.

Move the placement check outside the whole legacy loop and skip construction,
sorting, and completion checks for that path. This slice changes only control
flow around code that cannot execute under the active configuration.

Primary locations:

- `src/cuda-sim/vulkan_ray_tracing.cc`, legacy Private139 pause collection;
- the legacy result-write completion loop;
- the legacy Frontier completion loop;
- the legacy pause/checkpoint completion loop.

Risk: low. Verification should prove exact event and output identity with the
Context480 plus Private139 address-prefetch configuration.

### HSIM-S2: index ready result-commit transactions

`rtcore_service_v05_ready_result_commits()` currently rebuilds a ready vector
by traversing every live result-commit transaction on every simulated cycle.
The same vector is then revisited during collection, arbitration, and apply.

Add a per-SM ready index updated only when:

- the final acknowledgement changes a commit entry to completion-ready;
- an already captured completion remains blocked and must be retried;
- the completion is accepted or invalidated and leaves the ready set.

The transaction map remains the owning store. The index contains stable keys
or validated handles and must preserve the existing operation-key order for
same-cycle candidates. Result application, target arbitration, and
backpressure rules are unchanged.

Primary location:
`src/cuda-sim/vulkan_ray_tracing.cc`,
`rtcore_service_v05_ready_result_commits()`.

Risk: medium. The implementation must cover late acknowledgement, retry,
terminal completion, direct successor, and erased-generation cases.

### HSIM-S3: index Private139 issue and post-return states

The event-index candidate already indexes four fixed-latency return classes,
but the service still traverses the owning maps to find operations waiting to
issue. It also scans all pending targets after operand return while waiting for
the selected execution unit to consume or reject the response.

Maintain per-SM active collections for:

- result writes waiting to issue;
- Complex Frontier reads waiting to issue;
- pause/checkpoint reads waiting to issue;
- target operand reads ready to issue;
- operand-returned targets waiting for unit consumption or late rejection.

Insert and remove entries at the existing state transitions. The active
collections do not own request state. Every use must validate generation,
operation sequence, reservation, and current state against the owning object.
Arbitration policy and deterministic tie order remain unchanged.

Primary location:
`src/cuda-sim/vulkan_ray_tracing.cc`,
`rtcore_v05_step_private139_live_service()`.

Risk: medium. Stale handles, late reject reinsertion, and erase order require
explicit regression coverage.

### HSIM-S4: incrementally maintain warp scheduling inputs

Warp-priority construction currently traverses resident-warp records and the
256 RequestControl entries, sometimes several times in one cycle for
nomination, prefetch, grant, execute, and result ordering.

Maintain the following derived state incrementally:

- resident generation by resident-warp slot;
- remaining non-terminal request count by resident-warp slot;
- ready-since cycle and age-escape state by RequestControl entry;
- a generation number for cached priority tuples.

Update these values at RequestControl lifecycle transitions, admission,
terminal/pause transitions, resume, and resident-warp release. Arbitration
reads the cached tuples but keeps the same comparison and tie-breaking rules.

Primary locations:

- `rtcore_v05_build_private139_warp_priorities()`;
- `rtcore_v05_private139_ready_age_observe()`;
- address-prefetch and result-commit arbitration callers.

Risk: medium to high. This slice starts only after S2 and S3 expose exact state
transition hooks. A debug-only full recomputation should compare the cached
state against the original calculation during qualification.

### HSIM-S5: direct owner-to-resident-lane lookup

The root scheduler already holds the winning RequestControl owner, but it
searches all resident warp records and up to 32 lanes per warp to recover the
corresponding resident record and lane.

Add a per-SM binding indexed by RequestControl slot and generation. Install it
at request-owner allocation and clear it at owner release. The root scheduler
uses the direct binding and validates the owner identity before reservation.

Primary locations:

- `rtcore_v05_publish_table_eligible_roots()`;
- `rtcore_service_v04_control_first_root_scheduler()`.

Risk: medium. Slot reuse and generation rollover must not expose an old
resident record.

### HSIM-S6: remove RT-unit full-warp copies and narrow completion scans

`rt_unit::cycle()` traverses all current RT warps several times each cycle.
The completion pass copies each full `warp_inst_t` into a temporary object
before checking it. The flat profile identifies `memmove` as the largest leaf
sample, and RT completion accounts for 5.89% of cycle time.

First replace read-only full-warp copies with references. Then maintain a
small collection of warps whose completion conditions may have changed due to
an RTcore completion, memory response, intersection completion, or write
acknowledgement. Keep periodic or debug full-scan verification until exact
equivalence is established.

Primary location: `src/gpgpu-sim/shader.cc`, `rt_unit::cycle()`.

Risk: low for removal of the read-only copy; medium for the completion-candidate
index.

### HSIM-S7: maintain memory-request class counts

Replay-result consumption repeatedly asks for total, Global, and Shared request
counts. The Global count currently walks the complete per-SM request deque.

Maintain total, Global, and Shared counts on every queue insertion, removal,
requeue, and clear. Retain a debug-only recount assertion. This removes queue
traversal without changing request order or frontend arbitration.

Primary locations:

- `src/cuda-sim/vulkan_ray_tracing.cc`, memory-unit request queue helpers;
- `src/gpgpu-sim/shader.cc`, replay-result consumption.

Risk: low to medium. All exceptional removal and requeue paths must update the
same counters.

### HSIM-S8: incrementally maintain observation-only occupancy

PMU finalization traverses resident records, RequestControl entries, and target
slots to reconstruct occupancy every cycle. Maintain occupancy counters at
allocation and release. Build the full diagnostic classification only when a
diagnostic record is requested or when debug verification is enabled.

Primary location:
`src/cuda-sim/vulkan_ray_tracing.cc`,
`rtcore_v05_finalize_pmu_cycle()`.

Risk: medium. PMU conservation must remain exact. This slice is lower priority
because PMU finalization currently accounts for only 0.20% of cycle time.

### HSIM-S9: per-SM active-work mask and idle fast paths

After S2 through S8 provide reliable state-transition hooks, maintain a per-SM
mask for Node, Private139, Instance, Primitive, Complex, boundary/recovery, and
memory-frontend work. A service with no active state and no due event can take
an idle accounting path without entering all subordinate functions.

This does not skip simulated GPU cycles. It only skips host function work for
components whose modeled state is empty in that cycle. This is expected to be
most useful for multi-SM simulations where only a subset of SMs currently owns
RT work.

Risk: high. It is scheduled last because every producer of work must update the
mask correctly. A full-scan debug oracle is required before performance use.

## Explicit non-targets

The following fixed-size checks are not removed by this plan without separate
timing-model evidence:

- RequestControl bank/row arbitration that represents real parallel selection;
- Private SRAM bank and return-port conflicts;
- operation-slot, Node-unit, Primitive-unit, and Instance-unit availability;
- result-commit resource credit and atomic multi-credit acquisition;
- cache, interconnect, and DRAM cycle functions;
- top-level simulated-cycle advancement.

The first implementation batch is S1, S2, and the issue-side portion of S3.
S4 through S9 depend on the state-transition hooks established by those
slices.
