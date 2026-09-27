# Host simulation optimization evidence

This optimization layer was closed on 2026-09-27. The consolidated result,
accepted changes, rejected experiments, and transition to multi-SM work are in
[the single-SM closure](host_single_sm_optimization_closure_20260927.md).

This note records host-only implementation changes. They do not alter modeled
latencies, issue widths, queue capacities, arbitration, or cache behavior.

The ordered follow-up work is registered in
[`host_sim_scan_elimination_plan.md`](host_sim_scan_elimination_plan.md).

## Qualification workload

- workload: LumiBench scene 1, shader type 18
- launch: 32 x 16, one simulated SM
- storage path: Context480 + Private139, four Private139 banks
- modeled cycles: 233,238
- completed result commits: 36,864
- output image SHA-256:
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`

The cycle count, commit count, and image hash remained exact after every kept
change. The final 131-line core/L2 cache-statistics extract also remained exact
with SHA-256
`3dc58c8c55f7195370581ffe9a8fa208cb06644789b1e224490254906ad04c95`.
The two startup-gate-cache runs additionally produced identical 129-line final
L2 extracts with SHA-256
`11e6c746a6c8dc18f9a04c247d9cdcd0bb296e664d8e031fcf43c3bec749b7dc`.

## Results

| implementation point | wall time (s) | observation |
| --- | ---: | --- |
| profiled starting point | 40.36 | large RT target-engine copies dominated `memmove` |
| direct selected-route in-place commit | 34.68 | `result_apply` estimate fell from 3.46 s to 1.60 s |
| reusable result-ready scratch list | 34.14 | removed at least one million vector-growth moves |
| direct cache-stat aggregation | 30.92, 30.48 | removed checked `cache_stats::operator()` from the hot list |
| fixed cache-stat arrays | 29.98, 30.64 | removed nested-vector allocation and row-by-row clearing |
| reuse ordered result-map iterators | 29.67, 29.76 | removed repeated result-transaction tree lookups within each service cycle |
| cache startup-immutable PMU and scheduler gates | 25.05, 25.14 | removed per-cycle and per-RT-instruction process-environment lookups |
| allocation-free empty legacy RT queues | 21.78, 21.87 | replaced per-thread empty deques with lists that allocate only when a transaction is inserted |
| skip already-registered Private139 target reads | 21.55, 21.25 | stopped rescanning target slots after their Private139 read entered the pending table |
| construct only the selected Private139 timing state | 20.06, 19.53 | removed zero-initialization of the two unused target-unit states from each atomic read attempt |
| reuse result-collection scratch and fixed winner slots | 19.64, 19.74 | removed per-cycle vector and tree allocations and skipped a RequestControl rescan when no completion arrived |

The final two-run mean is 19.69 seconds. Relative to the preceding
19.795-second mean, this slice reduced host time by 0.53%. Relative to 40.36
seconds, host time fell by 51.2%, and simulated cycles per wall second
increased by about 105.0%.

The largest RT-specific gain came from copying only the active slot and ready
FIFO during transactional updates, and from avoiding a second full target
engine copy during direct successor routing. The largest simulator-wide gain
came from aggregating fixed-size cache counters directly instead of invoking a
checked accessor for every counter on every detailed-observation cycle.

## Remaining sampled costs

After the cache-stat changes, a low-frequency `perf` run attributed the largest
flat samples to libc string comparison (13.0%), `memmove` (9.8%), `memset`
(5.6%), result-transaction tree iteration (about 6.0% across const and mutable
iterators), allocation/free paths, and DRAM/cache execution. String-call probes
showed that the largest remaining `strncmp` group is outside the RT target
engine, including Vulkan loader dispatch. A temporary production-gate cache
removed the repeated RT gate comparisons but produced no measurable wall-time
gain and was not retained.

Reusing the ordered-map iterators removed the previously sampled 1.84%
result-transaction `find` hotspot; the result-commit service itself fell from
2.81% to 2.30% in the low-frequency samples. Temporary `mem_fetch` constructor
copy changes preserved exact output but changed the two-run mean by less than
measurement noise, so they were not retained.

A call-site probe then found that PMU attribution queried one environment
variable more than one million times, while the RT instruction scheduler read
and parsed ten startup gates at least 100,000 times each. Caching these immutable
values removed those call sites. In the post-change `perf` sample, `getenv` was
absent from the hot list. The largest flat sample is now `memmove` at 11.96%,
followed by `memset` at 7.32%, ordered-tree iteration at 7.31% combined, host
allocation paths, DRAM service, and Private139 service. This prompted direct
caller and allocation probes before changing data layout or object lifetime.
Multi-SM host parallelism remains separate work.

Caller probes showed that the apparently large short-`memmove` sample did not
translate into wall-time savings: reusing the full warp scheduler list yielded
25.03 s and 25.32 s, a 25.175-second mean that is 0.3% slower than the
25.095-second baseline, so that experiment was reverted. Allocation tracing
then exposed the material cost: copies of `warp_inst_t` default-constructed an
empty `std::deque<RTMemoryTransactionRecord>` for every lane, causing about
49.97 million 64-byte allocations and another 49.97 million 512-byte
allocations in this workload. The queue only uses ordered iteration and
front/back operations, so an allocation-free empty `std::list` preserves its
observable behavior. The post-change probe reduced each deque-allocation site
to about 1.59 million calls, a 96.8% reduction; those remaining calls belong to
the separate ray-coherency queue and queues that are actually instantiated.

The next RT-specific pass found that `next_prepared_private139_read()` still
considered slots whose first Private139 read had already been registered. The
caller scanned all target slots every cycle, rediscovered these requests, and
then rejected them with a pending-map lookup. Excluding slots with
`private139_required=1` preserves the existing retry state machine: a late
SRAM response remains in the pending table and is retried there, while a new
slot is registered exactly once. The sampled Private139 share fell from 29.29%
to about 27.16% across the two qualification runs. Both runs retained 233,238
modeled cycles, 36,864 completed commits, the expected image hash, and the
129-line final L2 hash documented above.

Disassembly of the same service function then showed a roughly 432 KiB stack
frame. One atomic target-read attempt declared and zero-initialized Node,
Primitive, and Instance timing states together, although its target kind can
select only one of them. Their sizes are 77,056, 81,440, and 41,920 bytes.
Giving each mutually exclusive branch its own state reduced the function stack
frame to about 280 KiB and avoided clearing the two unused states. The sampled
Private139 estimate fell again, from about 5.28 seconds before this change to
3.72 and 3.68 seconds, or about 20.67% of total host cycle time. Modeled state
is still committed only after the same unit reservation and atomic SRAM read
succeed; both qualification runs retained all exact invariants.

The post-change low-frequency profile placed ready-result commit at 4.12% of
flat samples and about 18.5% in the nested host profile. Its collection stage
allocated a fresh vector each cycle and represented at most four bypass and
table winners with ordered sets. Reusing the bounded iterator vector and
holding one iterator per target removes those allocations. The second
RequestControl age scan now runs only when a completion actually changed an
entry. The collection estimate fell from a 274.95 ms two-run mean to 208.19
ms, a 24.3% reduction, while the full ready-result service estimate fell by
about 2.6%. The wall-time improvement is small but repeatable, and both runs
retained all exact invariants.

## Evidence directories

- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/direct-route-inplace-profile-r1`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/ready-scratch-profile-r1`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/cache-stats-direct-profile-r1`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/cache-stats-direct-profile-r2`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/cache-stats-fixed-profile-r1`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/cache-stats-fixed-profile-r2`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/cache-stats-fixed-lowfreq-perf-r1`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/result-iterator-profile-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/result-iterator-profile-r2-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/result-iterator-lowfreq-perf-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/getenv-cache-profile-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/getenv-cache-profile-r2-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/getenv-cache-probe-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/getenv-cache-lowfreq-perf-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/memmove-timing-probe-after-getenv-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/scheduler-reuse-profile-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/scheduler-reuse-profile-r2-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/new-timing-probe-after-getenv-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/lazy-rt-queue-profile-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/lazy-rt-queue-profile-r2-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/new-timing-probe-lazy-rt-queue-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/private139-required-filter-r1a-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/private139-required-filter-r2-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/private139-exclusive-timing-state-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/private139-exclusive-timing-state-r2-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/exclusive-state-lowfreq-perf-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/result-scratch-fixed-winners-r1-20260922`
- `/home/liuql/projects/graphics/tmp/host-parallel-profile-20260921/result-scratch-fixed-winners-r2-20260922`
