# Host simulation optimization evidence

This note records host-only implementation changes. They do not alter modeled
latencies, issue widths, queue capacities, arbitration, or cache behavior.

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

## Results

| implementation point | wall time (s) | observation |
| --- | ---: | --- |
| profiled starting point | 40.36 | large RT target-engine copies dominated `memmove` |
| direct selected-route in-place commit | 34.68 | `result_apply` estimate fell from 3.46 s to 1.60 s |
| reusable result-ready scratch list | 34.14 | removed at least one million vector-growth moves |
| direct cache-stat aggregation | 30.92, 30.48 | removed checked `cache_stats::operator()` from the hot list |
| fixed cache-stat arrays | 29.98, 30.64 | removed nested-vector allocation and row-by-row clearing |
| reuse ordered result-map iterators | 29.67, 29.76 | removed repeated result-transaction tree lookups within each service cycle |

The final two-run mean is 29.715 seconds. Relative to 40.36 seconds, host time
fell by 26.4%, and simulated cycles per wall second increased by about 35.8%.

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
2.81% to 2.30% in the low-frequency samples. The next optimization slice should
profile `mem_fetch`/`warp_inst` copies before changing their ownership or
lifetime. Multi-SM host parallelism remains separate work and is not needed to
obtain the gains above.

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
