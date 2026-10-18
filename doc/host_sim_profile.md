# Host execution profiling

The single-SM optimization layer was closed on 2026-09-27. See
[the closure record](host_single_sm_optimization_closure_20260927.md) before
interpreting the historical profiles below.

The [current merged runtime report](host_sim_runtime_profile_current_20260924.html)
was measured on 2026-09-24 after tasks 01 through 08 were closed. It records a
clean `0432f90e` build, a profiler-off correctness qualification, three complete
profile attempts, explicit CPU/SMT-load screening, and the accepted low-noise
sample. Its machine-readable
[data bundle](host_sim_runtime_profile_current_20260924.json) includes all 124
raw profiler records as well as the interpreted stage and activity tables.

The [historical runtime report](host_sim_runtime_profile.html) was refreshed on
2026-09-22 with the S7 qualification sample, selectable earlier profiles, and
a source-level audit of the then-remaining single-thread overhead. Its
[data bundle](host_sim_runtime_profile_data.json) preserves all seven source
profile records used by the report, input paths, and SHA-256 hashes. The
[previous report](host_sim_runtime_profile_20260921.html) is retained as a
historical view. The 2026-09-24 profile is for hotspot localization; it does not
establish an end-to-end speedup against S7 because the two records were not a
controlled same-CPU A/B pair.

The subsequent [fixed-CPU four-version comparison](host_speed_comparison_20260922.html)
records four warmups, sixteen profiler-off measurements in balanced order, and
four separate diagnostic profiles. S7 was faster than the pre-scan version in
all four paired blocks, but substantial SMT contention and a small sample leave
the net code speedup uncertain. All runtime evidence is preserved under
`graphics/tmp/host-speed-ab-20260922/`; the report links its summary and manifest.

CPU affinity must be verified for the actual simulation threads, not inferred
from the launch command. The initial preflight found a helper widening its mask
after `taskset`; Mesa's queue code supports this behavior. The controlled runs
used an identical benchmark-only exec wrapper for all versions that inherited
one selected CPU and rejected later `sched_setaffinity` calls with seccomp.
Simulator and Mesa source were unchanged. A user systemd scope enforced the
3400% aggregate CPU quota; its cpuset controller was unavailable. This prevents
the benchmark from widening its own affinity, but does not reserve the physical
core against other users or eliminate shared-cache and memory contention.

Vulkan-Sim can report where the host CPU spends time while advancing the
timing model. The profiler is disabled by default and does not change modeled
hardware state, scheduling, or timing.

Enable it with:

```bash
VULKAN_SIM_HOST_PROFILE=1 <simulation command>
```

`VULKAN_SIM_HOST_PROFILE_PERIOD` controls the deterministic sampling period.
It defaults to 256. Values below four are clamped to four because the profiler
uses four mutually exclusive sample classes:

1. top-level clock-domain stages;
2. shader pipeline stages;
3. functional units;
4. individual SM, cluster, L2-partition, DRAM-channel, and observation work.

Keeping the classes on different simulated cycle calls prevents the timers for
fine-grained components from being charged to their enclosing stage. A period
of four profiles one class on every `gpgpu_sim::cycle()` call and has the
highest overhead. Larger values reduce overhead and require longer runs for
stable per-resource results.

The total time of `gpgpu_sim::cycle()` is accumulated on every call while the
profiler is enabled. Only its internal stages use sampling. This gives the
driver record an exact cycle-function total instead of subtracting two sampled
estimates.

The profiler reads both environment variables once when the simulator library
is loaded. When disabled, it performs no clock reads and emits no profile
records.

Output records begin with `VULKAN_SIM_HOST_PROFILE`. Each timed record contains:

- `cpu_ns`: CPU time measured in sampled calls;
- `estimated_cpu_ns`: sampled CPU time scaled to all cycle calls;
- `share_total_pct`: the estimated fraction of top-level cycle CPU time;
- `calls`, `min_ns`, and `max_ns`: raw sample statistics.

The summary also reports the exact active-SM count accumulated on every core
clock, plus the four sampling counts. `active_sm_histogram` is not sampled.
Per-SM `sm_activity` is sampled and is intended to reveal load imbalance.

The `driver` record times the complete simulation loop with CPU and monotonic
wall clocks. It compares exact CPU time with the sampled estimate for
`gpgpu_sim::cycle()`; their difference estimates stream-manager, activity
checking, deadlock checking, functional-simulation, and other work outside the
hardware cycle function. `wall_ns` can be compared with scheduler wall counters
to separate the Worker phase from the rest of the simulation loop.

`detailed_observation` is nested work used to collect cache, occupancy, power,
and similar statistics. It is reported separately from the hardware stages;
do not add it to the top-level stage percentages because its time is already
inside DRAM, L2, or Core execution.

The `rt_stage` records further divide sampled `rt_unit` time into replay
preparation, replay advancement, replay-result consumption, ingress/retire
handling, request-state updates, response/writeback, memory scheduling, and
completion checks. These records are nested in `rt_unit`; do not add them to
top-level or shader-stage percentages.

The `replay_stage` records further split `replay_advance` into scheduler/PMU
setup, the legacy replay tick, Private139 service, root control, the typed
Node/Stack/Instance/Primitive/Complex units, boundary and recovery work,
runtime-write arbitration, sideband publication, and PMU finalization. They
are nested in both `replay_advance` and `rt_unit`.

The `node_order`, `node_service`, `node_pmu`, `node_log`, and
`node_result_commit` replay records divide the sampled `node` record further.
They are nested in `node`, `replay_advance`, and `rt_unit`.

The `result_address`, `result_collect`, `result_arbitrate`, and `result_apply`
records divide `node_result_commit` into Private139 address preparation,
completed-result collection, target arbitration, and the accepted completion
state transition. They are nested in `node_result_commit`.

The current implementation records data from Vulkan-Sim's single simulation
thread. Before parallel simulation workers are enabled, its aggregation must be
changed to per-worker storage followed by a deterministic merge; the present
plain counters are intentionally not a synchronization mechanism.

Convert the records in a simulator log to JSON with:

```bash
python3 scripts/parse_host_sim_profile.py run.log -o host-profile.json
```

The parser preserves repeated reports instead of silently replacing them, so
logs containing intermittent or multi-kernel statistics remain inspectable.
