# Simulator acceleration integration and experiment default

2026-10-14. Integrated into local main; required functional gates and post-merge default-entry smoke pass.
User instruction: pause performance testing, verify functionality, merge to main,
and use the optimized Simulator by default for subsequent experiments.
Process mode: heavy_l2_l3 because this integrates a long-lived branch and changes
the experiment launch default. This document is the integration review/trace.

## Scope and acceptance

Integrate the acceleration branch's Simulator, Mesa and Renderer pins plus the
root experiment launcher. Existing independent development worktrees are not
reset or merged. Original `main` is `c76021248ce5a546879d506caea8b5d53dd66996`;
the acceleration branch is a descendant, allowing an exact-tree fast-forward.
The isolated `codex/pristine-memory-interval-20261014` experiment is excluded.
Its performance queue stopped after one original CAR run and is now paused by
the user. No new performance comparison or automatic retry is authorized.

Required functional gates: host helper/event/wakeup/memory fixtures; existing
ABI/compiler/continuation/lifecycle/tool tests; same-model CAR/ROBOT reference
versus optimized execution; detailed same-address atomic; unchanged Shared352
fallback; actual optimized launcher smoke; source/binary identity and clean diff
checks. Performance comparisons and the other four scene loader integrations
are deferred and are not claimed as passed.

## Default entry point

`run_sh/run_raytracer.sh` now selects `SIM_PROFILE=optimized` by default:
the exact named Context480 + Private139 research environment, 4 SM Workers plus
coordinator, H100 windows, replay events and DRAM quiet fastpath. `reference`
keeps the same model but uses one Worker, H1, events off and quiet off. `custom`
does not inject a preset; the existing controlled functional regression runner
explicitly selects it. Explicit workload/model overrides remain subject to the
Simulator's existing qualification checks. Detailed mode replaces the launcher's
implicit large-image functional-mode switch unless the caller explicitly selects
a different execution mode.

This is the user's explicit experiment-default decision, not a promotion of
candidate hardware architecture into RTcore common/design. Raw-library storage
defaults remain Shared352; Perfect-memory parallelism and new synchronization
semantics remain outside the accepted scope. See `run_sh/SIMULATOR_PROFILES.md`.

The local runtime installation has its own Mesa library/ICD instead of using the
old worktree build symlink into another development branch. Launch checks the
installed binary hashes and current `src` trees and rejects stale/modified source.
`SIM_RUNTIME=source` selects ordinary source-build paths. The installed local
configuration has 4 simulated SMs; the preset itself does not change SM count.

## Functional gate found and fixed a real statistics race

The first CAR pair matched image, simulated cycles/instructions, complete ICNT
stream, PTX/per-line instruction statistics and all 398 named model counters per
owner. Expanded legacy statistics exposed different RT average occupancy.
Inspection found `rt_total_cycles_sum++` on shared `shader_core_stats`, and shared
RT warp-latency/completion/histogram/write/max counters written by owner Workers.
Even observation-only unsynchronized C++ writes are a data race, so this blocks
integration until fixed; it is not waived as an unrelated PMU failure.

Commit `687c5514` puts those legacy counters in a fixed per-SM row collection.
Workers update their own rows. The coordinator reduces them after joining
Workers; total active cycles are derived from the existing per-SM cycle array.
The visualizer's instantaneous RT warp distribution now aggregates the owner
rows instead of whichever Worker last overwrote a shared scalar. No hot-path
global lock/atomic is added. Counter printf widths for 64-bit totals are fixed.
These are host observation fields, with no new hardware carrier/width/tag/storage.

The eight-owner, 80,000-update fixture verifies totals, maxima, histograms and
repeatable non-destructive reduction; Helgrind reports zero errors. The complete
release build passes. Initial build errors identified the visualizer's remaining
old scalar reads; those now use the same per-owner snapshots. Initial and final
build evidence is retained.

Final Simulator library SHA256:
`ea7ce8283c3ec870d9158750a0d74ddfb92bef9756f78c4ccb458b1f1c52a6c5`.
Mesa remains `72a3eb26b366d5fd4d00526be978a9156809950c15eb9cffed05bc0227c7247d`;
Renderer remains `ece73307a6e5dea9e72034928f2bfa1840c54eb2fae7a3ba272a4b28e3cbd101`.

## Separate known ICNT observation issue

H100's legacy Local-Xbar utilization includes all queued descriptors, including
future `ready_cycle` values; arbitration itself tests `ready_cycle <= visible_cycle`.
Legacy `cycles` counts every pre-advanced network tick, including unused terminal
window tail ticks, while `gpu_sim_cycle` is correctly reduced to actual completion.
In the CAR reproduction, both programs finish at 946,792 simulated cycles, while
the optimized legacy network count is 946,853. Input average utilization is
0.0026 versus 2.3090 because of those future descriptors. This is not hardware
buffer occupancy and must not be used as such.

Source: `local_interconnect.cc` RR/iSLIP readiness checks, unconditional queue-size
statistics and `cycles++`; `gpu-sim.cc` causal-window terminal `executed_core_ticks`
correction. These observation counters are not consumed by the arbitration logic.
Full timestamped ICNT streams and packet totals are checked separately and match.
Their raw differences remain in `*-legacy-counter-differences.json`; the legacy
network cycle/utilization diagnostics are explicitly not qualified. Fixing this
accounting is deferred, consistently with the existing paused PMU campaign; it
does not waive the RT data race above. Stable hardware timing/PMU certification
is not claimed by this functional integration.

## Verification evidence

Evidence roots are `tmp/main-integration-20261014/` and
`tmp/main-integration-20261014-fixed/` in the acceleration workspace.
The first preserves the pre-fix pair, dispatch, helper tests, failures and source
analysis; the second uses the rebuilt library for final model comparisons.
Every run uses isolated outputs, frozen inputs/config/actual library hashes,
six logical host CPUs and a 600% quota. Functional tests do not wait for an idle
performance window; timings are diagnostic and not speedup samples.

- Directed preparation/wait/exit/owner/events/activity/Node/Instance/idle-PMU/
  texture/memory tests pass, including ASan/UBSan paths and the actual memory API
  fixture. Production memory source hashes still match that fixture's build.
- Existing functional unit suite: initial 185 pass / one stale source-location
  assertion. The assertion inspected the dispatcher after the implementation
  moved into `rtcore_service_v05_complex_stack_impl`; it now checks that actual
  body and both dispatcher specializations. All seven tests in that selector pass
  on rerun, closing the original 186-test set without relaxing the policy check.
- Final-library Shared352 before/after: exact image, cycles/instructions, PTX,
  owner model, ICNT and resource snapshots pass (32,917 cycles / 12,560 instructions).
- Final-library atomic reference/optimized: 16 increments, complete unique ticket
  permutation, identical digest/ICNT/cycles/instructions pass (6,120 / 240).
  H100 records one atomic completion fence; H1 records zero.
- Final-library DRAM quiet differential: 48 configurations at O0 and O3, negative
  gate/assertion cases pass. Only the test CPU affinity is adapted to this host.
- Preset/runtime loader tests pass, including shell quoting, explicit overrides,
  reference selection, stale source and corrupted-binary rejection.
- Actual default-launcher smoke passes; repeat on merged main is required below.

The final CAR/ROBOT matrix and integration commit will be appended after completion.
Neither the historical six-scene campaign nor old PMU acceptance is closed here.

## Final pre-merge matrix

Same library, complete scenes, 4 SMs, 16×16/2spp, shader 0; all four owners covered.

| Scene | Reference and optimized simulated cycles | Instructions | Qualified comparison |
|---|---:|---:|---|
| CAR | 946,792 | 1,148,916 | PASS |
| ROBOT | 2,582,927 | 1,706,813 | PASS |

Both pairs match images, PTX, per-line instruction statistics, complete ICNT streams,
all 398 model counters per owner, core cycles/instructions, packet/cache counters
and corrected RT legacy occupancy; resources are drained and worker errors zero.
The pre-fix CAR serial reference also matches the new serial functional signature.
Legacy network observation differences remain explicitly outside this PASS.
ROBOT's unused network tail is 16 ticks; its legacy input utilization is
0.0037 versus 2.4609. These diagnostic values are retained rather than rewritten.

No measured wall/CPU values from this busy-host qualification are promoted into
performance results. Integration has no remaining pre-merge functional failures.
A post-merge default-entry smoke and actual branch/pin observations complete the
handoff; their result is recorded in compact control and the adjacent JSON report.

## Main integration completed

Workspace main fast-forwarded from `c7602124` to integration commit `a33d66d3`.
The local Simulator main is pinned through the workspace; Mesa main and Renderer
master were fast-forwarded in this worktree's isolated submodule repositories.
Other development worktrees retain their branches and files. No remote push was
performed. Subsequent evidence-only commits do not change the tested source trees.

The default launcher was executed again from main without SIM_PROFILE: optimized
profile, detailed mode, four Workers, correct private Mesa runtime, complete 4×4
image and quiescent resources all pass. The three repository src-tree hashes match
the pre-merge functional-tested trees. Actual installed library/config/SPIR-V hashes
are verified at launch. Performance queues remain inactive and explicitly paused.

Future experiments use the main worktree at
`/home/liuql/projects/graphics-simulator-acceleration` and its ordinary
`run_sh/run_raytracer.sh` entry. The initial original-only memory experiment remains
separate, preserved and unmerged. Pending legacy ICNT accounting, the additional
four scene loaders and performance repetitions are follow-up work, not implicit
acceptance claims.
