# PMU V2 causal and counter core

The normal candidate software observer is `VULKAN_SIM_RTCORE_PMU_V2=1`.
It requires RTL calibration and the actual five-target scheduler, stays default
off, and does not enable the complete backend. The existing
`VULKAN_SIM_RTCORE_TEST_PMU_V2_FACTS=1` additionally selects detailed diagnostics.
Both use the same frozen facts, clocks, counters and cause walker. Full-backend
aggregate qualification, S11 and matching RTL/DC remain pending; normal PMU
software integration is not stable architecture or hardware fault qualification.

```sh
bash tests/rtcore_pmu_v2/run.sh
```

The runner uses the production C++14 language level, O0/O3 and strict ASan/UBSan
with checked STL assertions. Independent populations exercise 1000 cycles of
five targets, with two window views and known expected joint masks/relations.
Focused cases cover:

- AND field consumers, OR compatible holders and MIXED nesting; shared DAG
  memoization, exact holder-reference deduplication and dependency cycles;
- frozen facts, no same-cycle per-target budget reset, rotated diagnostic start,
  4096-node/16384-edge/32-depth limits and explicit unknown/truncation;
- depth-sensitive caching, shallower-query recovery, and a 35-level branching
  DAG that cannot cause exponential rewalking after depth truncation;
- accepted, witnessed rejection, universal necessary gates, possible-but-empty,
  unresolved and separate fault classes; fault retains raw acceptance;
- full/work window distinction, known/unknown backend conservation, exact
  40KiB joint and 960B selected leaf-pair software arrays;
- whole-frame atomic overflow checks, no silent clock-gap filling, and explicit
  configuration segmentation instead of mixing changed widths.

`rtcore_backend_v1_pmu.h` accepts only frozen observations. It does not call
arbiters, functional readers or resource allocators. Its resource keys, graph,
absolute cycles and counters are O/M, not hardware cost or added generation
tags. The registry names leaves without claiming all are active/observed.
Root and child share the actual Scheduler target; compute/post/RC events are
not additional Slots. Complex port width is distinct from Scheduler width.

Next integration must supply real C01–C15 hooks, actual winner/gate proofs,
existing holder/consumer release dependencies, full-clock/work qualification,
window inventory flow, reporting, and on/off output/cycle/request-order checks.
The core tests alone do not complete S09/S10 or authorize relaxing either guard.

The partial probe is `VULKAN_SIM_RTCORE_TEST_PMU_V2_FACTS=1`, requiring RTL
calibration and the five-target scheduler. `gpu-sim.cc::gpgpu_sim::cycle` observes
all physical SM clocks even when replay service is idle. The existing process
stop hook flushes the last clock because kernel-limit exit bypasses atexit.
Actual paired runtime evidence is recorded in the Graphics implementation audit.
Neither this TEST probe nor component passes accepts complete PMU V2.

The TEST probe reports full and owned-work views (schema3). RequestControl keeps
incremental O/V populations at publish, reserve, replace and retire; terminal
pending is counted through arm/consume/fault close. Existing owned read records,
Memory writes/queue, Private delta, B, root pending and publication/SM handoff
control masks qualify work. Retained Paused/Terminal identity alone does not.
Overlapping source views qualify by OR and are never summed as unique hardware
storage. Every actual CORE clock has start/end snapshots; final-ACK clearing
cycles remain work. Sources log only changes, and source areas/peaks are checked
by an independent interval reconstruction. The 16-run actual matrix includes
two profiles, both leaf units, multiwarp and shader-only cases; 7 negative
controls use real retained evidence. Actual causal gate/holder providers and
complete PMU/S09-S11 acceptance remain pending.

### Partial actual Complex input provider (2026-10-06)

Schema4 observes existing Complex input capacity and port checks and preserves
the actual decision. Universal necessary gates use OR across compatible input
holders and AND across each holder's actual release responsibilities. Real
conversion service, next-cycle reuse, accepted Private reads and exported
Memory/Shared reads are observed; ready/output and preissue dependencies retain
explicit missing hooks. Repeated raw gate attempts do not add Slots; actual C02
Filled overrides a blocked attempt in the same target/clock. All target roots
share one frozen owner/cycle graph and budget.

Eight actual on/off pairs preserve semantic output, cycles and real request/
capture/release order. Independent raw-fact reconstruction checks both windows,
joint masks and relation shapes, unknown masks and bounded truncation. Eight
positive/negative controls and O0/O3/strict ASan+UBSan component checks pass.
Leaf final totals currently cover **complete diagnoses only**; partial-known
leaf facts remain in raw holder records and unknown is never promoted to known.
Evidence: Graphics audit `pmu-gates-evidence.json` and `pmu-gates-qualified/`.
Other four input providers, remaining Complex release chains, full C01–C15 flow,
normal PMU integration and S09–S11 acceptance remain pending. Both guards remain.

Schema5 extends the TEST snapshot with a single shared compatible output pool.
Ready inputs waiting for an output reference that pool; its holders include
actual executing reservations, next-cycle reuse, forwarded final payloads and
observed Private capture capacity/port duties. Real Private issue_read refusal
results are saved per current operation/clock as O/V, never used by arbitration.
No same-clock refusal fact means missing evidence, not a guessed SRAM cause.
Memory/control duties and compatible preissue capacity pools remain explicit
unknown. Eight actual pairs and twelve raw-evidence controls pass, including
shared-output reference, pool population, false write-service and stale refusal
rejections. Evidence: `pmu-release-evidence.json`/`pmu-release-qualified/`.
Full PMU, C01–C15 completion and S09–S11 remain pending; both guards retained.

Schema6 installs a default-null observation callback on the original typed
input capacity and reservation budget refusals. Node, Triangle, Procedural
and Instance use their actual compatible ranges; root/child reuse Node input
resources. Existing Memory holder routing is the Private request location,
separate from the physical input index. Accepted reads, real Private input
reservation and leaf next-cycle reuse are observed; Ready/execute/post and
missing ingress dependencies remain unknown.

Eight actual pairs, seven raw-evidence controls and strict leaf/input/scheduler
checks pass. Actual SRAM multiwarp reaches 194 Procedural refusal snapshots;
Node/Instance and both leaf capacity/width failures plus callback disable are
component tested, not falsely claimed reached by that runtime matrix. Evidence
`pmu-inputs-evidence.json`/`pmu-inputs-qualified/`. The complete PMU and S09–S11
remain pending, with both guards retained.

### Schema15: readonly release providers and lossless diagnostic stock deltas

Native Instance execution/private-input/post release observations and the three
actual Node work positions now feed the original C02 input-refusal callback.
Accepted Private write deadlines and actual capture-port use are observed;
no selection or reservation is repeated. Compatible Node positions are OR
alternatives, while a position's unfinished consumers are AND requirements.
Unobserved Memory-capacity/preissue/control dependencies remain explicit unknown.
All snapshots, absolute clocks, matching identities and causal graphs are O/M/V,
not added hardware registers, ordinary internal tags or hardware generation.

Resource and L1-service diagnostics emit changed fields plus a complete initial
catalogue. Both native counters still observe every original start/end sample;
independent carry reconstruction preserves areas, coverage, peaks and flows.
Random component histories check exact reconstruction and readonly Native Node
object bytes under O0/O3/strict ASan-UBSan.

Graphics `pmu-execution-release-controls-qualified/evidence.json` records 28
actual runs/14 exact on-off pairs,20 exact prior-source comparisons and69 control
checks(63 mutations,6 positives). Finite Node pressure runs exhaust the three
work positions without exhausting the64-input pool. Node C02 shared-position
snapshot mutations therefore use only a bounded, hash-linked native prefix from
a retained larger log-budget failure; that prefix is not completed-run evidence
and does not qualify a Shared-profile Node capacity refusal. Earlier failed
matrices/suite are retained. Missing mutation witnesses now raise LookupError,
so an absent event cannot masquerade as the expected AssertionError rejection.

Normal PMU/full-backend guards and final S00-S11/RTL/DC acceptance remain pending.

### Schema16: normal summaries and independent streaming report

Normal PMU produces completed dual-window summaries; TEST mode preserves raw
facts for independent reconstruction. Every original clock/sample/transition
is still observed in both modes. The full backend guard remains separate.

```
python3 scripts/rtcore_pmu_report.py /absolute/runtime.log --output /absolute/pmu.json
```

This reporter reads completed records, validates windows/classes/known-unknown
conservation, stocks and service coverage, and names all seven families,
SINGLE/AND/OR/MIXED and missing/budget/cycle/depth diagnostics. It does not rerun
arbitration, predict a gate, or turn software counters into hardware cost.

Graphics `pmu-normal-final-qualified/evidence.json` qualifies30 real runs across
two profiles and five cases:off,TEST trace and normal summaries. Ten triplets
preserve images,semantic boundaries,cycles and nonempty actual production order;
all normal summary records equal TEST,whose20-run projection independently
reconstructs raw stock/service/causal/work data. Ten real-counter corruptions are
rejected,20 prior-source comparisons preserve actual behavior,and strict
component/contracts plus releasebuild pass. Initial obsolete guard assertion
and missing Embree SDK environment failures are retained,not counted as passes.
Unknown/opaque and fail-fast limitations remain explicit. No default promotion.
