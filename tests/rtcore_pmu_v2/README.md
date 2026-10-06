# PMU V2 causal and counter core

This is a candidate component, **not actual-chain PMU acceptance**. A separate default-off TEST probe now observes the global CORE clock and real
Scheduler input reservation (C02), preserving rejected scope bits as provenance.
It leaves unfilled Slots unresolved and does not yet qualify the RT work window; existing `pmu_v2_integration_incomplete` remains in
place, and no default/ABI/operation scheduling changes occur.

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
