# RTL compute calibration v1

Status: explicit opt-in candidate in `codex/rtl-calibration-20260923`; not a production/default promotion and not full RTL resource equivalence.

## Baseline and use

This worktree snapshots Simulator HEAD `7f183454` plus the source edits present when work began, in baseline commit `cb590591`. Those baseline edits are not changes introduced by this calibration. The shared main checkout is untouched.

Build and run using this worktree's library. After setting the experiment environment:

```bash
source configs/rtl-compute-20260923.sh
# Set GPGPUSIM_ROOT to this worktree before launching the usual benchmark runner.
```

The explicit gate is `VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION=1`. Unset it to retain the preexisting compute configuration. The sourceable script also sets the listed memory/Private139 and reciprocal knobs; use a fresh shell or restore those separately when comparing defaults. The fixed compute profile is applied after existing timing overrides, so its values take precedence. It logs `RTL_COMPUTE_CALIBRATION ... full_resource_equivalence=0`.

## Applied values

| Resource | Candidate | Interpretation |
| --- | --- | --- |
| Node | one unit, latency50, II18, issue width1 | Homogeneous projection of one RTL chain; does not duplicate root/child dedicated chains |
| Node credit | three total across input reservation, pipeline and blocked result | A reserved result accompanying the same input/pipeline is not counted twice; credit released only after the existing result sink accepts it; this is a conservative proxy until explicit bridge handoff is modeled |
| Node return | earliest capture+1 | Explicit restore boundary; existing sink backpressure remains variable, not folded into compute latency |
| Instance | one unit, latency38, II39, pipeline1 | Compute timing; shared RTL bridge is not replicated |
| Primitive | one unit, first batch63, II65, batch width/interval1, pipeline1, elastic | Aggregated triangle timing; procedural/batched behavior retains existing semantics |
| Node frontier | latency3, II1, capacity4 | All Node routes, including single/miss/recovery, are charged for the ordered RTL merge pipeline; existing NodeMultiChild timing category is reused for these Node operations |
| Other complex transitions | latency1, II2, at most one outstanding per non-Node operation kind | Existing unified engine remains shared; not a claim all Complex Stack components are 3/1 |
| Private139 (script) | banks4, address/atomic read latency1 | Does not add the missing four physical service-lane mapping or seed priority |
| Memory (script) | outstanding16, allocation budget1 | Does not add the missing response-capture cycle or widen the32B interface |
| Reciprocal (script) | existing Ventus integer translation enabled | Explicit numeric candidate; do not assume image hashes must match canonical division for all scenes |

Complex Stack credits remain held through result backpressure. Its configurable operation queue capacity is preserved; it is not confused with four pipeline positions. Node and Complex Stack tests exercise blocked results and credit reuse.

## Not yet calibrated

This patch deliberately does not claim completion of the entire handoff matrix:

- Submit serialization N+3/N+5 and admission-credit timing.
- Fixed RR per-target nominations, same-Control-bank write arbitration.
- Private139 four physical service lanes and seed/ordinary priorities.
- Shared top-level bridge arbitration and root/child split queues. Node credit release currently uses the existing Route sink acceptance, which can be later than RTL Route-to-bridge handoff; do not claim cycle-exact lifetime equivalence.
- Full Instance/Primitive lifetime coupling to the RTL bridge/commit engine.
- Memory response-capture staging and full commit/ACK cycle differential.
- Context128 alignment migration and one128B transaction reader. Current Context offsets/480B stride and three32B transactions remain unchanged.

Results are compute-calibrated model experiments, not fully RTL-calibrated throughput/PPA claims. Follow-up changes must keep these limitations visible rather than silently treating the profile as complete.

## Verification

`bash tests/rtl_calibration/run.sh` compiles the real timing drivers and verifies default preservation, concrete configurations, aggregate Node credits including pending SRAM reservations, Node-stack3/1 saturation and result-held credits, plus non-Node1/2 limits. Full build and runtime evidence are recorded in the graphics workspace `.build/rtl-calibration-20260923/`.

### Runtime qualification (2026-09-23)

Full release build (`make -j4`) and driver tests PASS. Scene1/shader18, 32×16,
2 samples, one SM completed in both configurations. Baseline: 233,238 simulated
cycles; calibrated: 438,023 cycles. Both execute 549,888 simulated instructions.
PPM SHA-256 is identical: `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`.
These are GPU simulated cycles, not host execution time or a hardware speedup measurement.

The first calibrated run exposed missing runtime classification for the new
per-kind Complex Stack credit (and aggregate Node credit): normal admission
backpressure was classified as invalid and aborted. The classifiers now report
pipeline backpressure; the rerun completes. The failed evidence is retained in
`calibrated-preissue-failure/`, successful evidence in `baseline/` and `calibrated/`.
This is one renderer qualification plus bounded driver tests, not an all-scenes
functional or cycle-exact RTL differential claim.

## 压力与PMU复核

2026-09-23 完成三场景×三压力档，保持计算单元数量不变。PMU提前退出汇总与Node共享credit统计已修正。结果、测量缺口和数量扫描前提见[压力报告](rtl_pmu_pressure_20260923/README.md)。
