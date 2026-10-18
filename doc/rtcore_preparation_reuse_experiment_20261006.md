# Private139 / Address preparation reuse experiment — 2026-10-06

Status: completed, rejected by the predeclared six-pair performance criterion. Candidate runtime source is withdrawn and the exact baseline library is restored. Reviewable patches and qualification evidence are archived; no architecture acceptance or default promotion.

## Objective and authority

Continue whole replay-advance optimization by removing unchanged candidate preparation rather than replay/commit model work. Actual baseline is Simulator 05e4ff75 (runtime d2fd75f7, modeled baseline 6fac956b), fixed renderer 84bec653, library SHA 45c9ae4ccebec70ea2291455ba23d2a30696453c03da2d69d4dbe8cc0d8f72f8. Process mode l2_lite: main-agent serial local implementation, bounded cache lifetime and differential qualification. RTcore design/common stay read-only. Existing event-index and frontier proposals remain review candidates.

The earlier frame candidate failed its 3% screen and is withdrawn. It is not this experiment's baseline. Address already borrows cached nominees and warp priorities; this experiment targets repeated bank filtering/winner preparation, not an alleged full-array copy.

## Two candidates

Private139: retain an owner-local sorted snapshot of ready pending-target iterators, ordered by immutable reservation_age, only for inherited execution policy. Invalidate on all three ready-list mutations: prepared-target insert, rejected returned read requeue, successful read removal. Invalidation marks dirty without touching an active borrowed snapshot. Rebuild from the live ready list before accessing retained iterators on the next call, so erased map nodes are never dereferenced through an invalid snapshot. Preserve original tie order by copying the ready vector and using the same std::sort comparator. Shadow freshly rebuilds and compares the entire iterator sequence before running the original sequence. Per-target validation, credit/retry dependencies, grant, cursor updates and PMU remain per-cycle.

Address: memoize the ordered visible candidate positions and winner position for each free Private bank. Key the memo on the live control mutation stamp, all five live latch counters, current per-bank nominee mask, and priority derived-generation. This includes mutations from earlier banks in the same call. Visibility deadline changes regenerate masks; a changed mask invalidates selection even when producer counters did not change. Candidate payloads remain borrowed from the existing current nominee table; no pending-result, reliable-write, SRAM-port or target-readiness eligibility is cached. Shadow recomputes the original selection loop with the full position mask and compares visible order and winner; actual grant/bypass PMU use current model state.

Qualification: Context480 + Private139, replay events on, event index and bypass candidate enabled, Address prefetch + bank-ready latch, inherited prefetch/execution policies, stage RR disabled, age escape zero. Explicit enabled but unsupported settings fail closed. Shared352 and other policies retain the original path with the new gate off.

Gate VULKAN_SIM_RTCORE_PREPARATION_REUSE=off|shadow|on (default off); scope VULKAN_SIM_RTCORE_PREPARATION_REUSE_SCOPE=private|address|both (default both). Scopes enable attribution without a second implementation. Off adds no cache mutations/statistics. New hit/rebuild/shadow counts are observation metadata, not PMU.

## Field and lifecycle contract

H: modeled request/target selection, bank/port availability, grants and latency behavior are unchanged; this experiment introduces zero hardware functional fields or carriers. Do not infer any existing hardware width from C++ types. The existing reservation-age comparator is retained; its physical carrier mapping is not resolved by this host experiment. M: borrowed map iterators, ready-vector snapshot, dirty bit, existing Simulator mutation/revision stamps used as memo keys, derived priority generation and candidate-position lists are host implementation views and checks. They are not new hardware tags/epochs, physical queues, or cost estimates. Existing RequestControl structures mix functional and validation information and are not blanket-classified as hardware. O: lookup/hit/rebuild/invalidation/shadow counts are host observation metadata. No new interface matching tag is introduced. Do not estimate hardware cost from C++ sizeof.

No cycle skip or model timing change, no new arbitration, no atomic/ICNT/perfect-memory change, no scheduling migration. Dynamic eligibility and accounting still execute every modeled cycle. Retained snapshots belong to one SM owner; one worker owns each owner at a time.

## Verification and performance plan (before implementation)

1. Test production memo/snapshot helpers at O0/O3 and ASan/UBSan. Cover invalidation during an active borrow, removing a map node before rebuilding, insertion/removal/age order and ties; key/mask changes; negative stale-selection detection. Test gate parsing and unsupported modes. Helpers alone do not establish full simulator memory/race safety.
2. Release build with at most 16 jobs; freeze baseline and candidate libraries/source manifests. Robot 16x16 / 1 spp off, shadow, on; exact all-owner model PMU/last cycles, image, PTX, ICNT stream/content digests, actual loaded library and drained queues/resources. Shadow must have nonzero checks/hits in both scopes.
3. Fixed Robot 64x64 / 4 spp, 16 SM, 16 workers, H=100, Context480+Private139, detailed memory. Profile/activity/detail and full ICNT byte logging off. Fresh baseline then candidate, same renderer/input/config/library path and CPU affinity 136–159, no concurrent own simulator. Shadow full qualification is diagnostic and not a timing arm.
4. First full pair is a bounded screen: require exact qualification and >=3% wall reduction to pursue reverse pair and stable repeated testing (six pairs, >=5 positive, median >=3%). If below screen, archive patch/evidence and restore baseline runtime/source; do not keep weak changes. If promising, run full shadow before repeated measurements and scope ablations; retain only qualified default-off code. No default promotion from this session.
5. Verify compact append-only offsets/checkpoint hashes and record inherited full-validator missing-offset failure separately. Commit evidence and synchronized control state.

Raw evidence: tmp/rtcore-preparation-reuse-20261006/. Wall and aggregate CPU are distinct. Historical activity budgets include necessary model work and are not projected savings. End-to-end time uses process launch to completion; instrumented shadow time is not a speed claim. Results will be appended below.

## Diagnostic narrowing before formal measurement

Combined v2 off/shadow/on smoke all qualify exactly (725172 cycles, 398 PMU fields per owner, image/PTX/ICNT/resource equality). Private shadow: 6880009 lookups, 6690225 hits, 12535729 actual reused waiting entries. Address shadow: 27423429 lookups, 25976266 hits, only 2359 actual reused candidates; 99643 candidates built during 1447163 rebuilds. The large Address hit count is dominated by empty selections. Withdraw Address memo before the formal timing screen: it adds a key lookup to near-empty work and has negligible repeated nonempty preparation in this diagnostic. This is a workload-specific rejection by operation count, not a measured Address speedup or regression.

Freeze combined-v2 artifacts separately. Final v3 restores the entire Address preparation function byte-for-byte to baseline, removes Address memo/helper/scope, and retains only Private139 sorted snapshot under the same default-off mode gate. Empty waiting lists use the original builder and do not enter the new cache. This keeps hit statistics meaningful and avoids checking a cache to sort zero elements. The gate remains conservatively qualified on the original test profile. v3 will rerun smoke qualification and the same predeclared fresh full baseline/candidate >=3% screen. No timing threshold changed after observing timings; no formal pair had begun when this narrowing was made.

## Reverse-screen refinement before candidate timing completed

The fresh full baseline qualified exactly at 16676112 cycles / model SHA 57476589c2cc813de666d5f1b7f669932b81bcabefcd8868f227a51bce7d7f10, but wall was 1247.647935 s and aggregate CPU 6240.581085 s. The previous experiment's same frozen baseline library/model needed 923.736534 s. This large host-time drift makes a one-way screen insufficient. Before reading the first candidate result, refine the bounded pursuit rule conservatively: if the first pair reaches >=3% wall reduction, a reverse pair (candidate then baseline) must independently reach >=3% wall reduction with positive CPU reduction before the six-pair stable-validation stage. If that confirmation fails, withdraw the prototype as not qualified; do not average a favorable drift into an acceptance claim. The six-pair stable criterion remains >=5/6 positive and median >=3%. No acceptance threshold has been relaxed. Host load is recorded; cores are not exclusive and no hard quota is delegated.

For the refined pursuit order, the bounded reverse confirmation precedes the diagnostic full-shadow run. Only after both timed screens pass will full shadow and the six-pair stable stage be pursued; full shadow remains mandatory before retention as a qualified performance candidate. This replaces the initial ambiguous ordering of shadow versus confirmation, not its correctness requirement. The initial full-on model/PMU/image/PTX/ICNT/resource qualification is still mandatory for the first screen.

## Preliminary timed screens (not stable qualification)

| Pair / order | Baseline wall s | Candidate wall s | Wall reduction | Baseline CPU s | Candidate CPU s | CPU reduction |
|---|---:|---:|---:|---:|---:|---:|
| 1 baseline → candidate | 1247.647935 | 1092.698797 | 12.4193% | 6240.581085 | 5767.231680 | 7.5850% |
| 2 candidate → baseline | 1049.301693 | 1003.041927 | 4.4086% | 5567.043869 | 4717.795352 | 15.2549% |

Both full pairs qualify exactly against the fixed reference: 16676112 cycles, all-owner 398-field PMU comparison, images, PTX statistics, ICNT stream/content digests and complete resource retirement. Private v3 work counts are identical between candidate runs: 185146923 nonempty lookups, 172805779 hits, 12341144 rebuilds, 167801358 rebuilt entries, 932361799 reused entries. This workload has appreciably more repeated waiting work than the smoke case. Host-time variability remains material; these two screens justify full shadow and the remaining four pairs, not default promotion or a stable 12% claim.

## Interrupted run and recovery — 2026-10-07

Full Robot shadow passed 185146923 nonempty preparation-order comparisons with the same fixed model, all-owner PMU, image, PTX, ICNT digests and resource retirement. Shadow timing is excluded from performance results.

The third complete pair also qualified, but regressed:

| Pair / order | Baseline wall s | Candidate wall s | Wall reduction | Baseline CPU s | Candidate CPU s | CPU reduction |
|---|---:|---:|---:|---:|---:|---:|
| 3 baseline → candidate | 895.339644 | 936.259444 | -4.5703% | 4579.475034 | 5323.815344 | -16.2538% |

Only two of the first three complete pairs are positive. The unchanged acceptance rule still requires at least five positive pairs out of six and median wall reduction of at least 3%; stable performance is not qualified.

At the user's next manual check, the original background session and its processes were gone. The fourth baseline had no exit/result artifact; its last progress record was at 00:24:19 +08:00, approximately 10 seconds into the run. The readable logs do not establish a termination cause. The host did not reboot, and all 480 frozen source/library hashes remain unchanged.

Preserve all three complete pairs, including the regression. Archive the unpaired fourth candidate (959.163920 wall s, 5247.974340 aggregate CPU s), the incomplete fourth baseline and interrupted sandbox outputs under `tmp/rtcore-preparation-reuse-20261006/interrupted-pair4-20261007/`. Exclude this whole incomplete pair regardless of the candidate's measured time; pairing it with a baseline many hours later would create an avoidable host-time gap. Restart pair four in its original candidate → baseline order, then complete pairs five and six. No completed pair is selected or removed based on performance.

Recovery evidence is `tmp/rtcore-preparation-reuse-20261006/recovery-20261007.json`. A separate user service, `codex-rtcore-preparation-reuse-resume-20261007.service`, runs the sequential `resume_matrix.py` with the same frozen libraries, renderer, model settings and CPU affinity 136–159. Core dumps are disabled for resumed arms; successful-run semantics are unchanged. The runner retains its existing affinity enforcement and raw host-load collection. No chat monitor or automatic wakeup is installed: check only when the user asks. The candidate remains default-off and uncommitted pending the declared final decision.

## Fourth pair — acceptance criterion already unreachable

At the 11:11 +08:00 manual check on 2026-10-07, the restarted fourth pair had completed and qualified against the same full reference. Baseline wall/CPU: 949.275575 / 5310.378223 s. Candidate wall/CPU: 969.880593 / 5257.573947 s. Wall reduction is -2.1706%; aggregate CPU reduction is 0.9944%.

Two of the first four complete pairs have negative wall reductions. Even if both remaining pairs are positive, the maximum is four positive pairs out of six, below the predeclared minimum of five. Performance acceptance is therefore already impossible; this is not a functional failure, nor a claim that the sixth-pair report has completed. Pair five's baseline has qualified at 940.214282 wall / 5343.176688 CPU s, and its candidate is running. Complete the existing six-pair series for the final evidence record, then archive the rejected patch and results and restore the exact baseline runtime/source. Do not relax the threshold or discard complete regressing pairs.

## Final six-pair results and decision

The independent background service exited successfully after all twelve formal runs and report generation. These are the six complete pairs; the interrupted, unpaired fourth attempt remains separately archived and excluded for the previously recorded pairing reason.

| Pair / order | Baseline wall s | Candidate wall s | Wall reduction | Baseline CPU s | Candidate CPU s | CPU reduction |
|---|---:|---:|---:|---:|---:|---:|
| 1 baseline → candidate | 1247.647935 | 1092.698797 | 12.4193% | 6240.581085 | 5767.231680 | 7.5850% |
| 2 candidate → baseline | 1049.301693 | 1003.041927 | 4.4086% | 5567.043869 | 4717.795352 | 15.2549% |
| 3 baseline → candidate | 895.339644 | 936.259444 | -4.5703% | 4579.475034 | 5323.815344 | -16.2538% |
| 4 candidate → baseline | 949.275575 | 969.880593 | -2.1706% | 5310.378223 | 5257.573947 | 0.9944% |
| 5 baseline → candidate | 940.214282 | 954.539207 | -1.5236% | 5343.176688 | 5333.563566 | 0.1799% |
| 6 candidate → baseline | 967.335548 | 983.151258 | -1.6350% | 5408.901725 | 5523.861272 | -2.1254% |

Only 2/6 pairs reduce wall time, below the required 5/6. Median paired wall reduction is -1.5793% (a regression); median paired aggregate CPU reduction is 0.5871%. The six-pair criterion fails. Withdraw the Private139 snapshot candidate rather than applying a change without stable measured benefit. The two favorable screening pairs do not establish a lasting gain. Host variation remains substantial, and these measurements do not isolate the contribution of CPU frequency, cache contention, synchronization or memo-maintenance overhead. A high count of reused entries is not sufficient evidence of a net runtime benefit.

All twelve formal runs qualify exactly at 16676112 GPU cycles against model SHA 57476589c2cc813de666d5f1b7f669932b81bcabefcd8868f227a51bce7d7f10. All sixteen owners retain the same 398 PMU fields and last cycles; image, shader/PTX statistics, ICNT stream/content digests and final resource retirement agree. Full shadow qualifies 185146923 preparation-order comparisons. These are functional/model qualifications, not performance acceptance. Full ICNT byte traces, whole-simulator sanitizer/TSan, Shared352 and Perfect-memory optimization remain excluded.

Archives in this directory:

- `rtcore_preparation_reuse_results_20261006.json`: six-pair results, model qualification, helper tests, counters, source audit, recovery record and final restoration evidence.
- `rtcore_preparation_reuse_candidate_20261006.patch`: rejected Private139-only v3, including the production helper and its focused test.
- `rtcore_preparation_reuse_combined_candidate_20261006.patch`: earlier combined v2, including the Address memo withdrawn before formal timing. No standalone Address performance claim is made.

Rollback removes all live snapshot hooks, the new helper and live helper test, and restores the baseline library SHA 45c9ae4ccebec70ea2291455ba23d2a30696453c03da2d69d4dbe8cc0d8f72f8. Verify all 478 frozen baseline files exactly and rebuild the restored source once to ensure generated build dependencies no longer require the removed header. The candidate's measurement snapshot remains in raw evidence; no production default or simulation semantics changed. Current RTcore design/common authority is untouched. The inherited compact-control validator still fails on a historical missing `offset`; append-only new offsets and current checkpoint hashes are checked separately.

This closes the bounded preparation-reuse experiment. It does not prove that replay advance, RTcore or the whole Simulator has no remaining host optimization opportunities. Further work needs a distinct measured hotspot and a stable comparison setup rather than another repetition of this rejected candidate.
