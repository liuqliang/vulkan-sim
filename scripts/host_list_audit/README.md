# Private139 temporary-list diagnostics

This is benchmark-only instrumentation, **not an optimization or a production
feature gate**. `instrument.py CHECKOUT` injects five probes into a separate
clean copy of `vulkan_ray_tracing.cc` and copies `audit.h` next to it. The
working tree's simulator sources are not rewritten. Use the normal release
build in that copy. Injection is intentionally fail-fast on an incompatible
source structure. Review the emitted diff before running.

Modes (environment read once per process):

- `VULKAN_SIM_HOST_LIST_AUDIT=counts`: exact, every-invocation observations.
- `VULKAN_SIM_HOST_LIST_AUDIT=timing`: disjoint CPU-time samples, no content
  comparisons; one phase per 67 simulated cycles.
- Unset or `off`: diagnostic hooks perform no observations or clock reads.
- `VULKAN_SIM_HOST_LIST_AUDIT_OUTPUT=/absolute/path/list-audit.json`: report
  written at the existing simulator statistics-report point; normal process
  exit also writes it. The kernel limit uses _Exit, so a destructor alone is
  insufficient. Repeated reports do not mutate the counters.
- `VULKAN_SIM_HOST_LIST_AUDIT_OFFSET=0`: shift sample positions; use several
  offsets to check sensitivity (qualification used 0, 17, 39).

Run `python3 check_probe.py` to verify the diagnostic classification itself.

## Exact counters

The five lists are `writes`, `frontiers`, `pauses`, `returned_targets`, and
`waiting`. The return list is **not sorted**. Each SM has separate history.
Records include operation identity, generation, age, and the comparator's
applicable priority fields and RR position, without reading structure padding.
Member comparison ignores input order; `same_inputs` additionally requires
unchanged keys **and input order**, because equal-key sort behavior matters.
`same_order` compares actual post-sort identity sequences (traversal order for
returned targets), not priority values. Nonempty calls and adjacent same-SM
cycles are the denominators; gaps reset reuse eligibility. Empty cycles are
counted separately and are not evidence of reusable expensive sorts.

`grants` count SRAM read/write issues, except for `returned_targets`, where
accepted execution results are counted. They do not count a new operation-slot
reservation or complete traversal. `same_inputs_no_grant` describes repeated
unchanged inputs with no successful issue; resource checks can still be
necessary during these cycles. A stable run includes its first nonempty cycle.

## Timers and allocator accounting

Collection, priority setup, sorting, allocation, and freeing are timed on
different cycle residues. Collection **includes** allocation. Never add both
collection and allocation estimates. Allocation observes actual `reserve` or
capacity-growing `push_back` calls; freeing swaps into a local ordinary vector
and destroys it at the same lifetime boundary. The production vector's element
type, standard allocator, fill order, comparator and capacity behavior are
retained. Comparator construction/copying belongs to the sorting bracket.
Allocation/free counts are exact; the number of allocated bytes is cumulative
requested capacity, not peak memory or allocator metadata.

`CLOCK_THREAD_CPUTIME_ID` excludes descheduling but does not remove contention
inside the CPU. Short brackets may approach timer overhead. Report raw samples
and the measured empty clock-pair floor, treat scaled/corrected values as
approximate, and do not claim a speedup from these diagnostic runs. Registry
lookup and the content-comparison work are outside the phase timers; timing
mode still has diagnostic bookkeeping. A profiler-off, uninstrumented old/new
experiment is required after an actual optimization.

## Qualification

2026-09-22 source: clean `2629d97d`, same simulator sources as fixed-CPU S7
`0fe3923b`; unrelated uncommitted reciprocal edits excluded. Scene 1, shader
18, 32×16, two samples, one SM, Context480 + Private139, B4, event index on.
The bank nomination policy is `fewest_remaining`; these temporary write/exec
lists use their existing `inherit` policy (queue/reservation age). Thus this
experiment does **not** establish the frequency of changing fewest-remaining
keys at those two downstream lists.

Before running, sample CPU/SMT load, pin all actual simulation threads to the
same selected CPU, verify affinity and the loaded library, and enforce the
34-CPU aggregate limit. Reuse the existing affinity guard for all variants.
Use separate run directories, retain logs, environment, library hashes,
per-thread affinity observations, event streams, image hash and diagnostic
JSON. Compare uninstrumented, hooks-disabled, counts and timing runs for exact
simulated cycles, selected event order and image output.
