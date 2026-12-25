# Custom compute C++ reference backend

The opt-in Simulator renderer uses the RT-Compute sources tracked by Graphics
in `code/rtl/rt-compute/`. Its selected arithmetic uses two-cycle ADD/SUB, two-cycle rounded
MUL and three-cycle FMA. Triangle receives its exact product after one cycle.
The normal model builder checks the release manifest and compares the C++
engine with that release's cycle trace. The Graphics snapshot is `3dbbb0907`. The earlier
`2c08c7a84` and `a0b9f1a` manifests remain accepted for historical runs. Runtime selection is **off by
default** and requires the complete backend and Parent32.

Run the examples from the Vulkan-Sim repository root. In a Graphics checkout,
set `GRAPHICS_ROOT` as shown below. For a standalone checkout, set it to the
absolute path of the corresponding Graphics revision.

```sh
export GRAPHICS_ROOT="${GRAPHICS_ROOT:-$(git rev-parse --show-superproject-working-tree)}"
test -d "$GRAPHICS_ROOT/code/rtl/rt-compute" || exit 1
python3 tests/rtcore_custom_compute/run.py \
  --dependency "$GRAPHICS_ROOT/code/rtl/rt-compute" \
  --output /tmp/custom-cpp-check --sanitize
```

The script generates C++ with Verilator and builds the callable `engine` API.
One `step()` samples pre-edge ready/valid and advances one cycle. This retains
the multicycle FSMs, two internal frames, shared arithmetic issue arbitration,
branch-dependent execution and response holding. It does not replace them with
a fixed latency or full-throughput pipeline. Generated code stays in the output
directory. Host execution is limited to four CPUs, builds to two jobs.

The adapter's component packet is a transport view, not a persistent queue
allocation. The shared 288-bit ray is the existing Private
O96/D96/inverse96 image; no 72-bit companion is stored. Tags are local matching fields, not request generations.
Cycle indices, test labels, software contexts and generated C++ memory usage
are M/V information, not hardware bit costs.

Coverage includes the pinned 2,002 numeric inputs, O/D/raw-inverse reconstruction
on successful preparations, all three concurrent streams with/without response
stalls, exact relative launch/return cycles for 771 frozen responses, reset and
reuse, plus four independent host workers. RAW wiring checks distinguish forward
translation from the old inverse translation and exclude Triangle Parent32 from
vertex operands. Pinned vectors are regression evidence, not a proof over all
floating-point encodings. Cycle comparison is against the independently recorded
Icarus trace; numerical frozen expectations come from the component corpus.

ASan/UBSan instrument both the adapter and generated model. LeakSanitizer retains
all checks except the named Verilator 5.050 `Verilated::catName` thread-local
scratch buffer: it has no destructor on host thread exit. The exclusion is in
`lsan.supp` and reported explicitly; it does not suppress model state leaks.

The actual runtime now connects Initialize/Enter/Return to the same Instance
queue, compute and post; Node uses its concurrent six-box scheduler; Triangle
prepares compensated projection locally within the timed FSM. Procedural remains descriptor processing.
A component pass alone is not render acceptance; the separate real-render suite
is in Graphics `Experiments/RTL-Validation/compute-shared-fsm-integration-20261111/`.

## Private preparation lifetime and Instance driver

```sh
python3 tests/rtcore_custom_compute/run_private.py --output /tmp/custom-private-check
python3 tests/rtcore_custom_compute/run_instance.py \
  --models /tmp/custom-cpp-check --output /tmp/custom-instance-check
```

The Private test uses the existing array, four-bank timing model and Instance
post holder. It covers all 256 rows, atomic O/D/inverse publication, bank refusal,
early/duplicate ACK, stale software owner rejection, tMax preservation, ray
invalidation, release/reuse and staged-copy independence. O0/O3 with ASan/UBSan
must agree. O/D/inverse travels with the single Private write holder; its valid
bit changes at SRAM completion before the existing RC ACK. The ordinary array
leaves the candidate disabled. The post subtest seeds a completed entry; it is
not an Initialize/Return integration test.

The Instance test uses the actual eight-slot target queue, RequestControl owner
allocator, Instance timing driver, single compute position and single local post.
`config.custom_compute` is an explicit M selector (default zero). A pure evaluator
runs an isolated Custom FSM to first response, returns its actual latency, and
leaves GPU scheduling to the driver. This event-model evaluation is valid for the
confirmed single system compute position: no second request can enter it before
the first output transfers to post. It is **not** a model for Node's concurrent
three work entries. The component is a multicycle FSM; latency is measured per
input, not replaced by a fixed delay or II=1 pipeline. Culled Instance work uses
one descriptor-decision cycle and does not generate new preparation.

The test checks Q(O-b) wiring, original SFU inverse preservation, fixed-root
projection, two queued owners, repeated result refusal, compute output held by a
full post, final payload capture, next-cycle reuse and complete local inventory
drain. Cycle-service and backend event-index off/shadow/on modes must agree.
Legacy numerical validation still applies to the legacy entry point; the Custom
semantic projection does not compare its raw inverse with host `1/D` or redo the
transform. Its finite geometry, descriptor, binding and extent checks remain V.

| Information | H carrier | M/V/O distinction |
| --- | --- | --- |
| Persistent preparation | None beyond existing O/D/inverse | Prior 256 x 72-bit companion removed |
| Preparation validity | One Control bit per request | Private-array and RequestControl views model the same bit, not two hardware tables |
| Consumer preparation | Local AABB/Triangle FSM registers only | Occupies existing compute resources and actual cycles |
| Raw inverse | Existing Private ray's 96 bits | No host-canonicalized reciprocal and no extra persistent inverse |
| Completion cycle / evaluator / tags used by tests | No extra H storage | Host scheduling, model implementation and validation |

## Build and enable the renderer

Build unsanitized component models with `run.py` (omit `--sanitize`), then pass
`RTCORE_CUSTOM_MODELS=/absolute/model/output` to the ordinary Simulator build.
The optional make fragment links the pinned generated models and the Verilator
runtime. The build-config dependency invalidates objects when the model directory
or enable state changes. A build without models rejects Custom selection instead
of silently running legacy arithmetic. Runtime `VULKAN_SIM_RTCORE_CUSTOM_COMPUTE=1`
selects the candidate; unset/zero preserves the prior path in the same binary.

```sh
python3 tests/rtcore_custom_compute/run_consumers.py \
  --models /tmp/custom-cpp-check --output /tmp/custom-consumers \
  --graphics "$GRAPHICS_ROOT"
```

The optional `--graphics` checks the RTL six-box wrapper against the C++
schedule. With two-cycle ADD/SUB and MUL and three-cycle FMA, three six-box
works enter on cycles 0/1/2 and complete on cycles 187/198/207.
This includes the shared decoder, AABB FSM and sorter. Route/post scheduling
follows. Triangle and Instance single-owner
execution runs a pure FSM evaluator to measure input-dependent latency, then
retains ownership until the modeled result transfer. Node is stepped each cycle
because its three shared entries contend for arithmetic. None is replaced by a
full-throughput pipeline.

Initialize and Return fetch only the first two Context-B sectors. Initialize
never reads uninitialized Private state. Return waits for both those sectors and
its timed Private operands; it consumes no shared Complex execution/result slot.
Both execute prepare-only and commit the prepared state alongside ray data.
The two-domain driver test measures 14 compute cycles for prepare-only and
27 for a complete Instance Enter on its finite inputs.
The Private service remains four-bank; no companion bytes or extra memory
transactions are added. Node/AABB prepares an envelope for each box invocation;
Triangle prepares its projection for each operation. The additional preparation
is charged through the actual FSM. Instance uses fixed012 FMA and only returns
O/D/raw inverse. Procedural and serialized Context/Private layouts are unchanged.

New ray writes authorize all O/D/inverse fields even when some bits equal old
values. Ordinary tMax updates preserve preparation. The Custom inverse sideband
masks zero/subnormal directions to zero; normal axes use the pinned SFU output.
The separate reciprocal consistency helper is V-only, not another hardware SFU.
Request identities/generations in tests and functional projections remain V;
no hardware identity table is added.

Actual rendering tests cover Triangle, recursive Procedural, multi-lane/multi-SM
execution, BLAS Return, PMU and event-mode invariance, plus Custom-off regression.
Their summaries separately retain pixels, semantic boundary streams, timed
memory/commit traces and final inventory. This is candidate Simulator acceptance,
not RTL top-level or physical timing acceptance.

## Simplified functional policy (default off)

`VULKAN_SIM_RTCORE_NUMERIC_BACKEND=simplified` with the existing
`VULKAN_SIM_RTCORE_CUSTOM_COMPUTE=1` selects direct C++ functional results:

- native FP32 arithmetic and reciprocal;
- ordinary closed-interval AABB slab, without envelopes, outward rounding or
  exceptional-axis bypass; zero directions have geometric handling, and
  overflow/tiny-direction endpoint arithmetic has a scalar double slow path;
- Triangle compensated projection, integer product edge signs, selected FP32
  edges and barycentric t; determinant reciprocal uses native division;
- fixed012 FMA Instance transform and prepared O/D/inverse publication.

The empty/unset selector or `rtl` keeps the original functional backend. Unknown
values are rejected, and production configuration rejects `simplified` without
Custom compute. No storage or SM/continuation ABI changes are made.

**With the default timing selector, this integration retains RTL timing.**
`evaluate_simplified` is independently callable without Verilator, but the current
`engine` still advances its original RTL model to determine acceptance,
contention, response availability and holding. It computes the simplified result
once on acceptance and substitutes it at that response boundary. Two software
projections correspond to the two existing component frames, not extra hardware
credits; internal routing tokens distinguish even duplicate external tags.
Reset cancels the projections together with the timing engine.

Per-packet timing equality is tested with identical inputs. Free-running rendered
paths may change because ordinary slab and native reciprocals change geometry
results. Timing on paths where RTL and C produce different statuses remains that
of the RTL reference calculation; this is an explicit transitional abstraction,
not an independently calibrated C timing model or an RTL numerical equivalence
claim. The RTL still performs arithmetic internally, so no host speedup is claimed.

```sh
python3 tests/rtcore_custom_compute/run_simplified.py \
  --output /tmp/simplified-numeric-check
python3 tests/rtcore_custom_compute/run_simplified.py \
  --models "${CUSTOM_MODELS:?set to a fresh unsanitized run.py output}" \
  --output /tmp/simplified-consumer-check
```

The first command requires no RTL library. The second runs bounded response
stalls, duplicate tags, reset/reuse, all three components, the existing
Node/Triangle and Instance driver fixtures in event off/shadow/on modes, and the
unchanged RTL backend's frozen corpus. ASan/UBSan cover the new compiled C++;
prebuilt models retain their original instrumentation. Neither command starts
renderer batches, calibration, synthesis or performance measurements.


## AABB/Triangle full-pipeline timing candidate

Set `VULKAN_SIM_RTCORE_COMPUTE_TIMING=pipeline` together with the simplified
numeric backend to bypass Verilator construction and evaluation for AABB and
Triangle. Instance retains its existing RTL FSM and simplified functional result.
Empty/unset/`rtl` timing selection preserves the prior implementation.

Both positive integer cycle parameters must be supplied explicitly:
`VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY` and
`VULKAN_SIM_RTCORE_TRIANGLE_PIPELINE_LATENCY`. There are no calibrated defaults;
accepted range 1..4095 is the current evaluator's diagnostic bound, not a hardware
limit. Unknown selectors, missing/invalid values and pipeline+RTL-numeric mixing
are rejected. Historical spatial RTL measurements are not adopted as defaults.

The candidate has II=1, L in-flight stages and ordered responses. Acceptance at
cycle c produces a response at c+L without stalls. AABB keeps globally stalled
stages with an O(1) rotating software index. Triangle uses stage-elastic movement:
a stage can advance when empty or its successor accepts it. Output backpressure
holds the result stable while upstream bubbles can still accept reserved inputs.
There is no extra input/output queue. Full handoff and admission can occur on the
same edge. Hit, miss and invalid responses use the same stage count; reset clears
all stages.

Triangle's outer driver now uses one physical unit with L in-flight owners.
Its static bound is **1..64**, narrower than the component-only 1..4095 bound;
invalid integration values are rejected. A free credit is reserved before a
Private read. Live owners plus reserved credits cannot exceed L. The original
single outstanding Private reservation per physical unit remains. Results leave
in actual issue order, independently of array slot reuse or input arbitration.
Compute credit returns at handoff to the existing single post. Post remains
occupied through actual Private/Memory payload capture, with its original
next-cycle reuse rule. This supports multiple concurrent calculations; Private
supply and the single post still constrain sustained system throughput.

This is a new architectural timing candidate, not an acceleration preserving
FSM cycle counts. Node retains its three work entries, decoder and sorter.
Defaults and Instance FSM stay unchanged. Existing single-holder PMU attribution
is not qualified for the multi-owner path. Internal stage allocation, PPA,
physical clock closure and full-render integration remain unqualified; the
performance calibration remains paused.

The real primitive driver test admits 12 distinct owners with latency 7. It
checks a seven-request II=1 prefix, pipeline fill and slot reuse, delayed Private
returns with reservation cancellation/retry, ordered post handoff, prolonged
backpressure, out-of-order Memory fragment capture, Private capture, wrong-owner
and duplicate rejection, and complete resource drain. A separately stepped
stage-register model checks accepted inputs and returned tags cycle by cycle.
The test runs with backend events off/shadow/on and compares logs exactly.

`run_simplified.py` also checks a separately expressed advancement-time reference
against lengths 1/2/7/23/38, backpressure, bubbles, sustained II=1, duplicate tags,
full reset/reuse, plus the actual engine selector. The standalone pipeline test
links no Verilator. Consumer integration uses explicit synthetic latencies 3/7;
these are test settings, not hardware calibration. The original RTL regressions
and both retained-FSM functional modes remain in the same bounded suite.

## Fixed owner and event-timing regressions

The owner/capture regression is part of the existing `run_simplified.py --models`
entry. Both direct and delayed-Private supply run 12 owners through seven compute
positions and one reused post. At each live post, independently corrupt SM,
request identity, generation, resident warp, Private slot, lane and operation
sequence. Both payload lookup and capture must reject all seven changes without
mutating pending bits, stored bytes or capture counters. The correct owner must
still read/capture successfully. After each post reuse, replay the previously
completed owner's response against the **new live result**. Nonzero lanes and
Private slots, delayed/out-of-order fragments, duplicate capture and final drain
are checked. Off/shadow/on logs now include issue, handoff and capture cycles and
must match exactly. These bindings and checks are Simulator validation metadata;
no new hardware fields or resources are introduced.

```sh
python3 tests/rtcore_custom_compute/run_simplified.py \
  --models "${CUSTOM_MODELS:?set to a fresh unsanitized run.py output}" \
  --output /tmp/owner-unit-new
# Optional fault injection: remove each predicate in an isolated source copy.
python3 tests/rtcore_custom_compute/run_owner_mutations.py \
  --unit-results /tmp/owner-unit-new --output /tmp/owner-mutations-new
```

Full-runtime integration is a separate bounded regression, explicitly invoked:

```sh
python3 tests/rtcore_custom_compute/render_regression/run.py \
  --graphics "$GRAPHICS_ROOT" \
  --cross-assets "${CROSS_ASSETS:?set to the prepared scene-33 fixture}" \
  --output /tmp/owner-render-new
```

`--simulator` defaults to this checkout; it must already have a built library
with Custom compute models. The Graphics launcher/probe, Mesa, Embree and renderer
are existing dependencies. `--cross-assets` must name the prepared scene-33
Triangle/Procedural mixed fixture (including its compiled shaders); missing
assets fail rather than silently falling back. The commands are checked into
`render_regression/*-command.json`, independent of dated audit scripts. Output
must be a fresh directory. Execution uses at most four allowed host CPUs.

The render matrix is scene0/shader5 at 8x8 and scene33/shader17 at 8x1, one sample,
with FSM-off/FSM-on/pipeline-off/pipeline-on for **eight fresh renders**. Pipeline
latencies 3/7 are explicit functional-test settings, not calibrated defaults.
Compare pixels and Shader boundary sequences against FSM, with an independent
alternating-color oracle for the mixed case. Check actual multi-owner overlap,
post backpressure, all result inventories and final resource conservation.

For each timing model, compare the ordered Node/Triangle/Memory/commit/release
stream with events off/on, preserving every recorded cycle and cross-marker
ordering. Software warp UIDs alone are bijectively renamed, retaining their
identity relationships. A missing stream, changed cycle, reordered event,
wrong owner or duplicate event fails. Comparator positive/negative tests run
also in `run_simplified.py` without models, or independently via:

```sh
python3 -m unittest discover \
  -s tests/rtcore_custom_compute/render_regression -p 'test_*.py'
```

The legacy Graphics probe still reports two obsolete owner-retirement marker
errors. The render verifier permits only those specifically named errors after
independently proving real admission, terminal lane release, warp retirement and
functional inventory conservation; other errors fail. This does not suppress
renderer crashes/timeouts or replace missing resource evidence.

Custom whole-owner skipping remains disabled. Event-on exercises the component
indexes and this guard, not a restored skip implementation. No production code,
defaults, calibrated parameters or RTcore architecture authority change. These
are explicit regression commands, not a claim that CI runs them automatically.
Full renders cover bounded scenes; the directed driver provides seven-position
full-capacity and nonzero Private-capture coverage.
