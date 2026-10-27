# Custom compute C++ reference backend

This is an opt-in component model for Simulator bring-up, not an enabled render
path. It consumes the fixed `rt-compute` dependency at `93e61cf`; the manifest
hash and individual files are checked before building. No RTL is edited and no
DC job is started. The ordinary Simulator build does not link this backend yet.

```sh
python3 tests/rtcore_custom_compute/run.py \
  --dependency /home/liuql/projects/graphics/rtl/deps/rt-compute \
  --output /tmp/custom-cpp-check --sanitize
```

The script generates C++ with Verilator and builds the callable `engine` API.
One `step()` samples pre-edge ready/valid and advances one cycle. This retains
the multicycle FSMs, two internal frames, shared arithmetic issue arbitration,
branch-dependent execution and response holding. It does not replace them with
a fixed latency or full-throughput pipeline. Generated code stays in the output
directory. Host execution is limited to four CPUs, builds to two jobs.

The adapter's component packet is a transport view, not a persistent queue
allocation. `compact_ray` is exactly nine bytes of H state; Private already owns
ray192 and inverse96. Tags are local matching fields, not request generations.
Cycle indices, test labels, software contexts and generated C++ memory usage
are M/V information, not hardware bit costs.

Coverage includes the pinned 1,868 numeric inputs, compact-state reconstruction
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

Runtime integration still needs the actual late-Private/prepared-state lifetime,
Instance Initialize/Enter/Return ownership, Node six-box scheduling, producer
handoff and end-to-end rendering. Fixture preparation in this test is outside
the measured streams; runtime preparation must instead consume the confirmed
Instance execution resource. A component pass is not Simulator acceptance.

## Private preparation lifetime and Instance driver

```sh
python3 tests/rtcore_custom_compute/run_private.py --output /tmp/custom-private-check
python3 tests/rtcore_custom_compute/run_instance.py \
  --models /tmp/custom-cpp-check --output /tmp/custom-instance-check
```

The Private test uses the existing array, four-bank timing model and Instance
post holder. It covers all 256 rows, paired ray/preparation writes, bank refusal,
early/duplicate ACK, stale software owner rejection, tMax preservation, ray
invalidation, release/reuse and staged-copy independence. O0/O3 with ASan/UBSan
must agree. Preparation travels with the single Private write holder; its valid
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
| Persistent preparation | 256 x 72-bit companion SRAM, same four Private banks | C++ `prepared_ray_v1` is exactly 9 B |
| Preparation validity | One Control bit per request | Private-array and RequestControl views model the same bit, not two hardware tables |
| Result preparation | 72 bits alongside the existing compute/post ray; 72 bits in the one Private write holder after handoff | Dead compute fields are cleared after post conversion; no new credit or queue |
| Raw inverse | Existing Private ray's 96 bits | No host-canonicalized reciprocal and no extra persistent inverse |
| Completion cycle / evaluator / tags used by tests | No extra H storage | Host scheduling, model implementation and validation |

The compiled renderer now carries optional preparation from Instance post through
Private write capture and completion, but does **not** select this Custom compute
route. Initialize/Return input migration, actual per-owner candidate setup,
mandatory paired ray write masks, late-Private consumer reads, and Node/Triangle
runtime consumers remain pending. No Custom rendered-scene acceptance or RTL/DC
claim follows from these component/driver tests.
