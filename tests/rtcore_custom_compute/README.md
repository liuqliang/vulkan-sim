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
