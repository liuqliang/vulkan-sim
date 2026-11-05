# SM data at timed memory acceptance

Run `python3 tests/timed_memory/test.py` and
`python3 tests/vector_memory/functional.py` (ASan/UBSan).
Run `python3 tests/vector_memory/end_to_end.py --output /absolute/new/path`
for full CUDA SM/LSU execution, data and mask oracles, and negative controls.

The helper test covers split-sector vector snapshots, out-of-order sector
acceptance, duplicate accept protection, disjoint lane addresses and saved
store values. The frame test extracts the production register-writer method,
checks delivery to a caller while a callee is current, and requires fail-closed
behavior for a retired destination frame. The functional suite executes the
actual ld_exec/st_impl bodies in immediate and timed modes: 104 scalar/vector,
64-bit-address and signed-widening cases.

Global LD/LDU/ST in the existing shared-L1 ingress profile now retain dynamic
addresses and data/destinations until actual request acceptance. The snapshot
is Simulator M state attached to existing instruction/sector requests, not a
new hardware buffer or additional latency. Local and Shared execution remains
on its existing path; atomics, texture and image opcodes are not migrated by
this correction. L1-bypass requests bind at downstream request injection.

Context publication keeps identity/admission registration at the original
issue point. Only the V-only backing comparison is delayed until the existing
publication memory fence has completed, immediately before TraceRay submission.
No expected-value image is used to populate functional memory.

The failing Vulkan fixture and corrected output oracles are recorded in the
Graphics workspace under
`output/current/implementation/audits/ispass-sm-memory-fix-20261105/`.
