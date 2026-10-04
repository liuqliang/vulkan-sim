# Boundary evidence owner isolation

`python3 tests/rtcore_owner_evidence/run.py --helgrind` extracts the actual
`rtcore_emit_boundary_candidate_evidence` function from the production source,
then compiles it with the real owner-sharded container and small thread/record
stubs. Output is suppressed; the resolved context is observed for assertions.

The probe checks a matching resident identity and a missing-UID fallback, then
runs owner 1 evidence lookup while owner 0 inserts and erases records. Helgrind
must report no errors. Without `--helgrind`, it checks only functional assertions;
that mode is not a race-detector qualification.

For a negative control, pass `--source /path/to/pre-fix-vulkan_ray_tracing.cc`.
The pre-fix all-owner lookup reports a read/write race under Helgrind. The test
has a 60-second execution bound and uses temporary build files. It does not
qualify every Simulator container or replace full-scene regression.

The separate `erase_probe.cc` checks key erase while another owner inserts and
retires entries. Compile with `-pthread -I src/abstract_hardware_model` and run
under Helgrind. The `old` argument deliberately invokes the successor-producing
iterator overload and is a negative control; the default uses key erase and
checks final size/empty state. Worker call sites must not compute a global
successor merely to discard it.
