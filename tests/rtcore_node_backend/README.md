# Candidate Node schedule, ring and actual recovery regression

`bash tests/rtcore_node_backend/run.sh` checks the raw/Numeric/backend/result
ownership at O0/O3 and ASan/UBSan. The ring test has an independent logical-vector
oracle: all six tops, both AS domains, all bounded old/prefix sizes and leaf/anchor
patterns, sticky lost and overflow, protected Return movement and retained entry
preservation. It runs 287280 cases per mode, not just a packing round trip.

The actual Vulkan runtime regression lives in the enclosing Graphics workspace:

```
python3 output/current/implementation/probes/rtcore_v05_leaf_split/run_recovery_final.py
python3 output/current/implementation/probes/rtcore_v05_leaf_split/verify_recovery_final.py
python3 output/current/implementation/probes/rtcore_v05_leaf_split/run_recovery_observer_off.py
python3 output/current/implementation/probes/rtcore_v05_leaf_split/verify_recovery_observer.py
```

Run from Graphics; runners refuse existing output directories. Keep the old
output or choose a fresh directory in the probe before reproducing. Eight runs
compare calibrated old-reference/candidate, SRAM/Shared, scene0/1, shader6 at
16x4 with actual Cache/LSU and real SM continuation. Two more runs disable the
memory-effect/Control-ring observer on the same final Simulator library.

This caught a Shared write-address bug: a no-pop recovery source can retain old
entries, so the router prepends its child before the existing ring top. The
writer formerly chose physical zero for every bootstrap source. It now uses
`offer.next_control.current_target_physical_index`; the ABI is unchanged.
The independent verifier reconstructs actual Shared/Private139 bytes in event
order and checks the accepted Control's SingleChild selection. Result kind does
not identify a write template: a recovery may retain an entry or publish a
larger delta. Do not assume every SingleChild performs exactly one 16B write.

`CONTROL_RING_COMPLETE` is O-only and follows the existing default-off
`VULKAN_SIM_RTCORE_TEST_MEMORY_EFFECTS` flag. It samples the accepted RC carrier,
without reselecting or reading a shadow Stack. Existing Control assertions
remain enabled. The new protocol-failure source location is V/O; it does not
add hardware fields, change normal scheduling or implement fault recovery.

These tests do not accept the entire backend, PMU V2 or RTL/DC. The full backend
integration guard remains until the complete actual-chain checklist passes.
