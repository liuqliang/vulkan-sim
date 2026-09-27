# RTCore foundation property experiment

This native experiment runs production allocator, TimingDriver and Result
Commit code over a bounded exhaustive domain. It covers every nonempty mask in
the low four lanes, every strict nonempty subset, capacity/stale-plan rejection,
quiescent release gates, and all ACK permutations with zero to two writes in
each publication domain.

Run from the Vulkan-Sim repository root:

```sh
tests/rtcore_foundation_properties/run.sh
```
