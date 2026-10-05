# Actual ordinary LSU regression

Build current release Simulator, then from the Graphics workspace run:

```sh
python3 vulkan-sim/tests/ordinary_lsu/run.py --output-dir /absolute/path/new-output
```

Requires the installed CUDA 11.8 toolkit and g++-11. The driver retains the host
binary, configs, commands, complete logs and source/library/input/output hashes.
Existing output directories are rejected so failures are never overwritten.
All simulation children receive CPU affinity 0–15 before CUDA registration.

Three ordinary CUDA kernels each use eight CTAs/two warps per CTA, global
scattered loads, volatile same-thread store/load/repeated-write sequences and
lane-varying constant loads. Both output and scratch are copied back after real
DeviceSynchronize and checked against host integer expectations; an independent
Python hash covers every checked word. A deliberately wrong expectation must
fail even though the kernel completes. No RT instruction or synthetic RT packet
is injected.

The twelve positive runs cover both existing storage profiles, ideal versus
real instruction/constant cache paths, common RT/LSU return gate off/on, and
test observation off/on. The same-direction four-bank frontend and other
resources use the existing confirmed candidate configuration. Cache internal
policy, buffering and bandwidth are not changed. The SM75_RTX2060 experiment
config changes only the instruction/constant ideality setting and disables the
one-kernel process exit so all three host oracles can actually run.

`VULKAN_SIM_STANDALONE_CUDA_MEMORY=1` selects the **existing** functional backing;
simulated CUDA addresses must not fall through to the Vulkan host-pointer
fallback. `CUOBJDUMP_SIM_FILE=jj` is the existing modern PTX loader setup.
`runtime_env.json` freezes the calibrated candidate's two profile gate sets,
not a new production default. Complete backend/PMU guards remain active.

`VULKAN_SIM_TEST_ORDINARY_LSU_ORDER=1` is a default-off O-only event probe. It reads
existing objects at actual L1 accepts, response FIFO accepts, normal L1/bypass
writeback and store ACKs. It stores no payload, owns no credit and reruns no
selector. Exact ordered events/cycles must agree across the common-return gate;
output and cycles must also agree with this observation disabled. Cache-hit
loads finish at the existing Cache point, not through invented replies.

No RT request means the normal RT final-inventory reporter was never registered.
The suite checks actual ordinary CTA completion, store ACK/response identities
and synchronized semantic results, rather than fabricating RT inventories.
This is ordinary-LSU-only coverage; mixed RT/LSU and full S00–S11/PMU acceptance
remain separate. The fixture does not qualify Cache physical data forwarding.
