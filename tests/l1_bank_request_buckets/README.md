# L1 bank buckets (software scheduling candidate)

Run `sh tests/l1_bank_request_buckets/run.sh` from the repository root.
The standalone test uses ASan, UBSan and checked STL iterators. It covers
bank head-of-line bypass, rejection/retry, FIFO order within each bank,
instruction reuse, origin/mask preservation, and randomized response order.
It tests the scheduling component, not a full Cache/LSU execution.

Set `VULKAN_SIM_LSU_L1_BANK_BUCKETS=1` before starting the Simulator to select
the default-off ordinary LSU candidate. Other runs retain the original issue
order. Atomic operations and zero-latency L1 configurations retain the original
path. The candidate uses the existing `set_bank()` mapping and L1 latency queues.
It changes neither storage capacity nor completion accounting. There is no
new hardware-cost model: buckets are software indexes into the current warp
instruction's pending accesses. Pending accesses must not be modified by another
scheduler while these indexes are live.

The native `mem_fetch` instruction, active/byte/sector masks and existing reply
path preserve request attribution; a bucket number is not a return tag. The
LSU's pending-register counts and store ACK counts remain the completion owner.

This is not the shared LSU/RT bank arbiter or the proposed masked 128B return
interface. Those remain separate integration work. The original `set_bank()` passes a byte count to a log2 bit-offset argument.
The candidate now uses the already computed logarithm; gate-off runs retain the
original mapping for differential comparison. Run
`sh tests/l1_bank_request_buckets/run_mapping.sh` to link the real Cache mapping
and verify both modes, high addresses, byte offsets, and four-bank issue across
separate cache lines. The runner requires CUDA headers (CUDA_INSTALL_PATH,
otherwise /usr/local/cuda-11.8).

The first successful candidate admission emits one `LSU_L1_BANK_BUCKETS` record
so workload tests can establish that the path was exercised. This is observation
metadata, not a PMU or extra functional resource.
