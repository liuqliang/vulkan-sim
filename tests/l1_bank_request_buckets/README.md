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

## Common LSU/RT ingress candidate

`VULKAN_SIM_SHARED_L1_BANK_INGRESS=1` selects a separate default-off candidate
and implies the corrected bank mapping. LSU and RT enqueue sector requests into
common software FIFOs, one per bank. Memory Unit exports at most four requests
per cycle without bank selection. Each bank services one FIFO head per cycle;
source identity routes completion and does not grant service priority. The old
source quotas are bypassed. Requests enter the configured bank pipeline no
earlier than the cycle after enqueue, and Cache refusal retains receiver ownership.
Pending software FIFO capacity is not modeled. Supported configuration is four
banks, positive L1 latency and sector-sized accesses. Native atomics retain their
mem_fetch behavior but have no directed integrated regression in this slice.

`run.sh` also tests this common receiver with mixed source/operation FIFO order,
head refusal, cross-bank progress, repeated same-cycle calls, next-cycle
visibility, and 100 randomized schedules under sanitizers. The integration emits
`SHARED_L1_BANK_FINAL` with source counts, service count, pending count and peak
per-SM service width; it validates drain and conservation. These are Simulator
observation/validation fields, not new hardware credits or PMU definitions.
The proposed common 128B masked response interface remains unimplemented.

### Homogeneous Cache wavefronts

A wavefront is the per-cycle set selected from service-ready bank heads. It
contains up to four reads OR four writes, never both. Memory-to-software-FIFO
exports may still mix types. If both types are present, alternate the type;
if only one is present, service it. Rotate on attempts even when all accesses
refuse, so one blocked type cannot starve the other. Preserve each bank's FIFO
order, independent sector acceptance/retry, and original completion ownership.
This is not a new atomic multi-sector Cache API. Tests check type uniformity
on attempts (including refusals), all-write four-bank width, and blocked-read
versus ready-write progress, as well as randomized FIFO drain.
