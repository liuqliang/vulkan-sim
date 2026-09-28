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
interface. Those remain separate integration work. The current `set_bank()`
passes `l1_banks_byte_interleaving` to a hash argument named `m_line_sz_log2`;
the separately computed logarithm is not used there. With linear hashing and
the default value 32, that means shifting by 32 rather than 5. The candidate
deliberately preserves that baseline behavior; verify/fix mapping separately
before claiming realistic four-sector bank distribution or throughput.
