# Ordinary vector memory regression

Run `python3 tests/vector_memory/test.py` and
`python3 tests/vector_memory/functional.py` from the Simulator repository.
Both compile extracted production code with ASan/UBSan and small configuration,
operand and memory adapters. They do not substitute a test coalescer or Local
mapping implementation. Expected coverage is constructed byte by byte.

The timing test checks width derivation for LD/LDU/ST, unchanged special-op
widths, 5,040 global coalescer cases (three architecture modes, one/two warp
parts, read/write, sparse lanes, aligned and boundary-stress addresses), 32
Local mapper/coalescer cases and 16 Shared bank cases. Boundary-stress addresses
are coalescer robustness tests, not a claim that every misaligned PTX access is
legal. Legacy V3 functional coverage does not add a new ISA contract.

`--revision <git revision>` extracts the old production code. Revision 945d26ec
fails these checks, demonstrating the width/mask/Shared-word defects.
`--output <path>` retains compact results and extracted-code hashes.

The functional test executes the actual ld_exec/st_impl cores and sign-extension
helper: 104 immediate/timed type/vector/destination-width combinations, addresses above 4GiB,
load/store byte counts, element values, signed widening, and memory canaries.
No full Simulator process is instrumented by these component adapters.

End-to-end Context-return and special image/texture checks are recorded in the
Graphics workspace at output/current/implementation/audits/sm-vector-memory-20261027.
SM_VECTOR_MEMORY is observation-only under the existing SM_LOCAL_AUDIT switch;
it allows executed lane ranges to be compared with actual LSU masks. It does
not change hardware fields, instructions, arbitration or timing decisions.

## Full SM/LSU end-to-end qualification

Run `python3 tests/vector_memory/end_to_end.py --output /absolute/new/path`.
Requires CUDA 11.8, g++-11 and the current release Simulator library. The runner
uses the existing ordinary-CUDA functional backing and SRAM profile, retains
real instruction/constant cache timing, and pins each child to eight available
CPUs. It rejects existing output directories. No production injection hook or
functional adapter is used, and no ALU/predicate timing parameters are changed.

The CUDA kernel contains explicit ordinary `ld/st.*.v4.u32` PTX so the compiler
cannot silently scalarize the tested operations. Eight cases cover scattered
Global loads/stores, Local vector stores/loads with surrounding canaries, Shared
stride 1/8 and broadcast, two warps per CTA, five CTAs and 257 useful threads,
and sparse output predicates. All Shared participants reach the CTA barrier;
the last partial CTA's unwritten input values are deliberately zero.

Every output and untouched word is checked on the host after DeviceSynchronize;
a separately computed Python hash must agree. Dynamic vector logs are compared
with actual Global masks and Local 4B-word interleaving; Shared lane addresses
predict 50 four-service, 50 thirty-two-service and 20 broadcast instructions,
then actual PTX line bank statistics must total 1,820 services / 120 instructions.
The observed and unobserved runs must have identical output, eight cycle totals
and ordered LSU handshake events. Each accepted write needs its real ACK; each
accepted read needs hit completion or writeback, and all 40 CTAs must complete.
A wrong host expectation and a deliberately damaged vector mask are rejected.

This qualifies actual ordinary CUDA shader execution through production SM/LSU,
not a new Vulkan compiler lowering or an RT workload. No RT request occurs, so
RT inventory is not registered and is not fabricated. The preceding real render
suite remains the Context-return integration evidence. Logs, binary and compiled
PTX remain in the requested output directory; commit compact evidence/hashes
rather than the complete transient environment.
