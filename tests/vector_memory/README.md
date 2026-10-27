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
helper: 52 type/vector/destination-width combinations, addresses above 4GiB,
load/store byte counts, element values, signed widening, and memory canaries.
No full Simulator process is instrumented by these component adapters.

End-to-end Context-return and special image/texture checks are recorded in the
Graphics workspace at output/current/implementation/audits/sm-vector-memory-20261027.
SM_VECTOR_MEMORY is observation-only under the existing SM_LOCAL_AUDIT switch;
it allows executed lane ranges to be compared with actual LSU masks. It does
not change hardware fields, instructions, arbitration or timing decisions.
