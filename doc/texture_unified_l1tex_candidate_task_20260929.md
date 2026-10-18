# Unified L1TEX Texture-path candidate task

Status: implementation candidate; default-off and reversible

Process mode: `heavy_l2_l3`

## Objective

Replace the legacy standalone Texture timing path with the ordinary sectorized
Load/Store cache and lower-memory path while preserving Texture address
generation and `TEXTURE_ACC_R` identity. Apply the controlled RTX 5060
calibration as fixed result-availability delays:

- L1 hit: hold the accepted Texture result for 48 cycles before the ordinary
  LSU writeback selection.
- L1 miss: hold the returned Texture result for 38 cycles before ordinary LSU
  writeback selection, covering both L2-hit and DRAM-return cases in this first
  candidate.

Enable the candidate only with
`VULKAN_SIM_TEXTURE_UNIFIED_L1TEX_CANDIDATE=1`. The legacy default remains
unchanged pending validation and architecture review.

## Cache-locality contract

The candidate preserves the effective addresses produced by the Texture
instruction implementation. Consequently, Texture data organization remains
part of the modeled hit rate:

- a linear Texture fetch and an ordinary load over the same effective address
  stream use the same 128-byte L1D line tags and 32-byte sector requests;
- CUDA arrays and 2D/3D Texture addressing may produce tiled or block-linear
  effective addresses, so their locality may differ from a linear buffer;
- a filtered sample may produce multiple effective texel accesses, and all of
  them remain visible to coalescing and cache lookup.

The legacy Texture path instead groups accesses by a full 128-byte Texture
line and expands a miss into a full-line request before L2 sector splitting.
That path can populate untouched sectors and changes both hit rate and lower
level traffic. The unified candidate removes this cache-policy artifact and
uses the same sector coalescer, L1D tags/data, MSHRs, ICNT injection, ROP/L2
entry delay, L2 and DRAM path as ordinary Load/Store traffic.

The current address providers are more specific than the general hardware
case. Standalone `tex1Dfetch` uses a linear allocation. The active Lavapipe
Vulkan Texture implementation records a row-major address,
`(y * width + x) * 4`, for each sampled texel. The Intel Vulkan path requires
Y0 tiled images and records the address selected by its image-layout helper.
The candidate does not reinterpret any of these addresses; it only changes
the cache and lower-memory machinery that receives them. A future block-linear
or filtered address generator will therefore change hit rate without another
cache-path change.

## Implementation slices

1. Add one default-off environment gate and fixed 48/38-cycle constants.
2. Under the gate, coalesce `tex_space` accesses with the ordinary sector
   coalescer while retaining `TEXTURE_ACC_R` and the Texture-generated
   effective addresses.
3. Route Texture requests through the L1D latency banks, cache tags/data and
   MSHRs. Route returned Texture fills to L1D.
4. Delay accepted L1D Texture hits by 48 cycles and returned Texture misses by
   38 cycles before the existing LSU writeback/register-completion path.
5. Route Texture requests through the same memory-subpartition ROP/L2 entry
   delay as ordinary requests. Keep the old Texture bypass when the gate is
   off.
6. Extend the directed delay-queue test and simulator probe so the gate-off
   path, the unified L1-hit differential, the unified L2-hit differential,
   cache ownership and result correctness are all observable.

## Acceptance checks

- Default-off simulator probe remains identical to the committed legacy
  baseline.
- Unified L1 runs report Texture accesses in L1D and no Texture accesses in
  L1T; the Texture result boundary contains the fixed 48-cycle delay. The
  probe reports any instruction/frontend residual separately from this value.
- Unified cold-L1/hot-L2 runs use sectorized `TEXTURE_ACC_R` requests and
  contain the fixed 38-cycle Texture return delay and report any remaining
  instruction/frontend residual separately.
- Global and Texture modes retain their expected functional results.
- The release build and the focused queue test pass.

## Limits

The 48/38 values are empirical RTX 5060 completion-boundary constants, not a
complete Blackwell pipeline decomposition. The first candidate does not model
filter-pipeline throughput, per-format conversion cost, anisotropic sampling,
or a separately measured DRAM-only Texture offset. Those remain explicit
follow-up work if workloads exercise them.

## Validation result

The implementation is complete behind the default-off gate. The release build
passes with CUDA 11.8 and GCC 13.3.0, and the focused elastic-delay test passes.
Re-running both legacy probes with the gate absent reproduces every committed
cycle and cache count:

- L1: global 5221 cycles, Texture 5206 cycles at delay 0 and 5243 cycles at
  the old 38-cycle L1T result delay;
- L2: global 5390 cycles, Texture 5374 cycles at delay 0 and 5412 cycles at
  the old 38-cycle L1T result delay.

With the unified candidate enabled:

| Probe | Global | Texture | End-to-end delta | Fixed Texture delay | Residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| steady L1 hit | 5221 | 5271 | +50 | 48 | +2 |
| L1 miss / L2 hit | 5390 | 5429 | +39 | 38 | +1 |

The residual is outside the shared cache/backend delay and comes from the
remaining Texture instruction/completion boundary of these two different
microkernels. The implementation deliberately keeps the requested fixed 48/38
values instead of hiding the residual with 46/37 compensation constants.

Cache-path evidence is direct. In both candidate probes, Texture has the same
L1D access/miss counts as global and L1T has zero accesses. In the L2 probe,
eight Texture measurements create eight `TEXTURE_ACC_R` L2 sector hits; the
legacy path created 32 sector hits for the same eight measurements because it
expanded every miss to a 128-byte line. Functional final values are unchanged
for each mode between gate-off and candidate runs.

Evidence:

- `texture_unified_l1tex_l1_validation_20260929.json`
- `texture_unified_l1tex_l2_validation_20260929.json`
