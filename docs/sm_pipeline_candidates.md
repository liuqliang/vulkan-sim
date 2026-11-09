# SM timing and SP partition candidates

Status: default-off Simulator review candidates, 2026-11-09. Actual default remains unchanged; no RT ABI or mandatory software instructionization selectors changed.

- `VULKAN_SIM_SM_FMA_MAPPING_CANDIDATE=1`: map typed FMA to MAD FP/DP timing and resource class instead of default ALU. Common experimental prerequisite.
- `VULKAN_SIM_SM_PIPELINE_TIMING_CANDIDATE=1`: nonstallable pipelined SIMD FU accept at t returns at t+latency; requires latency >= initiation >= 1. L=I completes at dispatch countdown end without an extra stage-zero tick. Writeback and scoreboard release remain at the original next-cycle stage. Existing result-bus reservation at latency is retained.
- `VULKAN_SIM_SM_SP_PARTITION_CANDIDATE=1`: when sub_core_model=1, one SP execution pipe and one OC_EX_SP slot per scheduler. Collector dispatch and all issue consumers use that slot and the existing scheduler identity. Invalid geometry rejects. Generic collector allocation remains shared; INT/DP/SFU/RT ownership is unchanged.

Timing and partition switches each imply FMA mapping. All flags unset/not 1 preserve the prior path. Use mapping-only as the 2x2 reference when measuring timing and partition separately. SP instances are warp execution pipes, not individual CUDA cores.

Existing instruction/port storage models hardware. Fixed SP-to-scheduler wiring is represented by C++ bool/index model metadata; no new physical state/tag or ABI field is claimed. Diagnostic UID/time/calendar monitors are separate audit overlays and not integrated here.

Evidence: Graphics `output/current/implementation/audits/ispass-sm-fixes-20261109/` contains the fixed-PTX matrix, stress and negative tests, complete output oracles, bus-calendar checks, three paired RT functional replays, reproducible scripts and source hashes. Scope is bounded; no full SM/NVIDIA accuracy or PPA claim.

Architecture review candidate: RTcore `docs/architecture/simulator/patch/proposal/sm-pipeline-timing-sp-partition-2026-11-09.md`. Independent authority review is required before stable/default promotion.
