# Default-off mixed RT/compute timing probe

This is the first, deliberately narrow test of same-SM resource competition
between an RT kernel and an independent compute kernel. It injects a PTX
compute kernel at `vkCmdTraceRaysKHR` dispatch through two non-null streams.
It is **not** a general Vulkan compute-queue implementation. Without
`VULKAN_SIM_MIXED_KERNEL_PROBE_PTX`, the existing TraceRays path and global
resident-megakernel default remain unchanged.

## Setup

Build Vulkan-Sim and the worktree Mesa renderer normally. Compile
`compute_probe.cu` with CUDA 11.8 (or another compatible PTX toolchain):

```sh
nvcc -ccbin /usr/bin/g++-11 -ptx -arch=sm_75 \
  -o /tmp/compute_probe.ptx tests/mixed_kernel/compute_probe.cu
ptxas -v -arch=sm_75 -m64 -o /dev/null /tmp/compute_probe.ptx \
  2> /tmp/compute_probe.ptxinfo
```

The `.ptxinfo` file must contain `Used N registers`. From the tested RTX2060
configuration, set `-gpgpu_concurrent_kernel_sm 1`, use one cluster and one
core per cluster for an unambiguous same-SM test, and set
`-gpgpu_max_simulated_rt_kernels 3` (two kernels must retire before the
renderer exits). The tested fixture used 1024 threads, 32 CTAs, 65,536
registers and 65,536 B shared memory per SM. Timing mode and nonblocking
stream management are mandatory; the probe fails closed otherwise.

Set the normal renderer environment (`GPGPUSIM_RUNTIME_CONFIG_DIR`,
`GPGPUSIM_RUN_WORK_DIR`, `MESA_BUILD_DIR`, CUDA/Embree paths, scene and image
size), then set:

```sh
export VULKAN_SIM_MIXED_KERNEL_PROBE_PTX=/tmp/compute_probe.ptx
export VULKAN_SIM_MIXED_KERNEL_PROBE_CTAS=64
export VULKAN_SIM_MIXED_KERNEL_PROBE_ITERATIONS=1000
export VULKAN_SIM_MIXED_KERNEL_PROBE_RT_FIRST=1
export VULKAN_SIM_RTCORE_EXECUTION_MODE=resident-megakernel
bash run_sh/run_raytracer.sh > /tmp/resident-mixed.log 2>&1
```

Repeat with a new run directory and
`VULKAN_SIM_RTCORE_EXECUTION_MODE=continuation-megakernel`. Use
`VULKAN_SIM_MIXED_KERNEL_PROBE_MODE=compute_only` for the compute-only
control. Analyze a completed log with
`python3 vulkan-sim/tests/mixed_kernel/analyze_probe.py LOG`. Compare the
rendered PPM files byte-for-byte. `same_sm_colocation_wall_cycles` measures
wall-clock time with at least one CTA from each kernel on an SM;
`pairwise_cta_overlap_cycles` sums all CTA pairs and can exceed makespan.

## Initial evidence (2026-09-13)

RTX2060 timing configuration constrained to one SM; scene 0, shader type 0,
one sample; all tested compute outputs validated on CPU.

| RT image; compute load | Resident makespan | Continuation makespan | RT image parity | Interpretation |
| --- | ---: | ---: | --- | --- |
| 2×2; 4 CTAs × 1000 iterations, compute submitted first | 23,679 | 23,872 | identical SHA-256 | All compute CTAs were already resident; weak capacity test. |
| 2×2; 64 CTAs × 1000 iterations, RT submitted first | 83,904 | 84,872 | identical SHA-256 | Valid capacity-pressure A/B; continuation +968 cycles (+1.15%). |
| 4×4; 64 CTAs × 1000 iterations, RT submitted first | 85,269 | 86,223 | **different**, also without compute | Diagnostic only; not a valid architecture performance comparison. |
| 8×8; 64 CTAs × 1000 iterations, RT submitted first | 103,766 | no completion | Continuation SIMT-stack assertion, also without compute | Diagnostic only. |

For the valid 2×2 capacity test, compute alone took 82,804 cycles. Its
co-run completion was 83,904 cycles with resident RT and 84,872 with detached
RT. Resident RT finished at cycle 16,588; detached RT at 40,856. The detached
PMU reported two trace handoffs, 12,032 B saved and 12,032 B restored across
the two frames, 13,757 aggregate CF-restore cycles, and 16,750 aggregate
reacquire-wait cycles. These PMU cycle classes may overlap and must not be
summed as a critical path. The detached roots relinquished CTA slots at
cycles 15,367 and 15,370; two waiting compute CTAs entered at 15,368 and
15,371. Thus resource transfer *occurred*, but did not improve end-to-end
time for this load. One recovery slot remained protected.

The 4×4 render mismatch is reproducible in RT-only runs: the resident mixed
and RT-only PPMs match each other, as do the continuation mixed and RT-only
PPMs, but the two modes differ at hit pixels. The 8×8 continuation assertion
`simt_stack::update: num_divergent_paths <= 2` is likewise reproducible
without an injected compute kernel. Neither finding can be attributed to
mixed-kernel concurrency. Correctness of these larger RT workloads must be
resolved before they can serve as performance evidence. No branch-stack or
ITS redesign is included in this probe.

## Model fixes exercised by this probe

- Grid builtins now use the executing thread's kernel rather than a
  core-wide kernel pointer.
- Concurrent local-memory addressing uses allocated physical thread slots.
- Perfect constant-cache loads with no memory transaction no longer
  underflow the pending-write counter and hold the scoreboard forever.
- The probe retires each finished kernel from its stream immediately; the
  legacy loop could lose the first of two completion UIDs.
- Concurrent detached root CTAs release ordinary CTA resources, while
  reacquired segments release their separate recovery allocation.

These fixes make the default-off probe executable; they do not claim that
production Vulkan multi-kernel scheduling or continuation correctness for
all scenes is complete.
