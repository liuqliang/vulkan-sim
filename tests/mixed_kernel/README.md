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

## Corrected larger-image baseline (2026-09-14)

After the detached terminal-mask address fix in Mesa and the preceding
multi-pixel correctness repairs, Scene 0 / shader type 0 / one sample was
rerun in timing mode on one simulated SM. Both modes submitted the RT kernel
first and ran 64 compute CTAs with 1,000 iterations each. All 64 compute CTA
outputs passed the CPU oracle, and RT PPMs match byte-for-byte between modes
at each image size. These runs replace the *invalid* 4x4 and 8x8 performance
comparisons in the initial-evidence table above; they do not validate a
general independent-task frontend.

| Image | Resident mixed cycles | Continuation mixed cycles | RT PPM SHA-256 |
| --- | ---: | ---: | --- |
| 4x4 | 85,269 | 88,970 | `027e5f3d45965c9a656d3c713bc91fcc58b0ce174db8f8b1eb43e7ca7cade878` |
| 8x8 | 103,762 | 231,812 | `6a115617ffa18030e2663dde845e1e5c52b6d752bc54746258b0e20f9e229766` |

At 4x4 the compute kernel retires at cycles 85,269 / 88,970 (resident /
continuation); at 8x8 it retires at 89,656 / 95,156 while the RT kernel
retires at 103,762 / 231,812. The `same_sm_colocation_wall_cycles` are
25,522 / 76,147 at 4x4 and 84,646 / 89,840 at 8x8. Co-location is not
proof of simultaneous instruction progress. This ALU-loop fixture gives no
end-to-end continuation benefit, so the wider workload plan adds independent
task submission and compute workloads with distinct resource pressure before
assessing whether released warp resources are useful.

Raw run logs and PPMs are in `/tmp/mixed-workload-stage0.mdoZY5`; this path is
temporary evidence, not a repository artifact. The repaired RT-only 4x4 and
8x8 PPM hashes and the invalid pre-fix 8x8 timing are recorded in the
worktree-root `CONTINUATION_MEGAKERNEL.md`.

## Opt-in software-task manifest: first vertical slice

`run_workload.py` accepts `workload_pair.example.json`, uses NVCC/PTXAS to
prepare the compute task's code and resource report in a task-specific
artifact directory, then passes a normalized runtime manifest to the host
workload controller. The Vulkan/Mesa path still prepares the RT shader, scene
and SBT. The host compute adapter validates its PTX/resource contract but
does not allocate the output or submit a Kernel during preparation. The RT
command registers only its own launch. A Simulator-cycle arrival service
allocates/loads and submits each ready task into its own stream in the **same**
GPU instance. `VULKAN_SIM_WORKLOAD_MANIFEST` selects this route; the old
environment probe remains separate for differential comparison. Build the
worktree Vulkan-Sim and renderer first, then run, for example:

```sh
python3 vulkan-sim/tests/mixed_kernel/run_workload.py \
  vulkan-sim/tests/mixed_kernel/workload_pair.example.json \
  --output-dir /tmp/my-first-mixed-workload \
  --runtime-config-dir /path/to/one-sm-config \
  --embree-dir /path/to/embree-3.13.4.x86_64.linux
```

The output directory must not already exist. The script prints the analyzer
summary and stores the generated PTX, ptxinfo, normalized manifest, log and
PPM under that directory. `--prepare-only` stops after compiler preparation.
`python3 -m unittest discover -s vulkan-sim/tests/mixed_kernel -p 'test_*.py'`
checks the host manifest contract.

This bounded slice deliberately supports **exactly one** RT task at cycle 0
and one CPU-checked compute task at cycle 0 or a later nonnegative cycle, with
no dependencies. The compute task is not constructed or submitted by
`vkCmdTraceRaysKHR`. Its PTX is loaded and its output is allocated at its
arrival event; allocating during host preparation was found to change the RT
result, so the sequence is a correctness contract. Mesa's image barrier waits
for the RT retirement handle only, while the workload finalizer waits for
compute and checks its full CPU oracle. A later task remains pending while the
GPU is otherwise idle; the logical clock advances deterministically to its
arrival. Per-task submission and exact retirement cycles are logged.

For example, add `--compute-ready-cycle 100000` to test a late task, or
`--rt-width 8 --rt-height 8 --rt-mode continuation-megakernel` to change the
RT workload. The adapter still rejects Shared/local/barrier compute features
and lacks a dependency DAG, multiple compute/RT tasks, reusable physical
buffer reclamation, and a Vulkan compute API path. These are not implied by
the independent-arrival result.

The first end-to-end manifest runs on 4x4 Scene 0 Type 0 reproduced the old
probe exactly: resident 85,269 cycles, continuation 88,970 cycles, identical
RT PPM SHA-256
`027e5f3d45965c9a656d3c713bc91fcc58b0ce174db8f8b1eb43e7ca7cade878`,
and CPU-validated compute output. The manifest and old probe show the same
CTA interval metrics. The deferred-wait rerun preserves those cycles and hash,
and records `MIXED_KERNEL_WAIT_SITE site=barrier`; a legacy 2x2 probe still
finishes at its original 83,904 cycles. The independently arriving route also
reproduced 4x4 resident 85,269 and continuation 88,970 cycles. For 8x8 it
finished at 103,409 and 231,854 cycles, with the same corrected RT PPM hash
`6a115617ffa18030e2663dde845e1e5c52b6d752bc54746258b0e20f9e229766`
and full compute oracle. The small 8x8 cycle differences are a scheduling
effect; no speedup conclusion follows. In a 4x4 resident late-arrival run,
RT retired at 26,299, the idle clock advanced to 100,000, and compute retired
at 182,676; no compute CTA overlapped RT.
