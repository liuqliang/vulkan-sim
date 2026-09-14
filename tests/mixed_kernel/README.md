# Default-off mixed RT/compute workloads

The legacy environment-variable probe below injects PTX at
`vkCmdTraceRaysKHR` for differential comparison. The newer manifest path
independently prepares and submits RT and compute at Simulator-cycle arrivals,
with one completion handle per launch. Neither path is a general Vulkan
compute queue or arbitrary CUDA host-program implementation. Without either
opt-in selector, the existing TraceRays path and global resident-megakernel
default remain unchanged.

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
RT workload. `--compute-profile alu|register|global|shared` selects one of
four fixed CPU-oracle fixtures; `--compute-iterations` and `--compute-ctas`
control its bounded work. Only the `shared` fixture permits static Shared
memory (8 KiB/CTA) and one barrier. Dynamic Shared, local/spills, arbitrary
entry points, a dependency DAG, multiple compute/RT tasks, physical GPU
allocation reclamation, and a Vulkan compute API remain unsupported. The
output allocation is marked reusable after validation, but this single-pair
process does not exercise a subsequent acquisition from that pool.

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

## P3/P4 one-pair completion evidence (2026-09-14)

The finalizer checks the complete compute output before releasing its stream
and marking its output pool block reusable. A task-ID query/wait/release API
keeps each launch's UID, submission, retirement, validation, and release
separate. The runner rejects duplicate/early events, changed UID, an RT image
wait returning before RT retirement, and a missing idle-arrival event.
Simulator Shared and local spaces now always use internal backing; previously
the first Shared write could incorrectly fall through to host address zero.
The repaired Shared fixture passes its CPU oracle and does not alter the
RT-only 4x4 reference PPM.

With one simulated SM, Scene 0/type 0, 4x4 resident RT, 64 compute CTAs,
100 compute iterations, and same-cycle arrival:

| Compute profile | Registers/thread | Shared/CTA | Compute retire | RT retire | Makespan | Direct evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ALU | 8 | 0 | 14,718 | 28,327 | 28,327 | 18,880 issued compute warp instructions; each Kernel has 2,791 adjacent cross-Kernel issue events |
| Register | 71 | 0 | 379,024 | 33,551 | 379,024 | Kernel CTA/core limit 28 (register-limited) versus ALU 32 (thread-limited) |
| Global | 14 | 0 | 74,395 | 65,235 | 74,395 | 51,456 generated global requests |
| Shared | 13 | 8,192 B | 420,849 | 131,308 | 420,849 | 12,928 Shared instructions and 64 barriers |

Every row passes the compute CPU oracle and exact RT PPM comparison. These
are distinct work amounts and must not be read as an architecture speedup
ranking. RT-only 4x4 is 26,299 cycles; the legacy compute-only ALU control
is 13,418 cycles. With ALU/100, the same manifest yields 4x4 resident /
continuation makespans 28,327 / 51,810 and 8x8 makespans 97,638 /
203,993; the 8x8 image hash is identical in both modes. A two-SM 8x8
resident run reports compute progress on SM0 and SM1 independently (9,440
issued warp instructions each); repeat makespans were 95,562, 95,488 and
95,484 cycles, so multi-SM total timing is not bitwise deterministic in the
present concurrent stream-manager implementation. A late 4x4
compute arrival at cycle 100,000 occurs after RT retirement at 26,299;
the GPU idle clock advances to the arrival and finishes at 113,460 without
false CTA overlap. These logs live under `/tmp/mixed-p4-20260914-*` and are
temporary evidence, not committed artifacts.

An adjacent cross-Kernel issue event means one Kernel issued on an SM in the
same or immediately following simulated cycle after the other Kernel issued;
it is stronger evidence than CTA co-residency alone. The Shared run strongly
delays RT in this current Simulator model, but this
is not yet a calibrated physical-bandwidth attribution. The counters report
issued instructions, generated global request entries, barriers, and per-SM
CTA occupancy—not delivered bytes, bank conflicts, or causal stall cycles.
