#!/usr/bin/env python3
"""Prepare and run the opt-in one-RT/one-compute workload vertical slice."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from analyze_probe import analyze


ROOT = Path(__file__).resolve().parents[3]
TASK_ID = re.compile(r"[A-Za-z0-9_-]+\Z")
INSTANCE = re.compile(
    r"GPGPU-Sim MIXED_KERNEL_INSTANCE origin=(host|compute|rt) "
    r"context=(0x[0-9a-fA-F]+) gpu=(0x[0-9a-fA-F]+) "
    r"manager=(0x[0-9a-fA-F]+)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_same_simulator_instance(lines):
    identities = {}
    for line in lines:
        match = INSTANCE.search(line)
        if not match:
            continue
        origin = match.group(1)
        identity = match.groups()[1:]
        require(origin not in identities or identities[origin] == identity,
                f"conflicting {origin} Simulator identities")
        identities[origin] = identity
    require(set(identities) == {"host", "compute", "rt"},
            "missing host/compute/RT Simulator identity proof")
    require(identities["host"] == identities["compute"] == identities["rt"],
            "host, compute and RT frontends use different Simulator instances")
    return identities["host"]


def read_manifest(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data.get("version") == 1, "unsupported manifest version")
    tasks = data.get("tasks")
    require(isinstance(tasks, list) and len(tasks) == 2,
            "initial slice requires exactly two tasks")
    require(all(isinstance(task, dict) for task in tasks),
            "every task must be an object")
    rt = [task for task in tasks if task.get("frontend") == "vulkan_rt"]
    compute = [task for task in tasks
               if task.get("frontend") == "cuda_ptx_compute"]
    require(len(rt) == len(compute) == 1,
            "requires one Vulkan RT and one CUDA/PTX compute task")
    for task in tasks:
        require(isinstance(task.get("task_id"), str) and
                TASK_ID.fullmatch(task["task_id"]), "invalid task_id")
        require(isinstance(task.get("queue"), str) and
                TASK_ID.fullmatch(task["queue"]), "invalid queue")
        require(isinstance(task.get("ready_cycle"), int) and
                not isinstance(task.get("ready_cycle"), bool) and
                0 <= task["ready_cycle"] <= 100000000 and
                task.get("depends_on") == [],
                "initial slice requires bounded ready_cycle and no dependencies")
    require(rt[0]["task_id"] != compute[0]["task_id"],
            "task_id must be unique")
    require(rt[0].get("queue") != compute[0].get("queue"),
            "tasks must have separate queue names")
    require(rt[0].get("entry") == "raygen", "unsupported RT entry")
    require(rt[0].get("execution_mode") in
            ("resident-megakernel", "continuation-megakernel"),
            "invalid RT execution mode")
    require(rt[0]["ready_cycle"] == 0,
            "initial RT task must arrive at cycle zero")
    launch = rt[0].get("launch", {})
    require(all(isinstance(launch.get(dim), int) and
                0 < launch[dim] <= 65535 for dim in ("width", "height", "depth")),
            "invalid RT launch dimensions")
    require(launch["depth"] == 1, "renderer supports RT depth 1 only")
    source = rt[0].get("source")
    require(isinstance(source, dict) and
            isinstance(source.get("scene"), int) and
            isinstance(source.get("shader_type"), int),
            "RT source must specify scene and shader_type integers")
    require(compute[0].get("entry") == "mixed_compute_probe",
            "initial slice supports the CPU-checked compute fixture only")
    require(isinstance(compute[0].get("source"), str),
            "compute source must be a CUDA C++ path")
    require(compute[0].get("compile_options", []) == [],
            "custom compile options are not supported in the initial slice")
    grid = compute[0].get("launch", {}).get("grid")
    block = compute[0].get("launch", {}).get("block")
    require(isinstance(grid, list) and len(grid) == 3 and
            isinstance(grid[0], int) and 0 < grid[0] <= 4096 and
            grid[1:] == [1, 1] and block == [32, 1, 1],
            "unsupported compute launch dimensions")
    args = compute[0].get("arguments")
    require(isinstance(args, list) and len(args) == 2 and
            all(isinstance(arg, dict) for arg in args) and
            args[0].get("type") == "buffer" and
            args[1].get("type") == "u32" and
            isinstance(args[1].get("value"), int) and
            0 < args[1]["value"] <= 1000000,
            "compute arguments must be [buffer, u32 iterations]")
    buffers = compute[0].get("buffers")
    require(isinstance(buffers, list) and len(buffers) == 1 and
            isinstance(buffers[0], dict) and
            buffers[0].get("id") == args[0].get("buffer_id") and
            buffers[0].get("bytes") == grid[0] * 32 * 4 and
            buffers[0].get("access") == "write" and
            buffers[0].get("check") == "cpu_oracle",
            "compute output buffer contract mismatch")
    return data, rt[0], compute[0]


def prepare_compute(manifest_path, compute, artifacts, cuda_dir):
    source = (manifest_path.parent / compute["source"]).resolve()
    require(source.is_file() and source.suffix == ".cu",
            f"compute source is not a CUDA C++ file: {source}")
    digest = hashlib.sha256(source.read_bytes() + b"\0sm_75\0").hexdigest()[:16]
    prefix = f"{compute['task_id']}-{digest}"
    ptx = artifacts / f"{prefix}.ptx"
    info = artifacts / f"{prefix}.ptxinfo"
    nvcc = cuda_dir / "bin" / "nvcc"
    ptxas = cuda_dir / "bin" / "ptxas"
    require(nvcc.is_file() and ptxas.is_file(),
            f"CUDA 11.8 nvcc/ptxas not found under {cuda_dir}")
    subprocess.run([str(nvcc), "-ccbin", "/usr/bin/g++-11", "-ptx",
                    "-arch=sm_75", "-o", str(ptx), str(source)], check=True)
    result = subprocess.run([str(ptxas), "-v", "-arch=sm_75", "-m64",
                             "-o", "/dev/null", str(ptx)], check=True,
                            text=True, capture_output=True)
    info.write_text(result.stderr, encoding="utf-8")
    require(re.findall(r"Compiling entry function '([^']+)'",
                       result.stderr) == ["mixed_compute_probe"] and
            len(re.findall(r"Used [1-9][0-9]* registers",
                           result.stderr)) == 1,
            "ptxas did not report exactly one supported entry and register count")
    require(not re.search(r"[1-9][0-9]* bytes (?:stack frame|smem)",
                          result.stderr) and
            not re.search(r"[1-9][0-9]* bytes spill (?:stores|loads)",
                          result.stderr) and
            not re.search(r"\.(?:shared|local)\b|bar\.sync\b",
                          ptx.read_text(encoding="utf-8")),
            "Shared/local/barrier resource metadata is not supported yet")
    return ptx, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runtime-config-dir", type=Path, required=True)
    parser.add_argument("--mesa-build-dir", type=Path,
                        default=ROOT / "mesa-vulkan-sim" / "build-continuation")
    parser.add_argument("--embree-dir", type=Path, required=True)
    parser.add_argument("--cuda-dir", type=Path,
                        default=Path("/usr/local/cuda-11.8"))
    parser.add_argument("--cpu-list", default="0-33")
    parser.add_argument("--reference-ppm", type=Path,
                        help="require RT output to match this PPM byte-for-byte")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--compute-ready-cycle", type=int,
                        help="override compute logical arrival for one experiment")
    parser.add_argument("--rt-width", type=int)
    parser.add_argument("--rt-height", type=int)
    parser.add_argument("--rt-mode", choices=("resident-megakernel",
                                      "continuation-megakernel"))
    args = parser.parse_args()

    manifest_path = args.manifest.resolve(strict=True)
    data, rt, compute = read_manifest(manifest_path)
    if args.rt_width is not None:
        require(0 < args.rt_width <= 65535, "invalid RT width override")
        rt["launch"]["width"] = args.rt_width
    if args.rt_height is not None:
        require(0 < args.rt_height <= 65535, "invalid RT height override")
        rt["launch"]["height"] = args.rt_height
    if args.rt_mode is not None:
        rt["execution_mode"] = args.rt_mode
    if args.compute_ready_cycle is not None:
        require(0 <= args.compute_ready_cycle <= 100000000,
                "compute-ready-cycle must be bounded")
        compute["ready_cycle"] = args.compute_ready_cycle
    require(args.runtime_config_dir.joinpath("gpgpusim.config").is_file(),
            "runtime config directory has no gpgpusim.config")
    require(args.mesa_build_dir.is_dir(), "Mesa build directory is missing")
    require(args.embree_dir.joinpath("lib").is_dir(),
            "Embree lib directory is missing")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    artifacts = output_dir / "artifacts"
    artifacts.mkdir()
    ptx, digest = prepare_compute(manifest_path, compute, artifacts,
                                  args.cuda_dir.resolve())
    compute["source"] = str(ptx)
    compute["artifact_key"] = digest
    runtime_manifest = output_dir / "runtime_manifest.json"
    runtime_manifest.write_text(json.dumps(data, indent=2) + "\n",
                                encoding="utf-8")
    if args.prepare_only:
        print(runtime_manifest)
        return

    env = os.environ.copy()
    for name in ("VULKAN_SIM_MIXED_KERNEL_PROBE_PTX",
                 "VULKAN_SIM_MIXED_KERNEL_PROBE_MODE",
                 "VULKAN_SIM_MIXED_KERNEL_PROBE_CTAS",
                 "VULKAN_SIM_MIXED_KERNEL_PROBE_ITERATIONS",
                 "VULKAN_SIM_MIXED_KERNEL_PROBE_RT_FIRST"):
        env.pop(name, None)
    env.update({
        "EMBREE_DIR": str(args.embree_dir.resolve()),
        "GPGPUSIM_RUNTIME_CONFIG_DIR": str(args.runtime_config_dir.resolve()),
        "GPGPUSIM_RUN_WORK_DIR": str(output_dir / "run" / "build" / "linux" / "bin"),
        "OUTPUT_DIR": str(output_dir / "output"),
        "RAYTRACER_MESA_ROOT": str(ROOT / "mesa-vulkan-sim"),
        "MESA_BUILD_DIR": str(args.mesa_build_dir.resolve()),
        "CUDA_INSTALL_PATH": str(args.cuda_dir.resolve()),
        "SIM_CPU_LIST": args.cpu_list,
        "SIM_EXEC_MODE": "perf",
        "WIDTH": str(rt["launch"]["width"]),
        "HEIGHT": str(rt["launch"]["height"]),
        "SAMPLES": "1",
        "MAX_SAMPLES": "1",
        "SCENE": str(rt["source"]["scene"]),
        "SHADER_TYPE": str(rt["source"]["shader_type"]),
        "VULKAN_SIM_RTCORE_EXECUTION_MODE": rt["execution_mode"],
        "VULKAN_SIM_WORKLOAD_MANIFEST": str(runtime_manifest),
    })
    log_path = output_dir / "simulator.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(["bash", str(ROOT / "run_sh" /
                                             "run_raytracer.sh")],
                                cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0,
            f"simulator exited {result.returncode}; see {log_path}")
    summary = analyze(log_path)
    markers = ("MIXED_KERNEL_TASK_WAIT_BEGIN",
               "MIXED_KERNEL_TASK_WAIT_END", "MIXED_KERNEL_WAIT_SITE",
               "MIXED_KERNEL_PROBE_END")
    observed = {}
    submitted = {}
    completed = {}
    instance_lines = []
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for index, line in enumerate(log):
            if "MIXED_KERNEL_INSTANCE" in line:
                instance_lines.append(line)
            if "MIXED_KERNEL_TASK_SUBMITTED" in line:
                task = re.search(r"task=([A-Za-z0-9_-]+)", line)
                require(task is not None and task.group(1) not in submitted,
                        "missing or duplicate task submission identity")
                submitted[task.group(1)] = (index, line)
            if "MIXED_KERNEL_TASK_COMPLETED" in line:
                task = re.search(r"task=([A-Za-z0-9_-]+)", line)
                require(task is not None and task.group(1) not in completed,
                        "missing or duplicate task completion identity")
                completed[task.group(1)] = (index, line)
            for marker in markers:
                if marker in line:
                    require(marker not in observed,
                            f"duplicate {marker} in {log_path}")
                    observed[marker] = (index, line)
    require(all(marker in observed for marker in markers) and
            all(observed[a][0] < observed[b][0]
                for a, b in zip(markers, markers[1:])),
            "RT wait, Vulkan wait-site and final completion ordering is incomplete")
    require(set(submitted) == {rt["task_id"], compute["task_id"]} and
            set(completed) == set(submitted),
            "each Kernel needs its own submit and completion record")
    for task_id in submitted:
        require(submitted[task_id][0] < completed[task_id][0],
                f"{task_id} completed before submission")
    require(submitted[rt["task_id"]][0] <
            observed["MIXED_KERNEL_TASK_WAIT_END"][0],
            "RT image wait returned before RT submission")
    def event_fields(line):
        return dict(re.findall(r"([a-z_]+)=([^\s]+)", line))

    rt_submit = event_fields(submitted[rt["task_id"]][1])
    compute_submit = event_fields(submitted[compute["task_id"]][1])
    rt_complete = event_fields(completed[rt["task_id"]][1])
    compute_complete = event_fields(completed[compute["task_id"]][1])
    require(int(rt_submit["ready_cycle"]) == rt["ready_cycle"] and
            int(compute_submit["ready_cycle"]) == compute["ready_cycle"] and
            int(rt_submit["cycle"]) >= rt["ready_cycle"] and
            int(compute_submit["cycle"]) >= compute["ready_cycle"],
            "a Kernel was submitted before its logical arrival")
    require(int(rt_complete["cycle"]) == summary["rt_kernel"]["retire"] and
            int(compute_complete["cycle"]) ==
            summary["compute_kernel"]["retire"],
            "per-task completion must equal actual Kernel retirement")
    wait_end = event_fields(observed["MIXED_KERNEL_TASK_WAIT_END"][1])
    require(wait_end.get("task") == rt["task_id"] and
            int(wait_end["cycle"]) == summary["rt_kernel"]["retire"],
            "RT image barrier waited on the wrong launch")
    site_match = re.search(r"site=([a-z_]+)",
                           observed["MIXED_KERNEL_WAIT_SITE"][1])
    require(site_match is not None, "missing Vulkan wait-site name")
    context_id, gpu_id, manager_id = verify_same_simulator_instance(
        instance_lines)
    images = list((output_dir / "output").glob("*-SCENE.ppm"))
    require(len(images) == 1, "expected exactly one completed RT PPM")
    ppm = images[0].read_bytes()
    if args.reference_ppm:
        require(ppm == args.reference_ppm.read_bytes(),
                f"RT PPM differs from reference {args.reference_ppm}")
    summary.update({"runtime_manifest": str(runtime_manifest),
                    "simulator_log": str(log_path),
                    "rt_ppm": str(images[0]),
                    "rt_ppm_sha256": hashlib.sha256(ppm).hexdigest(),
                    "vulkan_wait_site": site_match.group(1),
                    "same_simulator_instance_verified": True,
                    "simulator_instance_identity": {
                        "context": context_id, "gpu": gpu_id,
                        "stream_manager": manager_id},
                    "artifact_key": digest})
    summary["per_task_submission"] = {
        task_id: line.strip() for task_id, (_, line) in submitted.items()}
    summary["per_task_completion"] = {
        task_id: line.strip() for task_id, (_, line) in completed.items()}
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError,
            subprocess.CalledProcessError) as error:
        print(f"workload error: {error}", file=sys.stderr)
        raise SystemExit(2)
