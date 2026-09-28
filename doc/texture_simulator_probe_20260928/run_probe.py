#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def last_integer(text, name):
    values = re.findall(
        r"^\s*" + re.escape(name) + r"\s*=\s*([0-9]+)", text, re.MULTILINE
    )
    return int(values[-1]) if values else None


def last_l2_breakdown(text, access, status):
    values = re.findall(
        r"L2_cache_stats_breakdown\["
        + re.escape(access)
        + r"\]\["
        + re.escape(status)
        + r"\] = ([0-9]+)",
        text,
    )
    return int(values[-1]) if values else None


def load_rtcore_environment(path):
    environment = os.environ.copy()
    settings = json.loads(path.read_text())["settings"]
    for name, value in settings.items():
        if name.startswith("VULKAN_SIM_RTCORE_") and value != "":
            environment[name] = str(value)
    environment["VULKAN_SIM_STANDALONE_CUDA_MEMORY"] = "1"
    return environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probes", type=int, default=8, choices=(1, 8, 16, 32, 64))
    parser.add_argument(
        "--cache-level", choices=("l1", "l2"), default="l2",
        help="measure steady L1 hits or cold-L1/hot-L2 accesses",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--unified-l1tex",
        action="store_true",
        help="enable the default-off unified Texture/L1D candidate",
    )
    parser.add_argument(
        "--rtcore-env-json",
        type=Path,
        default=Path(
            os.environ.get(
                "VULKAN_SIM_RTCORE_ENV_JSON",
                "../tmp/host-multi-sm-expanded-20260927/"
                "full-core-final-1w-r1/command.json",
            )
        ),
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    source = Path(__file__).with_name("texture_boundary_probe.cu")
    config_source = repo / "configs/tested-cfgs/SM75_RTX2060/gpgpusim.config"
    rtcore_environment = args.rtcore_env_json.resolve()
    if not rtcore_environment.is_file():
        raise SystemExit(
            "missing RTcore environment JSON; pass --rtcore-env-json or set "
            "VULKAN_SIM_RTCORE_ENV_JSON"
        )

    environment = load_rtcore_environment(rtcore_environment)
    if args.unified_l1tex:
        environment["VULKAN_SIM_TEXTURE_UNIFIED_L1TEX_CANDIDATE"] = "1"
    else:
        environment.pop("VULKAN_SIM_TEXTURE_UNIFIED_L1TEX_CANDIDATE", None)
    cuda_root = environment.get("CUDA_INSTALL_PATH", "/usr/local/cuda-11.8")
    nvcc = Path(cuda_root) / "bin/nvcc"
    base_config = config_source.read_text()
    kernel_limit = "-gpgpu_max_simulated_rt_kernels 1"
    if kernel_limit not in base_config:
        raise SystemExit("expected one-kernel limit is absent from the base config")
    base_config = base_config.replace(
        kernel_limit, "-gpgpu_max_simulated_rt_kernels 0"
    )
    if args.cache_level == "l1":
        if args.probes == 1:
            raise SystemExit("the L1 probe needs at least two measurements")
        for old, new in (
            ("-gpgpu_n_clusters 30", "-gpgpu_n_clusters 1"),
            ("-gpgpu_flush_l1_cache 1", "-gpgpu_flush_l1_cache 0"),
        ):
            if old not in base_config:
                raise SystemExit(f"expected config setting is absent: {old}")
            base_config = base_config.replace(old, new)

    cases = (
        (("global", 0), ("texture", 0))
        if args.unified_l1tex
        else (("global", 0), ("texture", 0), ("texture", 38))
    )
    results = []
    with tempfile.TemporaryDirectory(prefix="texture-simulator-probe-") as temporary:
        temporary = Path(temporary)
        executable = temporary / "texture_boundary_probe"
        compile_command = [
            str(nvcc),
            "-ccbin",
            "g++-11",
            "-std=c++14",
            "-O3",
            "-arch=sm_75",
            "-diag-suppress=1215",
            "-Xcompiler=-Wno-deprecated-declarations",
            "--cudart",
            "shared",
            str(source),
            "-o",
            str(executable),
        ]
        if args.cache_level == "l1":
            compile_command.insert(1, "-DTEXTURE_PROBE_SAME_LINE=1")
        subprocess.run(compile_command, check=True)

        for mode, latency in cases:
            run_directory = temporary / f"{mode}-latency-{latency}"
            run_directory.mkdir()
            config = base_config + f"\n-gpgpu_tex_result_latency {latency}\n"
            (run_directory / "gpgpusim.config").write_text(config)
            log_path = run_directory / "run.log"
            with log_path.open("w") as log:
                completed = subprocess.run(
                    [str(executable), mode, str(args.probes)],
                    cwd=run_directory,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=180,
                )
            if completed.returncode:
                raise SystemExit(
                    f"{mode} latency={latency} failed; log: {log_path}"
                )

            text = log_path.read_text(errors="replace")
            final_values = re.findall(
                r"^mode="
                + re.escape(mode)
                + r" probes=[0-9]+ final_value=(0x[0-9a-fA-F]+)$",
                text,
                re.MULTILINE,
            )
            if len(final_values) != 1:
                raise SystemExit(
                    f"unexpected {mode} functional results: {final_values}"
                )
            names = re.findall(r"^kernel_name = (.+)$", text, re.MULTILINE)
            cycles = [
                int(value)
                for value in re.findall(
                    r"^gpu_sim_cycle = ([0-9]+)", text, re.MULTILINE
                )
            ]
            probe_name = f"{mode}_probe_once"
            measured_cycles = [
                cycle for name, cycle in zip(names, cycles) if probe_name in name
            ]
            if len(measured_cycles) != args.probes:
                raise SystemExit(
                    f"unexpected {mode} measurement cycles: {measured_cycles}"
                )
            selected_cycles = (
                measured_cycles[1:]
                if args.cache_level == "l1"
                else measured_cycles
            )
            if len(set(selected_cycles)) != 1:
                raise SystemExit(
                    f"non-uniform {args.cache_level} {mode} cycles: "
                    f"{measured_cycles}"
                )
            results.append(
                {
                    "mode": mode,
                    "texture_result_latency": latency,
                    "probes": args.probes,
                    "first_measurement_kernel_cycles": measured_cycles[0],
                    "measurement_kernel_cycles": selected_cycles[0],
                    "steady_measurement_count": len(selected_cycles),
                    "final_value": final_values[0],
                    "kernel_count": len(cycles),
                    "l1d_accesses": last_integer(text, "L1D_total_cache_accesses"),
                    "l1d_misses": last_integer(text, "L1D_total_cache_misses"),
                    "l1t_accesses": last_integer(text, "L1T_total_cache_accesses"),
                    "l1t_misses": last_integer(text, "L1T_total_cache_misses"),
                    "global_l2_read_hits": last_l2_breakdown(
                        text, "GLOBAL_ACC_R", "HIT"
                    ),
                    "global_l2_read_misses": last_l2_breakdown(
                        text, "GLOBAL_ACC_R", "MISS"
                    ),
                    "texture_l2_read_hits": last_l2_breakdown(
                        text, "TEXTURE_ACC_R", "HIT"
                    ),
                    "texture_l2_read_misses": last_l2_breakdown(
                        text, "TEXTURE_ACC_R", "MISS"
                    ),
                }
            )

    global_cycles = results[0]["measurement_kernel_cycles"]
    for result in results:
        result["delta_vs_global_cycles"] = (
            result["measurement_kernel_cycles"] - global_cycles
        )
    summary = {
        "schema": 2,
        "base_config": "configs/tested-cfgs/SM75_RTX2060/gpgpusim.config",
        "cache_level": args.cache_level,
        "unified_l1tex_candidate": args.unified_l1tex,
        "hardware_target_texture_minus_global_cycles": (
            47.922 if args.cache_level == "l1" else 38.133
        ),
        "shared_lower_path_texture_overhead_target_cycles": 38,
        "results": results,
    }
    if args.unified_l1tex:
        texture_result = results[1]
        fixed_delay = 48 if args.cache_level == "l1" else 38
        summary["fixed_texture_completion_delay_cycles"] = fixed_delay
        summary["end_to_end_residual_beyond_fixed_delay_cycles"] = (
            texture_result["delta_vs_global_cycles"] - fixed_delay
        )
        summary["unified_path_checks"] = {
            "texture_uses_l1d": (
                texture_result["l1d_accesses"] == results[0]["l1d_accesses"]
            ),
            "texture_uses_no_l1t": texture_result["l1t_accesses"] == 0,
            "texture_l2_sector_hits": texture_result["texture_l2_read_hits"],
        }
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
