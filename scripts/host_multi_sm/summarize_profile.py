#!/usr/bin/env python3
"""Summarize one serial multi-SM host profile without changing the simulator."""

import argparse
import hashlib
import json
import pathlib
import re
import statistics


PREFIX = "VULKAN_SIM_HOST_PROFILE "


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scalar(value):
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def records(path):
    parsed = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith(PREFIX):
            continue
        fields = dict(re.findall(r"([^\s=]+)=([^\s]+)", line[len(PREFIX) :]))
        parsed.append({key: scalar(value) for key, value in fields.items()})
    return parsed


def by_name(items, kind):
    return {
        item["name"]: item
        for item in items
        if item.get("kind") == kind and "name" in item
    }


def lpt_bound(loads, worker_count):
    workers = [0] * worker_count
    for load in sorted(loads, reverse=True):
        index = min(range(worker_count), key=workers.__getitem__)
        workers[index] += load
    return max(workers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdout", type=pathlib.Path, required=True)
    parser.add_argument("--result", type=pathlib.Path, required=True)
    parser.add_argument("--command", type=pathlib.Path, required=True)
    parser.add_argument("--library", type=pathlib.Path, required=True)
    parser.add_argument("--simulator-commit", required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    items = records(args.stdout)
    summaries = [item for item in items if item.get("kind") == "summary"]
    drivers = [item for item in items if item.get("kind") == "driver"]
    if len(summaries) != 1 or len(drivers) != 1:
        raise SystemExit("expected exactly one profile summary and driver")

    summary = summaries[0]
    driver = drivers[0]
    cycle_stages = by_name(items, "cycle_stage")
    sm_scans = sorted(
        (item for item in items if item.get("kind") == "sm_scan"),
        key=lambda item: item["id"],
    )
    sm_activity = {
        item["id"]: item
        for item in items
        if item.get("kind") == "sm_activity"
    }
    cluster_core = sorted(
        (item for item in items if item.get("kind") == "cluster_core"),
        key=lambda item: item["id"],
    )
    histogram = {
        str(item["active_sms"]): item["core_clock_samples"]
        for item in items
        if item.get("kind") == "active_sm_histogram"
    }

    loads = [item["estimated_cpu_ns"] for item in sm_scans]
    total_ns = cycle_stages["total"]["cpu_ns"]
    parallel_ns = sum(loads)
    serial_ns = max(0, total_ns - parallel_ns)
    bounds = {}
    for count in [1, 2, 4, 8, 16]:
        if count > len(loads):
            continue
        makespan = lpt_bound(loads, count)
        bounds[str(count)] = {
            "lpt_sm_makespan_ns": makespan,
            "optimistic_total_ns": serial_ns + makespan,
            "optimistic_speedup": total_ns / (serial_ns + makespan),
        }

    result = json.loads(args.result.read_text())
    command = json.loads(args.command.read_text())
    output = {
        "schema": "vulkan-sim-host-multi-sm-serial-baseline-v1",
        "simulator_commit": args.simulator_commit,
        "inputs": {
            "stdout": str(args.stdout),
            "stdout_sha256": sha256(args.stdout),
            "result": str(args.result),
            "result_sha256": sha256(args.result),
            "command": str(args.command),
            "command_sha256": sha256(args.command),
            "library": str(args.library),
            "library_sha256": sha256(args.library),
        },
        "qualification": {
            "exit_code": result["exit_code"],
            "configured_sms": result["sms"],
            "simulated_cycles": [int(value) for value in result["cycles"]],
            "images": result["images"],
            "finals": result["finals"],
            "affinity_violations": result["affinity_violations"],
            "wall_and_cpu_time": result["time"],
            "profile_enabled": command["settings"]["VULKAN_SIM_HOST_PROFILE"],
            "profile_period": int(
                command["settings"]["VULKAN_SIM_HOST_PROFILE_PERIOD"]
            ),
        },
        "summary": summary,
        "driver": driver,
        "cycle_stages": cycle_stages,
        "active_sm_histogram": histogram,
        "sm_balance": {
            "estimated_cpu_ns": loads,
            "active_fraction_pct": [
                sm_activity[item["id"]]["active_fraction_pct"] for item in sm_scans
            ],
            "mean_estimated_cpu_ns": statistics.mean(loads),
            "min_estimated_cpu_ns": min(loads),
            "max_estimated_cpu_ns": max(loads),
            "max_to_mean": max(loads) / statistics.mean(loads),
            "coefficient_of_variation": statistics.pstdev(loads)
            / statistics.mean(loads),
        },
        "cluster_core_estimated_cpu_ns": [
            item["estimated_cpu_ns"] for item in cluster_core
        ],
        "optimistic_bounds": {
            "method": (
                "LPT partitions cumulative sampled SM scan cost; all other cycle CPU "
                "is serial. This ignores per-cycle barriers, proposal/commit work, "
                "synchronization, cache contention, and worker overhead."
            ),
            "sampled_parallel_sm_ns": parallel_ns,
            "remaining_serial_ns": serial_ns,
            "workers": bounds,
        },
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
