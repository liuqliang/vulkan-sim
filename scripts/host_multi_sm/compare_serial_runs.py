#!/usr/bin/env python3
"""Compare deterministic signatures from two multi-SM serial baseline runs."""

import argparse
import hashlib
import json
import pathlib


EVENTS = set(
    """RTCORE_V04_NATIVE_BOUNDARY_ACK
RTCORE_V05_PRIVATE139_ATOMIC_READ_FIRED
RTCORE_V05_PRIVATE139_FRONTIER_ATOMIC_ACCEPTED
RTCORE_V05_PRIVATE139_FRONTIER_ATOMIC_FIRED
RTCORE_V05_PRIVATE139_PAUSE_FRONTIER_READY
RTCORE_V05_PRIVATE139_RESULT_WRITE_ACK
RTCORE_V05_PRIVATE139_TARGET_DIRECT_READY
RTCORE_V05_PRIVATE139_TARGET_SERVICE_READY
RTCORE_V05_RESULT_COMMIT_COMPLETE
RTCORE_V05_TERMINAL_ARMED
RTCORE_V05_TERMINAL_LANE_RESOURCE_RELEASE
RTCORE_V05_TERMINAL_OPERANDS_ISSUED
RTCORE_V05_TERMINAL_OPERANDS_READY""".split()
)

STAT_PREFIXES = (
    "gpu_occupancy =",
    "gpu_tot_occupancy =",
    "Total_core_cache_stats_breakdown",
    "Total_core_cache_fail_stats_breakdown",
    "RT_Total_core_cache_stats_breakdown",
    "L2_cache_bank[",
    "L2_total_cache",
    "L2_cache_stats_breakdown",
    "L2_cache_stats_fail_breakdown",
    "icnt_total_pkts_",
)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(directory):
    result_path = directory / "result.json"
    stdout_path = directory / "stdout.log"
    result = json.loads(result_path.read_text())
    event_hash = hashlib.sha256()
    stats_hash = hashlib.sha256()
    pmu_hash = hashlib.sha256()
    event_count = stats_count = pmu_count = 0
    for line in stdout_path.open("rb"):
        text = line.decode(errors="replace")
        words = text.split(None, 2)
        if len(words) > 1 and words[0] == "GPGPU-Sim" and words[1] in EVENTS:
            event_hash.update(line)
            event_count += 1
        if text.lstrip("\t").startswith(STAT_PREFIXES):
            stats_hash.update(line)
            stats_count += 1
        if (words and words[0].startswith("RTCORE_V05_PMU_")) or (
            len(words) > 1
            and words[0] == "GPGPU-Sim"
            and words[1].startswith("RTCORE_V05_PMU_")
        ):
            pmu_hash.update(line)
            pmu_count += 1
    return {
        "exit_code": result["exit_code"],
        "cycles": result["cycles"],
        "images": sorted(result["images"].values()),
        "events": [event_count, event_hash.hexdigest()],
        "stats": [stats_count, stats_hash.hexdigest()],
        "pmu": [pmu_count, pmu_hash.hexdigest()],
        "finals": result["finals"],
        "affinity_violations": result["affinity_violations"],
        "stdout_sha256": file_sha256(stdout_path),
        "result_sha256": file_sha256(result_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=pathlib.Path)
    parser.add_argument("repeat", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    baseline = signature(args.baseline)
    repeat = signature(args.repeat)
    compared_keys = [
        "exit_code",
        "cycles",
        "images",
        "events",
        "stats",
        "pmu",
        "finals",
        "affinity_violations",
    ]
    differences = {
        key: [baseline[key], repeat[key]]
        for key in compared_keys
        if baseline[key] != repeat[key]
    }
    output = {
        "schema": "vulkan-sim-host-multi-sm-serial-oracle-v1",
        "equal": not differences,
        "differences": differences,
        "baseline": baseline,
        "repeat": repeat,
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    raise SystemExit(bool(differences))


if __name__ == "__main__":
    main()
