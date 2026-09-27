#!/usr/bin/env python3
"""Validate the full SM-pipeline host overlap candidate."""

import argparse
import json
import pathlib
import statistics

import compare_serial_runs


PREFIX = "VULKAN_SIM_HOST_MULTI_SM_WORKERS "
STRICT_SIGNATURE_KEYS = (
    "exit_code",
    "cycles",
    "images",
    "stats",
    "pmu",
    "finals",
    "affinity_violations",
)
SEMANTIC_WORKER_FIELDS = (
    "ticks",
    "tasks",
    "instruction_proposals",
    "instruction_delta",
    "instruction_commit_ticks",
    "instruction_last_update_proposals",
    "instruction_last_update_commit_ticks",
    "non_instruction_proposals",
    "non_instruction_delta",
    "non_instruction_commit_ticks",
    "instruction_completion_proposals",
    "icnt_capacity_queries",
    "icnt_capacity_full",
    "icnt_descriptor_proposals",
    "icnt_descriptor_commits",
    "icnt_descriptor_commit_ticks",
    "rt_lsu_pending_proposals",
    "rt_lsu_pending_commit_ticks",
)
ZERO_ERROR_FIELDS = (
    "order_errors",
    "instruction_context_errors",
    "icnt_descriptor_errors",
    "rt_lsu_pending_errors",
)
REQUIRED_GATES = (
    "frontend_overlap",
    "full_frontend_overlap",
    "writeback_overlap",
    "execution_overlap",
    "full_core_overlap",
)


def result(directory):
    return json.loads((directory / "result.json").read_text())


def metadata(directory):
    data = result(directory)
    return {
        "directory": directory.name,
        "elapsed_seconds": data["elapsed"],
        "library_sha256": data["library"]["sha256"],
        "mapped_expected_library": data["library"]["mapped_expected"],
        "settings": data.get("settings", {}),
    }


def worker_summary(directory):
    lines = [
        line
        for line in (directory / "stdout.log").read_text(
            errors="replace"
        ).splitlines()
        if line.startswith(PREFIX)
    ]
    if len(lines) != 1:
        raise ValueError(
            f"{directory}: expected one worker summary, observed {len(lines)}"
        )
    fields = dict(field.split("=", 1) for field in lines[0].split()[1:])
    for name, value in tuple(fields.items()):
        if name == "worker_tasks":
            fields[name] = [int(item) for item in value.split(",")]
        elif value.isdigit():
            fields[name] = int(value)
    return fields


def semantic_differences(reference, candidate):
    differences = {
        key: [reference[key], candidate[key]]
        for key in STRICT_SIGNATURE_KEYS
        if reference[key] != candidate[key]
    }
    if reference["events"][0] != candidate["events"][0]:
        differences["event_count"] = [
            reference["events"][0],
            candidate["events"][0],
        ]
    return differences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("main_reference", type=pathlib.Path)
    parser.add_argument("single_worker", type=pathlib.Path)
    parser.add_argument("multi_worker", nargs="+", type=pathlib.Path)
    parser.add_argument("--gate-off", type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    directories = [args.single_worker] + args.multi_worker
    reference_signature = compare_serial_runs.signature(args.main_reference)
    signatures = {
        directory.name: compare_serial_runs.signature(directory)
        for directory in directories
    }
    summaries = {
        directory.name: worker_summary(directory) for directory in directories
    }
    failures = {}

    gate_off_metadata = None
    if args.gate_off is not None:
        gate_off_signature = compare_serial_runs.signature(args.gate_off)
        gate_off_differences = {
            key: [reference_signature[key], gate_off_signature[key]]
            for key in STRICT_SIGNATURE_KEYS + ("events",)
            if reference_signature[key] != gate_off_signature[key]
        }
        if gate_off_differences:
            failures["gate_off_serial_regression"] = gate_off_differences
        gate_off_metadata = metadata(args.gate_off)

    for name, candidate in signatures.items():
        differences = semantic_differences(reference_signature, candidate)
        if differences:
            failures[f"semantic_{name}"] = differences

    single_name = args.single_worker.name
    single = summaries[single_name]
    for name, summary in summaries.items():
        if summary["mode"] != "parallel_full_core":
            failures[f"{name}_mode"] = summary["mode"]
        if summary["parallel_task_bodies"] != summary["tasks"]:
            failures[f"{name}_task_conservation"] = [
                summary["parallel_task_bodies"],
                summary["tasks"],
            ]
        for gate in REQUIRED_GATES:
            if summary[gate] != 1:
                failures[f"{name}_{gate}"] = summary[gate]
        for field in ZERO_ERROR_FIELDS:
            if summary[field] != 0:
                failures[f"{name}_{field}"] = summary[field]
        for field in SEMANTIC_WORKER_FIELDS:
            if summary[field] != single[field]:
                failures[f"{name}_{field}"] = [
                    single[field],
                    summary[field],
                ]

    if single["workers"] != 1 or single["parallel_max_active"] != 1:
        failures["single_worker_shape"] = [
            single["workers"],
            single["parallel_max_active"],
        ]
    if single["parallel_overlap_ticks"] != 0:
        failures["single_worker_overlap"] = single["parallel_overlap_ticks"]
    for directory in args.multi_worker:
        name = directory.name
        summary = summaries[name]
        if summary["workers"] < 2 or summary["parallel_max_active"] < 2:
            failures[f"{name}_multi_worker_shape"] = [
                summary["workers"],
                summary["parallel_max_active"],
            ]
        if summary["parallel_overlap_ticks"] == 0:
            failures[f"{name}_parallel_overlap_ticks"] = 0

    candidate_metadata = [metadata(directory) for directory in directories]
    library_hashes = {
        item["library_sha256"] for item in candidate_metadata
    }
    if len(library_hashes) != 1:
        failures["candidate_library_hashes"] = sorted(library_hashes)
    if not all(item["mapped_expected_library"] for item in candidate_metadata):
        failures["mapped_expected_library"] = candidate_metadata

    single_elapsed = result(args.single_worker)["elapsed"]
    multi_elapsed = [result(directory)["elapsed"] for directory in args.multi_worker]
    multi_mean = statistics.mean(multi_elapsed)
    output = {
        "schema": "vulkan-sim-host-multi-sm-expanded-overlap-validation-v1",
        "passed": not failures,
        "failures": failures,
        "main_reference": metadata(args.main_reference),
        "gate_off_serial_regression": gate_off_metadata,
        "inputs": candidate_metadata,
        "worker_summaries": summaries,
        "semantic_contract": {
            "strict_keys": list(STRICT_SIGNATURE_KEYS),
            "event_count_required": reference_signature["events"][0],
            "event_global_order_required": False,
            "reason": (
                "independent per-owner events may interleave differently; "
                "cycles, architectural output, aggregate statistics, and "
                "resource lifecycle remain exact"
            ),
        },
        "performance_observation": {
            "single_worker_seconds": single_elapsed,
            "multi_worker_seconds": multi_elapsed,
            "multi_worker_mean_seconds": multi_mean,
            "same_build_speedup_percent":
                (single_elapsed / multi_mean - 1.0) * 100.0,
            "host_load_sensitive": True,
        },
        "conclusion": {
            "complete_sm_pipeline_body_in_parallel_phase": True,
            "actual_worker_overlap_qualified": not any(
                "overlap" in name or "shape" in name
                for name in failures
            ),
            "causal_equivalence_qualified": not any(
                name.startswith("semantic_") for name in failures
            ),
            "default_enabled": False,
        },
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
