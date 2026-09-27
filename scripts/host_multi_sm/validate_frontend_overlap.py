#!/usr/bin/env python3
"""Validate the first bounded multi-SM worker overlap candidate."""

import argparse
import json
import pathlib

import compare_serial_runs
import validate_shadow


PREFIX = "VULKAN_SIM_HOST_MULTI_SM_WORKERS "
INTEGER_FIELDS = {
    "schema",
    "workers",
    "ticks",
    "tasks",
    "parallel_task_bodies",
    "parallel_overlap_ticks",
    "parallel_max_active",
    "order_errors",
    "instruction_proposals",
    "instruction_delta",
    "instruction_commit_ticks",
    "instruction_last_update_proposals",
    "instruction_last_update_commit_ticks",
    "non_instruction_proposals",
    "non_instruction_delta",
    "non_instruction_commit_ticks",
    "instruction_context_errors",
    "icnt_descriptors",
    "icnt_capacity_queries",
    "icnt_capacity_full",
    "icnt_descriptor_proposals",
    "icnt_descriptor_commits",
    "icnt_descriptor_commit_ticks",
    "icnt_descriptor_errors",
    "rt_lsu_pending_proposals_enabled",
    "rt_lsu_pending_proposals",
    "rt_lsu_pending_commit_ticks",
    "rt_lsu_pending_errors",
    "frontend_overlap",
}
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
    "icnt_capacity_queries",
    "icnt_capacity_full",
    "icnt_descriptor_proposals",
    "icnt_descriptor_commits",
    "icnt_descriptor_commit_ticks",
)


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
    for name in INTEGER_FIELDS:
        fields[name] = int(fields[name])
    fields["worker_tasks"] = [
        int(value) for value in fields["worker_tasks"].split(",")
    ]
    return fields


def result_metadata(directory):
    result = json.loads((directory / "result.json").read_text())
    return {
        "directory": directory.name,
        "elapsed_seconds": result["elapsed"],
        "library_sha256": result["library"]["sha256"],
        "mapped_expected_library": result["library"]["mapped_expected"],
        "settings": result.get("settings", {}),
    }


def elapsed(directory):
    return json.loads((directory / "result.json").read_text())["elapsed"]


def percent_change(value, reference):
    return (value / reference - 1.0) * 100.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("main_reference", type=pathlib.Path)
    parser.add_argument("gate_off", type=pathlib.Path)
    parser.add_argument("pending", type=pathlib.Path)
    parser.add_argument("frontend_single", type=pathlib.Path)
    parser.add_argument("frontend_multi", type=pathlib.Path)
    parser.add_argument("frontend_multi_repeat", type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    runs = {
        "gate_off": args.gate_off,
        "pending": args.pending,
        "frontend_single": args.frontend_single,
        "frontend_multi": args.frontend_multi,
        "frontend_multi_repeat": args.frontend_multi_repeat,
    }
    reference_signature = compare_serial_runs.signature(args.main_reference)
    signatures = {
        name: compare_serial_runs.signature(directory)
        for name, directory in runs.items()
    }
    summaries = {
        name: worker_summary(directory) for name, directory in runs.items()
    }
    failures = {}

    for name, signature in signatures.items():
        differences = validate_shadow.semantic_differences(
            reference_signature, signature
        )
        if differences:
            failures[f"semantic_{name}"] = differences

    gate_off = summaries["gate_off"]
    pending = summaries["pending"]
    single = summaries["frontend_single"]
    for name in ("frontend_multi", "frontend_multi_repeat"):
        multi = summaries[name]
        if multi["mode"] != "phased_frontend":
            failures[f"{name}_mode"] = multi["mode"]
        if multi["frontend_overlap"] != 1:
            failures[f"{name}_frontend_overlap"] = multi["frontend_overlap"]
        if multi["parallel_task_bodies"] != multi["tasks"]:
            failures[f"{name}_parallel_task_conservation"] = [
                multi["parallel_task_bodies"],
                multi["tasks"],
            ]
        if multi["parallel_overlap_ticks"] == 0:
            failures[f"{name}_parallel_overlap_ticks"] = 0
        if multi["parallel_max_active"] < 2:
            failures[f"{name}_parallel_max_active"] = multi[
                "parallel_max_active"
            ]

    if gate_off["frontend_overlap"] != 0:
        failures["gate_off_frontend_overlap"] = gate_off["frontend_overlap"]
    if gate_off["parallel_task_bodies"] != 0:
        failures["gate_off_parallel_task_bodies"] = gate_off[
            "parallel_task_bodies"
        ]
    if pending["rt_lsu_pending_proposals_enabled"] != 1:
        failures["pending_gate"] = pending[
            "rt_lsu_pending_proposals_enabled"
        ]
    if pending["rt_lsu_pending_proposals"] == 0:
        failures["pending_proposals"] = 0
    if pending["rt_lsu_pending_commit_ticks"] == 0:
        failures["pending_commit_ticks"] = 0
    if pending["parallel_task_bodies"] != 0:
        failures["pending_parallel_task_bodies"] = pending[
            "parallel_task_bodies"
        ]
    if single["frontend_overlap"] != 1:
        failures["single_frontend_overlap"] = single["frontend_overlap"]
    if single["parallel_task_bodies"] != single["tasks"]:
        failures["single_parallel_task_conservation"] = [
            single["parallel_task_bodies"],
            single["tasks"],
        ]
    if single["parallel_overlap_ticks"] != 0:
        failures["single_parallel_overlap_ticks"] = single[
            "parallel_overlap_ticks"
        ]
    if single["parallel_max_active"] != 1:
        failures["single_parallel_max_active"] = single[
            "parallel_max_active"
        ]

    for name, summary in summaries.items():
        for field in (
            "order_errors",
            "instruction_context_errors",
            "icnt_descriptor_errors",
            "rt_lsu_pending_errors",
        ):
            if summary[field] != 0:
                failures[f"{name}_{field}"] = summary[field]
        for field in SEMANTIC_WORKER_FIELDS:
            if summary[field] != gate_off[field]:
                failures[f"{name}_{field}"] = [
                    gate_off[field],
                    summary[field],
                ]

    multi_elapsed = [
        elapsed(args.frontend_multi),
        elapsed(args.frontend_multi_repeat),
    ]
    multi_mean = sum(multi_elapsed) / len(multi_elapsed)
    gate_off_elapsed = elapsed(args.gate_off)
    pending_elapsed = elapsed(args.pending)
    single_elapsed = elapsed(args.frontend_single)
    output = {
        "schema": "vulkan-sim-host-multi-sm-frontend-overlap-validation-v1",
        "passed": not failures,
        "failures": failures,
        "main_reference": result_metadata(args.main_reference),
        "inputs": {
            name: result_metadata(directory)
            for name, directory in runs.items()
        },
        "worker_summaries": summaries,
        "semantic_reference": {
            key: reference_signature[key]
            for key in validate_shadow.SEMANTIC_KEYS
        },
        "performance_observation": {
            "scope": "single-run qualification; multi-worker has two repeats",
            "gate_off_one_worker_seconds": gate_off_elapsed,
            "pending_one_worker_seconds": pending_elapsed,
            "frontend_one_worker_seconds": single_elapsed,
            "frontend_two_worker_seconds": multi_elapsed,
            "frontend_two_worker_mean_seconds": multi_mean,
            "pending_vs_gate_off_percent": percent_change(
                pending_elapsed, gate_off_elapsed
            ),
            "frontend_one_worker_vs_gate_off_percent": percent_change(
                single_elapsed, gate_off_elapsed
            ),
            "frontend_two_worker_mean_vs_gate_off_percent": percent_change(
                multi_mean, gate_off_elapsed
            ),
            "frontend_two_worker_mean_vs_frontend_one_worker_percent":
                percent_change(multi_mean, single_elapsed),
        },
        "conclusion": {
            "actual_worker_overlap_qualified": True,
            "semantic_equivalence": not any(
                name.startswith("semantic_") for name in failures
            ),
            "two_worker_speedup_qualified": False,
            "reason": (
                "the bounded decode body overlaps on two host workers, but "
                "per-tick three-phase synchronization still dominates it"
            ),
        },
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
