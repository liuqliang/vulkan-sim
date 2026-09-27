#!/usr/bin/env python3
"""Validate an observe-only multi-SM shadow run against the serial oracle."""

import argparse
import json
import pathlib

import compare_serial_runs


SHADOW_PREFIX = "VULKAN_SIM_HOST_MULTI_SM_SHADOW "
SEMANTIC_KEYS = (
    "exit_code",
    "cycles",
    "images",
    "events",
    "stats",
    "pmu",
    "finals",
    "affinity_violations",
)
INTEGER_FIELDS = {
    "schema",
    "generation",
    "report",
    "ticks",
    "sm_tasks",
    "effects",
    "icnt_full",
    "icnt_push",
    "mem_fetch_uid",
    "global_instruction_delta",
    "global_instruction_last_update",
    "non_instruction_progress",
    "coordinator_mem_fetch_uid",
    "buffer_high_watermark",
    "context_errors",
    "order_errors",
}


def shadow_lines(directory):
    return [
        line
        for line in (directory / "stdout.log").read_text(errors="replace").splitlines()
        if line.startswith(SHADOW_PREFIX)
    ]


def shadow_summary(directory):
    lines = shadow_lines(directory)
    if len(lines) != 1:
        raise ValueError(f"{directory}: expected one shadow summary, observed {len(lines)}")
    fields = dict(field.split("=", 1) for field in lines[0].split()[1:])
    for name in INTEGER_FIELDS:
        fields[name] = int(fields[name])
    return fields


def semantic_differences(reference, candidate):
    return {
        key: [reference[key], candidate[key]]
        for key in SEMANTIC_KEYS
        if reference[key] != candidate[key]
    }


def result_metadata(directory):
    result = json.loads((directory / "result.json").read_text())
    return {
        "directory": directory.name,
        "library_sha256": result["library"].get("sha256"),
        "mapped_expected_library": result["library"].get("mapped_expected"),
        "time": result.get("time"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=pathlib.Path)
    parser.add_argument("shadow", type=pathlib.Path)
    parser.add_argument("shadow_repeat", type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    baseline_signature = compare_serial_runs.signature(args.baseline)
    shadow_signature = compare_serial_runs.signature(args.shadow)
    repeat_signature = compare_serial_runs.signature(args.shadow_repeat)
    first_summary = shadow_summary(args.shadow)
    repeat_summary = shadow_summary(args.shadow_repeat)

    failures = {}
    baseline_shadow_summaries = len(shadow_lines(args.baseline))
    if baseline_shadow_summaries != 0:
        failures["gate_off_shadow_summaries"] = baseline_shadow_summaries
    for name, candidate in (
        ("baseline_vs_shadow", shadow_signature),
        ("baseline_vs_shadow_repeat", repeat_signature),
    ):
        differences = semantic_differences(baseline_signature, candidate)
        if differences:
            failures[name] = differences
    if first_summary != repeat_summary:
        failures["shadow_summary_repeat"] = [first_summary, repeat_summary]
    if first_summary["context_errors"] != 0:
        failures["context_errors"] = first_summary["context_errors"]
    if first_summary["order_errors"] != 0:
        failures["order_errors"] = first_summary["order_errors"]
    if first_summary["effects"] == 0:
        failures["effects"] = "shadow path was not exercised"
    if first_summary["mode"] != "observe_only":
        failures["mode"] = first_summary["mode"]

    output = {
        "schema": "vulkan-sim-host-multi-sm-shadow-validation-v1",
        "passed": not failures,
        "failures": failures,
        "inputs": {
            "baseline": result_metadata(args.baseline),
            "shadow": result_metadata(args.shadow),
            "shadow_repeat": result_metadata(args.shadow_repeat),
        },
        "serial_oracle": {
            key: baseline_signature[key] for key in SEMANTIC_KEYS
        },
        "shadow_summary": first_summary,
        "shadow_repeat_exact": first_summary == repeat_summary,
        "gate_off_shadow_summaries": baseline_shadow_summaries,
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
