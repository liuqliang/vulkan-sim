#!/usr/bin/env python3
"""Validate that mem_fetch UID magnitude/order is observation-only."""

import argparse
import json
import pathlib

import compare_serial_runs


PREFIX = "VULKAN_SIM_HOST_MULTI_SM_RELAXED_UID "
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


def summary(directory):
    lines = [
        line
        for line in (directory / "stdout.log").read_text(
            errors="replace"
        ).splitlines()
        if line.startswith(PREFIX)
    ]
    if len(lines) != 1:
        raise ValueError(
            f"{directory}: expected one relaxed-UID summary, got {len(lines)}"
        )
    fields = dict(field.split("=", 1) for field in lines[0].split()[1:])
    for field in ("schema", "allocations", "descents", "zero_uid_errors"):
        fields[field] = int(fields[field])
    return fields


def differences(reference, candidate):
    return {
        key: [reference[key], candidate[key]]
        for key in SEMANTIC_KEYS
        if reference[key] != candidate[key]
    }


def metadata(directory):
    result = json.loads((directory / "result.json").read_text())
    return {
        "directory": directory.name,
        "library_sha256": result["library"].get("sha256"),
        "mapped_expected_library": result["library"].get("mapped_expected"),
        "cycles": result.get("cycles"),
        "images": sorted(result.get("images", {}).values()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("legacy_primary", type=pathlib.Path)
    parser.add_argument("new_gate_off", type=pathlib.Path)
    parser.add_argument("primary", type=pathlib.Path)
    parser.add_argument("primary_repeat", type=pathlib.Path)
    parser.add_argument("legacy_alternate", type=pathlib.Path)
    parser.add_argument("alternate", type=pathlib.Path)
    parser.add_argument("legacy_booksim", type=pathlib.Path)
    parser.add_argument("booksim", type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    directories = {
        name: getattr(args, name)
        for name in (
            "legacy_primary",
            "new_gate_off",
            "primary",
            "primary_repeat",
            "legacy_alternate",
            "alternate",
            "legacy_booksim",
            "booksim",
        )
    }
    signatures = {
        name: compare_serial_runs.signature(directory)
        for name, directory in directories.items()
    }
    failures = {}
    comparisons = (
        ("gate_off_regression", "legacy_primary", "new_gate_off"),
        ("primary", "new_gate_off", "primary"),
        ("primary_repeat", "primary", "primary_repeat"),
        ("alternate_storage", "legacy_alternate", "alternate"),
        ("booksim", "legacy_booksim", "booksim"),
    )
    for label, reference, candidate in comparisons:
        mismatch = differences(signatures[reference], signatures[candidate])
        if mismatch:
            failures[label] = mismatch

    if any(
        line.startswith(PREFIX)
        for line in (args.new_gate_off / "stdout.log").read_text(
            errors="replace"
        ).splitlines()
    ):
        failures["gate_off_summary"] = "unexpected relaxed-UID report"

    summaries = {
        name: summary(directories[name])
        for name in ("primary", "primary_repeat", "alternate", "booksim")
    }
    for name, fields in summaries.items():
        if fields["mode"] != "identity_only_permutation":
            failures[f"mode_{name}"] = fields["mode"]
        if fields["allocations"] == 0 or fields["descents"] == 0:
            failures[f"permutation_coverage_{name}"] = fields
        if fields["zero_uid_errors"] != 0:
            failures[f"zero_uid_{name}"] = fields["zero_uid_errors"]
    if summaries["primary"] != summaries["primary_repeat"]:
        failures["primary_summary_repeat"] = [
            summaries["primary"],
            summaries["primary_repeat"],
        ]

    output = {
        "schema": "vulkan-sim-host-multi-sm-causal-uid-validation-v1",
        "passed": not failures,
        "failures": failures,
        "inputs": {
            name: metadata(directory)
            for name, directory in directories.items()
        },
        "comparisons": [label for label, _, _ in comparisons],
        "summaries": summaries,
        "causal_contract": {
            "preserved": [
                "nonzero uniqueness",
                "request/response identity correspondence",
                "modeled cycles",
                "functional image",
                "selected semantic event order",
                "ordinary statistics",
                "resource conservation",
            ],
            "relaxed": [
                "UID numeric magnitude",
                "UID monotonic allocation order",
            ],
        },
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
