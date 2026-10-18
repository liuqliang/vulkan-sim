#!/usr/bin/env python3
"""Validate ordered per-source ICNT descriptors and UID owner shards."""

import argparse
import json
import pathlib

import compare_serial_runs
import validate_shadow

WORKER_PREFIX = "VULKAN_SIM_HOST_MULTI_SM_WORKERS "
SHARD_PREFIX = "VULKAN_SIM_HOST_MULTI_SM_UID_OWNER_SHARDS "


def parse_summary(directory, prefix):
    lines = [
        line
        for line in (directory / "stdout.log").read_text(errors="replace").splitlines()
        if line.startswith(prefix)
    ]
    if len(lines) != 1:
        raise ValueError(f"{directory}: expected one {prefix.strip()} summary, observed {len(lines)}")
    fields = dict(field.split("=", 1) for field in lines[0].split()[1:])
    for name, value in list(fields.items()):
        if name not in ("mode", "worker_tasks"):
            fields[name] = int(value)
    if "worker_tasks" in fields:
        fields["worker_tasks"] = [int(value) for value in fields["worker_tasks"].split(",")]
    return fields


def semantic_signature(directory):
    signature = compare_serial_runs.signature(directory)
    return {key: signature[key] for key in validate_shadow.SEMANTIC_KEYS}


def validate_candidate(name, directory, baseline, failures):
    semantic = semantic_signature(directory)
    differences = validate_shadow.semantic_differences(baseline, semantic)
    if differences:
        failures[f"semantic_{name}"] = differences
    worker = parse_summary(directory, WORKER_PREFIX)
    shards = parse_summary(directory, SHARD_PREFIX)
    if worker.get("icnt_descriptors") != 1:
        failures[f"descriptor_gate_{name}"] = worker
    if (
        worker.get("icnt_capacity_queries", 0) == 0
        or worker.get("icnt_capacity_full", -1) != 0
        or worker.get("icnt_descriptor_proposals") != worker.get("icnt_capacity_queries")
        or worker.get("icnt_descriptor_commits") != worker.get("icnt_descriptor_proposals")
        or worker.get("icnt_descriptor_commit_ticks", 0) == 0
        or worker.get("icnt_descriptor_errors") != 0
    ):
        failures[f"descriptor_conservation_{name}"] = worker
    if worker.get("parallel_task_bodies") != 0 or worker.get("order_errors") != 0:
        failures[f"ordered_worker_{name}"] = worker
    if (
        shards.get("pending_memory_shards") != 16
        or shards.get("payload_shards") != 16
        or shards.get("pending_memory_routes", 0) == 0
        or shards.get("payload_routes", 0) == 0
        or shards.get("pending_memory_entries") != 0
        or shards.get("payload_entries") != 0
        or shards.get("errors") != 0
    ):
        failures[f"uid_owner_shards_{name}"] = shards
    return {"semantic": semantic, "worker": worker, "uid_owner_shards": shards}


def metadata(directory):
    result = json.loads((directory / "result.json").read_text())
    return {
        "directory": directory.name,
        "library_sha256": result["library"]["sha256"],
        "mapped_expected_library": result["library"]["mapped_expected"],
        "cycles": result["cycles"],
        "images": sorted(result["images"].values()),
        "elapsed_seconds": result["elapsed"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("primary_baseline", type=pathlib.Path)
    parser.add_argument("gate_off", type=pathlib.Path)
    parser.add_argument("primary", type=pathlib.Path)
    parser.add_argument("primary_repeat", type=pathlib.Path)
    parser.add_argument("--pair", action="append", default=[], nargs=3, metavar=("NAME", "BASELINE", "CANDIDATE"))
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    failures = {}
    primary_baseline = semantic_signature(args.primary_baseline)
    gate_off_semantic = semantic_signature(args.gate_off)
    differences = validate_shadow.semantic_differences(primary_baseline, gate_off_semantic)
    if differences:
        failures["gate_off_regression"] = differences
    gate_off_worker = parse_summary(args.gate_off, WORKER_PREFIX)
    descriptor_fields = (
        "icnt_capacity_queries",
        "icnt_capacity_full",
        "icnt_descriptor_proposals",
        "icnt_descriptor_commits",
        "icnt_descriptor_commit_ticks",
        "icnt_descriptor_errors",
    )
    if gate_off_worker.get("icnt_descriptors") != 0 or any(gate_off_worker.get(field) != 0 for field in descriptor_fields):
        failures["gate_off_descriptor_activity"] = gate_off_worker

    primary = validate_candidate("primary", args.primary, primary_baseline, failures)
    repeat = validate_candidate("primary_repeat", args.primary_repeat, primary_baseline, failures)
    if primary["worker"] != repeat["worker"]:
        failures["primary_worker_repeat"] = [primary["worker"], repeat["worker"]]
    if primary["uid_owner_shards"] != repeat["uid_owner_shards"]:
        failures["primary_shard_repeat"] = [primary["uid_owner_shards"], repeat["uid_owner_shards"]]

    pairs = {}
    inputs = {
        "primary_baseline": metadata(args.primary_baseline),
        "gate_off": metadata(args.gate_off),
        "primary": metadata(args.primary),
        "primary_repeat": metadata(args.primary_repeat),
    }
    for name, baseline_name, candidate_name in args.pair:
        baseline_directory = pathlib.Path(baseline_name)
        candidate_directory = pathlib.Path(candidate_name)
        baseline = semantic_signature(baseline_directory)
        candidate = validate_candidate(name, candidate_directory, baseline, failures)
        pairs[name] = candidate
        inputs[f"{name}_baseline"] = metadata(baseline_directory)
        inputs[name] = metadata(candidate_directory)

    output = {
        "schema": "vulkan-sim-host-multi-sm-icnt-descriptor-validation-v1",
        "passed": not failures,
        "failures": failures,
        "inputs": inputs,
        "gate_off_worker": gate_off_worker,
        "primary": primary,
        "primary_repeat_exact": primary["worker"] == repeat["worker"] and primary["uid_owner_shards"] == repeat["uid_owner_shards"],
        "pairs": pairs,
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
