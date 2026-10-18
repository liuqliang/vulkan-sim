#!/usr/bin/env python3
"""Validate an owner-sharded continuation dispatcher against the old build."""

import argparse
import hashlib
import json
import pathlib

import compare_serial_runs
import validate_shadow


DISPATCHER_PREFIXES = (
    "RTCORE_SHADER_CONTINUATION_",
    "RTCORE_RESIDENT_DISPATCH_",
    "RTCORE_KHR_DISPATCH_",
    "RTCORE_KHR_CCS_OWNER_",
    "RTCORE_KHR_RECURSIVE_TRACE_",
    "RTCORE_KHR_PARTIAL_SHADER_RETURN_",
    "RTCORE_KHR_SHADER_RETURN_",
)

BALANCED_EVENTS = (
    "RTCORE_SHADER_CONTINUATION_DIRECT_CALLSHADER_ACTION",
    "RTCORE_SHADER_CONTINUATION_CALL_FRAME_LAUNCH",
    "RTCORE_SHADER_CONTINUATION_CALL_FRAME_RETURN",
    "RTCORE_RESIDENT_DISPATCH_ENTRY_VALIDATE",
    "RTCORE_RESIDENT_DISPATCH_FRAME_RETURN",
)


def dispatcher_signature(directory):
    digest = hashlib.sha256()
    kinds = {}
    count = 0
    for line in (directory / "stdout.log").open("rb"):
        words = line.split(None, 2)
        if len(words) < 2 or words[0] != b"GPGPU-Sim":
            continue
        event = words[1].decode(errors="replace")
        if not event.startswith(DISPATCHER_PREFIXES):
            continue
        digest.update(line)
        kinds[event] = kinds.get(event, 0) + 1
        count += 1
    return {
        "count": count,
        "sha256": digest.hexdigest(),
        "kind_counts": dict(sorted(kinds.items())),
    }


def input_metadata(directory):
    result = json.loads((directory / "result.json").read_text())
    return {
        "directory": directory.name,
        "library_sha256": result["library"].get("sha256"),
        "mapped_expected_library": result["library"].get("mapped_expected"),
        "cycles": result.get("cycles"),
        "image_sha256": sorted(result.get("images", {}).values()),
        "time": result.get("time"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old_serial", type=pathlib.Path)
    parser.add_argument("sharded_serial", type=pathlib.Path)
    parser.add_argument("sharded_shadow", type=pathlib.Path)
    parser.add_argument("sharded_shadow_repeat", type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    directories = {
        "old_serial": args.old_serial,
        "sharded_serial": args.sharded_serial,
        "sharded_shadow": args.sharded_shadow,
        "sharded_shadow_repeat": args.sharded_shadow_repeat,
    }
    semantic = {
        name: compare_serial_runs.signature(directory)
        for name, directory in directories.items()
    }
    dispatcher = {
        name: dispatcher_signature(directory)
        for name, directory in directories.items()
    }
    failures = {}

    old_semantic = semantic["old_serial"]
    for name in (
        "sharded_serial",
        "sharded_shadow",
        "sharded_shadow_repeat",
    ):
        differences = validate_shadow.semantic_differences(
            old_semantic, semantic[name]
        )
        if differences:
            failures[f"old_serial_vs_{name}"] = differences

    old_dispatcher = dispatcher["old_serial"]
    if old_dispatcher["count"] == 0:
        failures["dispatcher_path"] = "dispatcher path was not exercised"
    for name in (
        "sharded_serial",
        "sharded_shadow",
        "sharded_shadow_repeat",
    ):
        if dispatcher[name] != old_dispatcher:
            failures[f"dispatcher_trace_vs_{name}"] = {
                "old_serial": old_dispatcher,
                name: dispatcher[name],
            }

    balanced_counts = {
        name: old_dispatcher["kind_counts"].get(name, 0)
        for name in BALANCED_EVENTS
    }
    if len(set(balanced_counts.values())) != 1 or not next(
        iter(balanced_counts.values()), 0
    ):
        failures["dispatcher_lifecycle_balance"] = balanced_counts

    if validate_shadow.shadow_lines(args.sharded_serial):
        failures["serial_gate_off"] = "unexpected shadow summary"
    first_shadow = validate_shadow.shadow_summary(args.sharded_shadow)
    repeat_shadow = validate_shadow.shadow_summary(args.sharded_shadow_repeat)
    if first_shadow != repeat_shadow:
        failures["shadow_repeat"] = [first_shadow, repeat_shadow]
    if first_shadow["context_errors"] or first_shadow["order_errors"]:
        failures["shadow_errors"] = {
            "context_errors": first_shadow["context_errors"],
            "order_errors": first_shadow["order_errors"],
        }
    if first_shadow["effects"] == 0:
        failures["shadow_effects"] = "shadow path was not exercised"

    output = {
        "schema": "vulkan-sim-host-multi-sm-owner-shard-validation-v1",
        "passed": not failures,
        "failures": failures,
        "inputs": {
            name: input_metadata(directory)
            for name, directory in directories.items()
        },
        "semantic_oracle": {
            key: old_semantic[key] for key in validate_shadow.SEMANTIC_KEYS
        },
        "dispatcher_trace": old_dispatcher,
        "dispatcher_lifecycle_balance": balanced_counts,
        "shadow_summary": first_shadow,
        "shadow_repeat_exact": first_shadow == repeat_shadow,
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
