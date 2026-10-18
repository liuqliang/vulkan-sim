#!/usr/bin/env python3
"""Validate the first persistent multi-SM worker bring-up."""

import argparse
import json
import pathlib

import compare_serial_runs
import validate_owner_shard
import validate_shadow


WORKER_PREFIX = "VULKAN_SIM_HOST_MULTI_SM_WORKERS "


def worker_lines(directory):
    return [
        line
        for line in (directory / "stdout.log").read_text(
            errors="replace"
        ).splitlines()
        if line.startswith(WORKER_PREFIX)
    ]


def worker_summary(directory):
    lines = worker_lines(directory)
    if len(lines) != 1:
        raise ValueError(
            f"{directory}: expected one worker summary, observed {len(lines)}"
        )
    fields = dict(field.split("=", 1) for field in lines[0].split()[1:])
    for name in (
        "schema",
        "workers",
        "ticks",
        "tasks",
        "parallel_task_bodies",
        "order_errors",
    ):
        fields[name] = int(fields[name])
    for name in (
        "instruction_proposals",
        "instruction_delta",
        "instruction_commit_ticks",
        "instruction_context_errors",
        "instruction_last_update_proposals",
        "instruction_last_update_commit_ticks",
        "non_instruction_proposals",
        "non_instruction_delta",
        "non_instruction_commit_ticks",
    ):
        if name in fields:
            fields[name] = int(fields[name])
    fields["worker_tasks"] = [
        int(value) for value in fields["worker_tasks"].split(",")
    ]
    return fields


def validate_worker_summary(
    name,
    summary,
    failures,
    minimum_workers=1,
    require_instruction_commit=False,
    require_observation_commit=False,
):
    if summary["mode"] != "ordered_turn" or summary["workers"] < minimum_workers:
        failures[f"worker_mode_{name}"] = summary
    if summary["parallel_task_bodies"] != 0 or summary["order_errors"] != 0:
        failures[f"ordered_turn_{name}"] = summary
    if len(summary["worker_tasks"]) != summary["workers"] or any(
        count == 0 for count in summary["worker_tasks"]
    ):
        failures[f"worker_task_distribution_{name}"] = summary["worker_tasks"]
    if sum(summary["worker_tasks"]) != summary["tasks"]:
        failures[f"worker_task_conservation_{name}"] = {
            "worker_tasks": summary["worker_tasks"],
            "tasks": summary["tasks"],
        }
    if require_instruction_commit:
        instruction_fields = (
            "instruction_proposals",
            "instruction_delta",
            "instruction_commit_ticks",
            "instruction_context_errors",
        )
        missing = [field for field in instruction_fields if field not in summary]
        if missing:
            failures[f"instruction_commit_fields_{name}"] = missing
        elif (
            summary["instruction_proposals"] == 0
            or summary["instruction_delta"] == 0
            or summary["instruction_commit_ticks"] == 0
            or summary["instruction_context_errors"] != 0
        ):
            failures[f"instruction_commit_{name}"] = {
                field: summary[field] for field in instruction_fields
            }
    if require_observation_commit:
        observation_fields = (
            "instruction_last_update_proposals",
            "instruction_last_update_commit_ticks",
            "non_instruction_proposals",
            "non_instruction_delta",
            "non_instruction_commit_ticks",
        )
        missing = [field for field in observation_fields if field not in summary]
        if missing:
            failures[f"observation_commit_fields_{name}"] = missing
        elif any(summary[field] == 0 for field in observation_fields):
            failures[f"observation_commit_{name}"] = {
                field: summary[field] for field in observation_fields
            }
        elif summary["non_instruction_proposals"] != summary[
            "non_instruction_delta"
        ]:
            failures[f"non_instruction_conservation_{name}"] = {
                "proposals": summary["non_instruction_proposals"],
                "delta": summary["non_instruction_delta"],
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old_serial", type=pathlib.Path)
    parser.add_argument("new_serial", type=pathlib.Path)
    parser.add_argument("worker", type=pathlib.Path)
    parser.add_argument("worker_repeat", type=pathlib.Path)
    parser.add_argument("shadow_reference", type=pathlib.Path)
    parser.add_argument("worker_shadow", type=pathlib.Path)
    parser.add_argument(
        "--pair",
        action="append",
        default=[],
        nargs=3,
        metavar=("NAME", "SERIAL", "WORKER"),
        help="additional gate-off/gate-on qualification pair",
    )
    parser.add_argument(
        "--require-instruction-commit",
        action="store_true",
        help="require worker-local gpu_sim_insn proposals and coordinator commits",
    )
    parser.add_argument(
        "--require-observation-commit",
        action="store_true",
        help="require instruction-last-update and non-instruction progress commits",
    )
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    directories = {
        "old_serial": args.old_serial,
        "new_serial": args.new_serial,
        "worker": args.worker,
        "worker_repeat": args.worker_repeat,
        "shadow_reference": args.shadow_reference,
        "worker_shadow": args.worker_shadow,
    }
    semantic = {
        name: compare_serial_runs.signature(directory)
        for name, directory in directories.items()
    }
    dispatcher = {
        name: validate_owner_shard.dispatcher_signature(directory)
        for name, directory in directories.items()
    }
    failures = {}

    old_semantic = semantic["old_serial"]
    old_dispatcher = dispatcher["old_serial"]
    for name in directories:
        if name == "old_serial":
            continue
        differences = validate_shadow.semantic_differences(
            old_semantic, semantic[name]
        )
        if differences:
            failures[f"semantic_vs_{name}"] = differences
        if dispatcher[name] != old_dispatcher:
            failures[f"dispatcher_vs_{name}"] = {
                "old_serial": old_dispatcher,
                name: dispatcher[name],
            }

    for name in ("old_serial", "new_serial", "shadow_reference"):
        if worker_lines(directories[name]):
            failures[f"gate_off_{name}"] = "unexpected worker summary"

    worker = worker_summary(args.worker)
    worker_repeat = worker_summary(args.worker_repeat)
    worker_shadow = worker_summary(args.worker_shadow)
    if worker != worker_repeat or worker != worker_shadow:
        failures["worker_summary_repeat"] = {
            "worker": worker,
            "worker_repeat": worker_repeat,
            "worker_shadow": worker_shadow,
        }
    validate_worker_summary(
        "primary",
        worker,
        failures,
        minimum_workers=2,
        require_instruction_commit=args.require_instruction_commit,
        require_observation_commit=args.require_observation_commit,
    )

    shadow_reference = validate_shadow.shadow_summary(args.shadow_reference)
    worker_shadow_summary = validate_shadow.shadow_summary(args.worker_shadow)
    if worker_shadow_summary != shadow_reference:
        failures["worker_shadow"] = {
            "reference": shadow_reference,
            "worker": worker_shadow_summary,
        }
    if (
        args.require_instruction_commit
        and worker.get("instruction_proposals")
        != worker_shadow_summary["global_instruction_delta"]
    ):
        failures["instruction_shadow_count"] = {
            "worker_instruction_proposals": worker.get(
                "instruction_proposals"
            ),
            "shadow_global_instruction_delta": worker_shadow_summary[
                "global_instruction_delta"
            ],
        }
    if args.require_observation_commit:
        observation_pairs = {
            "instruction_last_update": (
                worker.get("instruction_last_update_proposals"),
                worker_shadow_summary["global_instruction_last_update"],
            ),
            "non_instruction_progress": (
                worker.get("non_instruction_proposals"),
                worker_shadow_summary["non_instruction_progress"],
            ),
        }
        mismatches = {
            name: {"worker": values[0], "shadow": values[1]}
            for name, values in observation_pairs.items()
            if values[0] != values[1]
        }
        if mismatches:
            failures["observation_shadow_counts"] = mismatches

    additional_pairs = {}
    for name, serial_name, worker_name in args.pair:
        serial_directory = pathlib.Path(serial_name)
        worker_directory = pathlib.Path(worker_name)
        if worker_lines(serial_directory):
            failures[f"gate_off_pair_{name}"] = "unexpected worker summary"
        pair_worker = worker_summary(worker_directory)
        validate_worker_summary(
            name,
            pair_worker,
            failures,
            require_instruction_commit=args.require_instruction_commit,
            require_observation_commit=args.require_observation_commit,
        )
        serial_semantic = compare_serial_runs.signature(serial_directory)
        worker_semantic = compare_serial_runs.signature(worker_directory)
        differences = validate_shadow.semantic_differences(
            serial_semantic, worker_semantic
        )
        if differences:
            failures[f"semantic_pair_{name}"] = differences
        serial_dispatcher = validate_owner_shard.dispatcher_signature(
            serial_directory
        )
        worker_dispatcher = validate_owner_shard.dispatcher_signature(
            worker_directory
        )
        if serial_dispatcher != worker_dispatcher:
            failures[f"dispatcher_pair_{name}"] = {
                "serial": serial_dispatcher,
                "worker": worker_dispatcher,
            }
        additional_pairs[name] = {
            "serial": validate_owner_shard.input_metadata(serial_directory),
            "worker": validate_owner_shard.input_metadata(worker_directory),
            "semantic_exact": not differences,
            "dispatcher_exact": serial_dispatcher == worker_dispatcher,
            "worker_summary": pair_worker,
        }

    output = {
        "schema": (
            "vulkan-sim-host-multi-sm-observation-commit-validation-v1"
            if args.require_observation_commit
            else (
                "vulkan-sim-host-multi-sm-instruction-commit-validation-v1"
                if args.require_instruction_commit
                else "vulkan-sim-host-multi-sm-ordered-workers-validation-v1"
            )
        ),
        "passed": not failures,
        "failures": failures,
        "inputs": {
            name: validate_owner_shard.input_metadata(directory)
            for name, directory in directories.items()
        },
        "semantic_oracle": {
            key: old_semantic[key] for key in validate_shadow.SEMANTIC_KEYS
        },
        "dispatcher_trace": old_dispatcher,
        "worker_summary": worker,
        "worker_repeat_exact": worker == worker_repeat,
        "worker_shadow_summary": worker_shadow_summary,
        "worker_shadow_exact": worker_shadow_summary == shadow_reference,
        "instruction_commit_required": args.require_instruction_commit,
        "observation_commit_required": args.require_observation_commit,
        "additional_pairs": additional_pairs,
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
