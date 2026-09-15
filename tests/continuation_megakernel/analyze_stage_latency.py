#!/usr/bin/env python3
"""Summarize detached-continuation lifecycle timestamp events.

The simulator keeps only fixed per-task timestamp state and writes one compact
event at each architectural boundary.  This tool reconstructs exact samples
offline, so percentile reporting does not add an unbounded runtime record to
the simulated hardware model.
"""

import argparse
import json
import math
import re
import sys
from collections import defaultdict


PREFIX = "GPGPU-Sim RTCORE_DETACHED_STAGE_TIMESTAMP "
FIELD = re.compile(r"([a-z_]+)=([^ ]+)")


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def summary(values):
    if not values:
        return {"count": 0, "min": None, "mean": None,
                "p50": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values),
    }


def parse(paths):
    rounds = {}
    duplicates = 0
    for path in paths:
        stream = sys.stdin if path == "-" else open(path, encoding="utf-8",
                                                     errors="replace")
        try:
            for line in stream:
                marker = line.find(PREFIX)
                if marker < 0:
                    continue
                fields = dict(FIELD.findall(line[marker + len(PREFIX):]))
                required = ("sm", "kernel_uid", "logical_task",
                            "boundary_slot", "handoff_round", "phase",
                            "cycle")
                if any(name not in fields for name in required):
                    continue
                key = tuple(int(fields[name], 0) for name in required[:5])
                record = rounds.setdefault(key, {"handoff_kind": None,
                                                  "phases": {}})
                kind = fields.get("handoff_kind")
                if kind and kind != "return":
                    record["handoff_kind"] = kind
                phase = fields["phase"]
                if phase in record["phases"]:
                    duplicates += 1
                    continue
                record["phases"][phase] = int(fields["cycle"], 0)
        finally:
            if stream is not sys.stdin:
                stream.close()
    return rounds, duplicates


def add_sample(samples, stage, group, value):
    if value < 0:
        return False
    samples[stage]["all"].append(value)
    samples[stage][group].append(value)
    return True


def analyze(rounds):
    samples = defaultdict(lambda: defaultdict(list))
    invalid_order = 0
    incomplete = defaultdict(int)

    by_task = defaultdict(dict)
    for key, record in rounds.items():
        sm, kernel_uid, logical_task, boundary_slot, handoff_round = key
        task = (sm, kernel_uid, logical_task, boundary_slot)
        by_task[task][handoff_round] = record

        phase = record["phases"]
        group = "initial" if handoff_round == 1 else "subsequent"
        pairs = [
            ("rt_admission_wait", "rt_submit_ready", "rt_enqueue"),
            ("rt_service", "rt_enqueue", "rt_boundary_ready"),
            ("boundary_to_service_segment", "rt_boundary_ready",
             "rt_service_segment_start"),
            ("service_segment_to_shader_dispatch",
             "rt_service_segment_start", "shader_dispatch"),
            ("boundary_to_parent_frame_restore", "rt_boundary_ready",
             "trace_restore_complete"),
        ]
        if record["handoff_kind"] == "new_trace":
            pairs.extend((
                ("trace_save", "trace_save_begin", "trace_save_complete"),
                ("save_complete_to_submit_ready", "trace_save_complete",
                 "rt_submit_ready"),
            ))
        for stage, start, end in pairs:
            if start in phase and end in phase:
                if not add_sample(samples, stage, group,
                                  phase[end] - phase[start]):
                    invalid_order += 1
            elif start in phase or end in phase:
                incomplete[stage] += 1

    for task_rounds in by_task.values():
        for handoff_round, current in task_rounds.items():
            following = task_rounds.get(handoff_round + 1)
            if following is None:
                continue
            current_phase = current["phases"]
            next_phase = following["phases"]
            if "rt_boundary_ready" not in current_phase:
                incomplete["boundary_to_next_enqueue"] += 1
                continue
            boundary = current_phase["rt_boundary_ready"]
            if "rt_enqueue" in next_phase:
                if not add_sample(samples, "boundary_to_next_enqueue",
                                  "post_initial",
                                  next_phase["rt_enqueue"] - boundary):
                    invalid_order += 1
            else:
                incomplete["boundary_to_next_enqueue"] += 1

            # A new TraceRay first enters trace-save; a traversal resubmit has
            # no frame save and reaches the RT submit instruction directly.
            action = next_phase.get("trace_save_begin",
                                    next_phase.get("rt_submit_ready"))
            dispatch = current_phase.get("shader_dispatch")
            if dispatch is None or action is None:
                incomplete["shader_to_next_rt_action_start"] += 1
            elif not add_sample(samples, "shader_to_next_rt_action_start",
                                "post_initial", action - dispatch):
                invalid_order += 1
            for stage, endpoint in (
                    ("shader_to_next_submit_ready", "rt_submit_ready"),
                    ("shader_to_next_enqueue", "rt_enqueue")):
                end = next_phase.get(endpoint)
                if dispatch is None or end is None:
                    incomplete[stage] += 1
                elif not add_sample(samples, stage, "post_initial",
                                    end - dispatch):
                    invalid_order += 1

            # Parent-frame restoration is not the universal shader entry for
            # AnyHit/Intersection.  Report its post-restore software tail only
            # for rounds where that architectural event actually exists.
            restore = current_phase.get("trace_restore_complete")
            if restore is not None and action is not None:
                if not add_sample(samples, "post_parent_restore_to_next_rt",
                                  "post_initial", action - restore):
                    invalid_order += 1

    result = {}
    for stage in sorted(samples):
        result[stage] = {group: summary(values)
                         for group, values in sorted(samples[stage].items())}
    return {
        "round_records": len(rounds),
        "task_records": len(by_task),
        "invalid_order_samples": invalid_order,
        "incomplete_endpoint_counts": dict(sorted(incomplete.items())),
        "stages": result,
    }


def print_human(result):
    print("stage group count min mean p50 p95 max")
    for stage, groups in result["stages"].items():
        for group, stats in groups.items():
            mean = "-" if stats["mean"] is None else f'{stats["mean"]:.1f}'
            values = [stats[name] if stats[name] is not None else "-"
                      for name in ("count", "min")]
            values.extend([mean])
            values.extend(stats[name] if stats[name] is not None else "-"
                          for name in ("p50", "p95", "max"))
            print(stage, group, *values)
    print("round_records", result["round_records"])
    print("task_records", result["task_records"])
    print("invalid_order_samples", result["invalid_order_samples"])
    print("incomplete_endpoint_counts",
          json.dumps(result["incomplete_endpoint_counts"], sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", help="simulator log(s), or -")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rounds, duplicates = parse(args.logs)
    result = analyze(rounds)
    result["duplicate_phase_events"] = duplicates
    if args.json:
        json.dump(result, sys.stdout, indent=2, sort_keys=True)
        print()
    else:
        print_human(result)
        print("duplicate_phase_events", duplicates)


if __name__ == "__main__":
    main()
