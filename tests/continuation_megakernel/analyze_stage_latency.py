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
                                                  "submit_pc": None,
                                                  "phases": {},
                                                  "shader_calls": []})
                kind = fields.get("handoff_kind")
                if kind and kind != "return":
                    record["handoff_kind"] = kind
                phase = fields["phase"]
                if "submit_pc" in fields:
                    record["submit_pc"] = int(fields["submit_pc"], 0)
                if phase == "shader_call":
                    stage = fields.get("stage")
                    mask = int(fields.get("lane_mask", "0"), 0)
                    if stage and mask:
                        record["shader_calls"].append({
                            "stage": stage,
                            "lane_mask": mask,
                            "cycle": int(fields["cycle"], 0),
                        })
                    continue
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
    rt_service_splits = {
        "handoff_kind": defaultdict(list),
        "return_stage_set": defaultdict(list),
        "round_group_return_stage_set": defaultdict(list),
        "return_stage_presence": defaultdict(list),
        "submit_pc": defaultdict(list),
    }
    transition_splits = {
        "boundary_to_next_enqueue_by_return_stage_set": defaultdict(list),
        "shader_to_next_enqueue_by_return_stage_set": defaultdict(list),
        "shader_to_next_enqueue_by_next_handoff_kind": defaultdict(list),
    }
    stage_call_counts = defaultdict(int)
    stage_active_lane_calls = defaultdict(int)
    round_details = []
    invalid_order = 0
    incomplete = defaultdict(int)

    by_task = defaultdict(dict)
    for key, record in rounds.items():
        sm, kernel_uid, logical_task, boundary_slot, handoff_round = key
        task = (sm, kernel_uid, logical_task, boundary_slot)
        by_task[task][handoff_round] = record

        phase = record["phases"]
        group = "initial" if handoff_round == 1 else "subsequent"
        calls = record.get("shader_calls", [])
        stages_present = sorted({call["stage"] for call in calls})
        stage_set = "+".join(stages_present) if stages_present else "unknown"
        kind = record.get("handoff_kind") or "unknown"
        submit_pc = record.get("submit_pc")
        submit_pc_key = hex(submit_pc) if submit_pc is not None else "unknown"
        for call in calls:
            stage_call_counts[call["stage"]] += 1
            stage_active_lane_calls[call["stage"]] += (
                call["lane_mask"].bit_count())
        if "rt_enqueue" in phase and "rt_boundary_ready" in phase:
            rt_cycles = phase["rt_boundary_ready"] - phase["rt_enqueue"]
            if rt_cycles >= 0:
                rt_service_splits["handoff_kind"][kind].append(rt_cycles)
                rt_service_splits["return_stage_set"][stage_set].append(
                    rt_cycles)
                rt_service_splits["round_group_return_stage_set"][
                    group + ":" + stage_set].append(rt_cycles)
                rt_service_splits["submit_pc"][submit_pc_key].append(
                    rt_cycles)
                for stage in stages_present:
                    rt_service_splits["return_stage_presence"][stage].append(
                        rt_cycles)
                round_details.append({
                    "sm": sm,
                    "kernel_uid": kernel_uid,
                    "logical_task": logical_task,
                    "handoff_round": handoff_round,
                    "round_group": group,
                    "handoff_kind": kind,
                    "submit_pc": submit_pc_key,
                    "rt_service_cycles": rt_cycles,
                    "return_stage_set": stage_set,
                    "shader_calls": len(calls),
                })
        pairs = [
            ("rt_admission_wait", "rt_submit_ready", "rt_enqueue"),
            ("rt_service", "rt_enqueue", "rt_boundary_ready"),
            ("boundary_to_service_segment", "rt_boundary_ready",
             "rt_service_segment_start"),
            ("service_segment_to_shader_dispatch",
             "rt_service_segment_start", "shader_dispatch"),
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
        # A service callback can resume traversal without restoring the parent
        # frame.  Missing trace_restore_complete is not an incomplete round.
        if "trace_restore_complete" in phase:
            if "rt_boundary_ready" in phase:
                if not add_sample(samples, "boundary_to_parent_frame_restore",
                                  group, phase["trace_restore_complete"] -
                                  phase["rt_boundary_ready"]):
                    invalid_order += 1
            else:
                incomplete["boundary_to_parent_frame_restore"] += 1

    for task_rounds in by_task.values():
        for handoff_round, current in task_rounds.items():
            following = task_rounds.get(handoff_round + 1)
            if following is None:
                continue
            current_phase = current["phases"]
            next_phase = following["phases"]
            current_stage_set = "+".join(sorted({call["stage"] for call in
                                                  current.get("shader_calls", [])}))
            if not current_stage_set:
                current_stage_set = "unknown"
            next_kind = following.get("handoff_kind") or "unknown"
            if "rt_boundary_ready" not in current_phase:
                incomplete["boundary_to_next_enqueue"] += 1
                continue
            boundary = current_phase["rt_boundary_ready"]
            if "rt_enqueue" in next_phase:
                boundary_to_next = next_phase["rt_enqueue"] - boundary
                if not add_sample(samples, "boundary_to_next_enqueue",
                                  "post_initial", boundary_to_next):
                    invalid_order += 1
                else:
                    transition_splits[
                        "boundary_to_next_enqueue_by_return_stage_set"][
                            current_stage_set].append(boundary_to_next)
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
                elif stage == "shader_to_next_enqueue":
                    transition_splits[
                        "shader_to_next_enqueue_by_return_stage_set"][
                            current_stage_set].append(end - dispatch)
                    transition_splits[
                        "shader_to_next_enqueue_by_next_handoff_kind"][
                            next_kind].append(end - dispatch)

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
        "rt_service_splits": {
            dimension: {label: summary(values)
                        for label, values in sorted(groups.items())}
            for dimension, groups in rt_service_splits.items()
        },
        "transition_splits": {
            dimension: {label: summary(values)
                        for label, values in sorted(groups.items())}
            for dimension, groups in transition_splits.items()
        },
        "stage_call_counts": dict(sorted(stage_call_counts.items())),
        "stage_active_lane_calls": dict(
            sorted(stage_active_lane_calls.items())),
        "round_details": sorted(round_details,
                                key=lambda row: (row["sm"], row["kernel_uid"],
                                                 row["logical_task"],
                                                 row["handoff_round"])),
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
    print("rt_service_split dimension label count min mean p50 p95 max")
    for dimension, groups in result["rt_service_splits"].items():
        for label, stats in groups.items():
            print("rt_service_split", dimension, label, stats["count"],
                  stats["min"], f'{stats["mean"]:.1f}', stats["p50"],
                  stats["p95"], stats["max"])
    print("transition_split dimension label count min mean p50 p95 max")
    for dimension, groups in result["transition_splits"].items():
        for label, stats in groups.items():
            print("transition_split", dimension, label, stats["count"],
                  stats["min"], f'{stats["mean"]:.1f}', stats["p50"],
                  stats["p95"], stats["max"])
    print("stage_call_counts", json.dumps(result["stage_call_counts"],
                                          sort_keys=True))
    print("stage_active_lane_calls",
          json.dumps(result["stage_active_lane_calls"], sort_keys=True))
    print("slowest_rt_rounds sm task round kind submit_pc stages rt_cycles")
    for row in sorted(result["round_details"],
                      key=lambda item: -item["rt_service_cycles"])[:10]:
        print("slowest_rt_round", row["sm"], row["logical_task"],
              row["handoff_round"], row["handoff_kind"],
              row["submit_pc"], row["return_stage_set"],
              row["rt_service_cycles"])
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
