#!/usr/bin/env python3
"""Parse host/window profiler records and validate their accounting tree."""

import argparse
import json
import re
import sys
from pathlib import Path


PREFIXES = {
    "host": "VULKAN_SIM_HOST_PROFILE ",
    "scheduler": "VULKAN_SIM_HOST_MULTI_SM_SCHEDULER_PROFILE ",
    "window_scheduler": "VULKAN_SIM_HOST_MULTI_SM_WINDOW_SCHEDULER_PROFILE ",
    "scheduler_workers": "VULKAN_SIM_HOST_MULTI_SM_SCHEDULER_WORKERS ",
    "causal_window": "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL ",
}
SCALAR_PATTERNS = {
    "gpu_sim_cycle": re.compile(r"^gpu_sim_cycle\s*=\s*(\d+)\s*$"),
    "gpu_sim_insn": re.compile(r"^gpu_sim_insn\s*=\s*(\d+)\s*$"),
}


def parse_value(value):
    if "," in value:
        parts = value.split(",")
        if all(part and part.lstrip("-").isdigit() for part in parts):
            return [int(part) for part in parts]
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def parse_fields(payload, line_number, record_type):
    fields = {"line": line_number, "record_type": record_type}
    for token in payload.strip().split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        fields[key] = parse_value(value)
    return fields


def parse_log(lines):
    records = []
    scalars = {}
    for line_number, line in enumerate(lines, 1):
        stripped = line.strip()
        for name, pattern in SCALAR_PATTERNS.items():
            match = pattern.match(stripped)
            if match:
                scalars[name] = int(match.group(1))
        for record_type, prefix in PREFIXES.items():
            marker = line.find(prefix)
            if marker < 0:
                continue
            records.append(
                parse_fields(
                    line[marker + len(prefix) :], line_number, record_type
                )
            )
            break
    return records, scalars


def group_reports(records):
    """Keep legacy host report grouping while retaining non-host records."""
    reports = []
    current = None
    for record in records:
        if record["record_type"] != "host":
            continue
        if record.get("kind") == "summary":
            current = {"summary": record, "records": []}
            reports.append(current)
        if current is None:
            current = {"summary": None, "records": []}
            reports.append(current)
        current["records"].append(record)
    return reports


def last_record(records, record_type=None, kind=None, name=None):
    for record in reversed(records):
        if record_type is not None and record.get("record_type") != record_type:
            continue
        if kind is not None and record.get("kind") != kind:
            continue
        if name is not None and record.get("name") != name:
            continue
        return record
    return None


def nonnegative_check(name, value, tolerance_ns=0):
    return {
        "name": name,
        "passed": value is not None and value >= -tolerance_ns,
        "value": value,
        "tolerance_ns": tolerance_ns,
    }


def build_accounting(records, scalars):
    checks = []
    derived = {}
    summary = last_record(records, "host", "summary")
    window_summary = last_record(records, "host", "window_summary")
    driver = last_record(records, "host", "driver", "simulation_loop")
    window_total = last_record(records, "host", "window_stage", "total")
    scheduler_stage = last_record(
        records, "host", "window_stage", "worker_scheduler"
    )
    scheduler = last_record(records, "window_scheduler")
    global_scheduler = last_record(records, "scheduler")
    protocol = last_record(records, "causal_window")

    if summary is not None:
        derived["profile_mode"] = summary.get("mode")
        derived["configured_sms"] = summary.get("configured_sms")

    if window_summary is not None:
        wall_residual = window_summary.get("wall_residual_ns")
        cpu_residual = window_summary.get("cpu_residual_ns")
        derived["window_closure"] = {
            "wall_residual_ns": wall_residual,
            "cpu_residual_ns": cpu_residual,
            "reported_closure_ok": window_summary.get("closure_ok"),
        }
        checks.extend(
            [
                nonnegative_check("window_wall_closure", wall_residual),
                nonnegative_check("window_cpu_closure", cpu_residual),
            ]
        )

    if driver is not None:
        outside = driver.get("outside_accounted_cpu_ns_estimate")
        derived["driver_cpu"] = {
            "total_ns": driver.get("cpu_ns"),
            "fallback_cycle_ns": driver.get("cycle_cpu_ns"),
            "window_ns": driver.get("window_cpu_ns"),
            "outside_accounted_ns": outside,
            "accounted_share_pct": driver.get("accounted_share_driver_pct"),
        }
        checks.append(nonnegative_check("driver_cpu_closure", outside))
        checks.append(
            {
                "name": "driver_accounting_not_negative",
                "passed": driver.get("accounting_negative") == 0,
                "value": driver.get("accounting_negative"),
            }
        )

    if scheduler is not None:
        dispatch = scheduler.get("dispatch_wall_ns", 0)
        wait = scheduler.get("coordinator_wait_wall_ns", 0)
        commit = scheduler.get("commit_wall_ns", 0)
        scheduler_children = dispatch + wait + commit
        stage_total = scheduler_stage.get("wall_ns") if scheduler_stage else None
        stage_residual = (
            stage_total - scheduler_children if stage_total is not None else None
        )
        worker_completion = scheduler.get("worker_completion_wall_ns", 0)
        wait_residual = wait - worker_completion
        worker_critical = scheduler.get("worker_critical_wall_ns", 0)
        barrier_residual = wait - worker_critical
        launch_imbalance = scheduler.get(
            "worker_launch_imbalance_wall_ns", 0
        )
        derived["scheduler_wall"] = {
            "stage_total_ns": stage_total,
            "dispatch_ns": dispatch,
            "coordinator_wait_ns": wait,
            "commit_ns": commit,
            "children_ns": scheduler_children,
            "stage_residual_ns": stage_residual,
            "worker_critical_ns": worker_critical,
            "coordinator_barrier_residual_ns": barrier_residual,
            "worker_launch_imbalance_ns": launch_imbalance,
            "worker_completion_ns": worker_completion,
            "wait_after_worker_completion_ns": wait_residual,
            "worker_aggregate_wall_ns": scheduler.get(
                "worker_active_wall_ns"
            ),
            "worker_aggregate_cpu_ns": scheduler.get(
                "worker_active_cpu_ns"
            ),
        }
        if stage_residual is not None:
            checks.append(
                nonnegative_check(
                    "scheduler_stage_wall_closure", stage_residual, 100_000
                )
            )
        checks.extend(
            [
                nonnegative_check(
                    "scheduler_wait_vs_worker_critical",
                    barrier_residual,
                    100_000,
                ),
                nonnegative_check(
                    "scheduler_wait_vs_worker_completion", wait_residual, 100_000
                ),
            ]
        )

    if global_scheduler is not None:
        derived["global_scheduler"] = {
            "dispatch_calls": global_scheduler.get("dispatch_calls"),
            "dispatch_wall_ns": global_scheduler.get("dispatch_wall_ns"),
            "coordinator_wait_wall_ns": global_scheduler.get(
                "coordinator_wait_wall_ns"
            ),
            "commit_wall_ns": global_scheduler.get("commit_wall_ns"),
            "worker_aggregate_wall_ns": global_scheduler.get(
                "worker_active_wall_ns"
            ),
            "worker_aggregate_cpu_ns": global_scheduler.get(
                "worker_active_cpu_ns"
            ),
        }

    if window_total is not None:
        derived["window_total"] = {
            "cpu_ns": window_total.get("cpu_ns"),
            "wall_ns": window_total.get("wall_ns"),
            "calls": window_total.get("calls"),
        }
        if driver is not None:
            driver_wall_ns = driver.get("wall_ns")
            window_wall_ns = window_total.get("wall_ns")
            outside_window_wall_ns = (
                driver_wall_ns - window_wall_ns
                if driver_wall_ns is not None and window_wall_ns is not None
                else None
            )
            derived["driver_wall"] = {
                "total_ns": driver_wall_ns,
                "window_ns": window_wall_ns,
                "outside_window_ns": outside_window_wall_ns,
            }
            checks.append(
                nonnegative_check(
                    "driver_wall_window_closure", outside_window_wall_ns
                )
            )

    stage_records = [
        record
        for record in records
        if record.get("record_type") == "host"
        and record.get("kind") == "window_stage"
    ]
    if stage_records:
        derived["window_stages"] = {
            record.get("name"): {
                "calls": record.get("calls"),
                "cpu_ns": record.get("cpu_ns"),
                "wall_ns": record.get("wall_ns"),
                "share_window_wall_pct": record.get(
                    "share_window_wall_pct"
                ),
            }
            for record in stage_records
        }
    substage_records = [
        record
        for record in records
        if record.get("record_type") == "host"
        and record.get("kind") == "window_coordinator_substage"
    ]
    if substage_records:
        derived["window_coordinator_substages"] = {
            record.get("name"): {
                "modeled_calls": record.get("calls"),
                "cpu_ns": record.get("cpu_ns"),
                "wall_ns": record.get("wall_ns"),
            }
            for record in substage_records
        }

    if window_summary is not None and protocol is not None:
        profiler_windows = window_summary.get("accepted_windows")
        profiler_ticks = window_summary.get("logical_core_ticks")
        fallback_ticks = window_summary.get("fallback_cycle_calls")
        protocol_windows = protocol.get("windows")
        protocol_window_ticks = protocol.get("window_core_ticks")
        protocol_ticks = protocol.get("ticks")
        coverage_sum = None
        if profiler_ticks is not None and fallback_ticks is not None:
            coverage_sum = profiler_ticks + fallback_ticks
        derived["cycle_coverage"] = {
            "accepted_windows": profiler_windows,
            "protocol_windows": protocol_windows,
            "window_core_ticks": profiler_ticks,
            "protocol_window_core_ticks": protocol_window_ticks,
            "fallback_cycle_calls": fallback_ticks,
            "covered_core_ticks": coverage_sum,
            "protocol_ticks": protocol_ticks,
            "gpu_sim_cycle": scalars.get("gpu_sim_cycle"),
        }
        checks.extend(
            [
                {
                    "name": "accepted_window_count",
                    "passed": profiler_windows == protocol_windows,
                    "value": profiler_windows,
                    "expected": protocol_windows,
                },
                {
                    "name": "window_core_tick_count",
                    "passed": profiler_ticks == protocol_window_ticks,
                    "value": profiler_ticks,
                    "expected": protocol_window_ticks,
                },
                {
                    "name": "complete_core_tick_coverage",
                    "passed": coverage_sum == protocol_ticks,
                    "value": coverage_sum,
                    "expected": protocol_ticks,
                },
            ]
        )
        if scheduler is not None:
            checks.append(
                {
                    "name": "window_scheduler_dispatch_count",
                    "passed": scheduler.get("dispatch_calls")
                    == profiler_windows,
                    "value": scheduler.get("dispatch_calls"),
                    "expected": profiler_windows,
                }
            )

    worker_summaries = [
        record
        for record in records
        if record.get("record_type") == "host"
        and record.get("kind") == "window_worker_summary"
    ]
    if worker_summaries:
        zero_denominators = []
        for record in worker_summaries:
            logical_cycles = record.get("logical_cycles", 0)
            if logical_cycles > 0 and record.get("resource_samples", 0) == 0:
                zero_denominators.append(record.get("id"))
        logical_cycle_sum = sum(
            record.get("logical_cycles", 0) for record in worker_summaries
        )
        granted_ticks_per_worker = (
            logical_cycle_sum // len(worker_summaries)
            if logical_cycle_sum % len(worker_summaries) == 0
            else None
        )
        derived["worker_sampling"] = {
            "workers": len(worker_summaries),
            "logical_cycles_sum": logical_cycle_sum,
            "granted_core_ticks_per_worker": granted_ticks_per_worker,
            "resource_samples_sum": sum(
                record.get("resource_samples", 0) for record in worker_summaries
            ),
            "active_workers_without_resource_sample": zero_denominators,
        }
        checks.append(
            {
                "name": "worker_sampling_denominators",
                "passed": not zero_denominators,
                "value": zero_denominators,
            }
        )
        if protocol is not None and protocol.get("horizon", 1) > 1:
            expected_granted_ticks = (
                protocol.get("window_core_ticks", 0)
                + protocol.get("terminal_trimmed_core_ticks", 0)
            )
            checks.append(
                {
                    "name": "worker_granted_tick_coverage",
                    "passed": granted_ticks_per_worker
                    == expected_granted_ticks,
                    "value": granted_ticks_per_worker,
                    "expected": expected_granted_ticks,
                }
            )

    sampled_aggregates = {}
    for record in records:
        if record.get("record_type") != "host":
            continue
        estimated = record.get("estimated_cpu_ns")
        if estimated is None or record.get("calls", 0) == 0:
            continue
        key = f"{record.get('kind')}:{record.get('name')}"
        aggregate = sampled_aggregates.setdefault(
            key, {"sampled_calls": 0, "sampled_cpu_ns": 0, "estimated_cpu_ns": 0}
        )
        aggregate["sampled_calls"] += record.get("calls", 0)
        aggregate["sampled_cpu_ns"] += record.get("cpu_ns", 0)
        aggregate["estimated_cpu_ns"] += estimated
    if sampled_aggregates:
        derived["sampled_worker_aggregates"] = sampled_aggregates

    return {
        "passed": bool(checks) and all(check["passed"] for check in checks),
        "checks": checks,
        "derived": derived,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", help="simulator log; stdin if omitted")
    parser.add_argument("-o", "--output", help="JSON output; stdout if omitted")
    parser.add_argument(
        "--require-valid",
        action="store_true",
        help="exit nonzero unless every available accounting check passes",
    )
    args = parser.parse_args()

    if args.input:
        source = Path(args.input)
        with source.open("r", encoding="utf-8", errors="replace") as stream:
            records, scalars = parse_log(stream)
        source_name = str(source)
    else:
        records, scalars = parse_log(sys.stdin)
        source_name = "stdin"

    accounting = build_accounting(records, scalars)
    document = {
        "schema": "vulkan_sim_host_profile_v2",
        "source": source_name,
        "scalars": scalars,
        "report_count": sum(
            record.get("record_type") == "host"
            and record.get("kind") == "summary"
            for record in records
        ),
        "record_count": len(records),
        "reports": group_reports(records),
        "auxiliary_records": [
            record for record in records if record["record_type"] != "host"
        ],
        "accounting": accounting,
    }
    serialized = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(serialized, encoding="utf-8")
    else:
        sys.stdout.write(serialized)
    if args.require_valid and not accounting["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
