#!/usr/bin/env python3
"""Summarize continuation-frame interference with RT-core progress.

The simulator emits mutually exclusive per-SM phase bins.  This tool keeps the
raw counters visible and derives only ratios whose denominators are explicit;
it does not infer causality from broad timestamp overlap alone.
"""

import argparse
import json
import re
import sys
from collections import defaultdict


PREFIX = "GPGPU-Sim RTCORE_CONTINUATION_FRAME_INTERFERENCE_PMU "
FIELD = re.compile(r"([a-z0-9_]+)=([^ ]+)")
PHASES = ("none", "save", "restore", "both")
IDENTITY_FIELDS = {
    "scope", "owner_hw_sid", "phase", "cycle_semantics",
    "frame_bytes_kind", "frame_useful_bytes_kind",
    "frame_rt_counterfactual_kind",
}


def parse(paths):
    records = []
    for path in paths:
        stream = sys.stdin if path == "-" else open(
            path, encoding="utf-8", errors="replace")
        try:
            for line in stream:
                marker = line.find(PREFIX)
                if marker < 0:
                    continue
                fields = dict(FIELD.findall(line[marker + len(PREFIX):]))
                if fields.get("scope") != "sm" or "phase" not in fields:
                    continue
                record = {
                    "sm": int(fields["owner_hw_sid"], 0),
                    "phase": fields["phase"],
                    "counters": {},
                }
                for name, value in fields.items():
                    if name not in IDENTITY_FIELDS:
                        record["counters"][name] = int(value, 0)
                records.append(record)
        finally:
            if stream is not sys.stdin:
                stream.close()
    return records


def ratio(numerator, denominator, scale=1.0):
    if denominator == 0:
        return None
    return numerator * scale / denominator


def derive(counters):
    result = dict(counters)
    result["compute_issued"] = sum(
        counters.get(f"{target}_issued", 0)
        for target in (
            "node", "primitive", "instance", "stack", "complex_stack"))
    result["compute_committed"] = sum(
        counters.get(f"{target}_committed", 0)
        for target in (
            "node", "primitive", "instance", "stack", "complex_stack"))
    result["compute_issues_per_1k_rt_inflight_cycles"] = ratio(
        result["compute_issued"], counters.get("rt_inflight_cycles", 0),
        1000.0)
    result["rt_frontend_acceptance"] = ratio(
        counters.get("rt_frontend_accepted_requests", 0),
        counters.get("rt_frontend_ready_requests", 0))
    result["frame_l1d_acceptance"] = ratio(
        counters.get("frame_l1d_accepted", 0),
        counters.get("frame_l1d_attempts", 0))
    result["frame_payload_efficiency"] = ratio(
        counters.get("frame_l1d_useful_bytes", 0),
        counters.get("frame_l1d_transport_bytes", 0))
    result["frame_transactions_per_1k_active_cycles"] = ratio(
        counters.get("frame_l1d_attempts", 0),
        counters.get("active_cycles", 0), 1000.0)
    result["frame_transport_bytes_per_active_cycle"] = ratio(
        counters.get("frame_l1d_transport_bytes", 0),
        counters.get("active_cycles", 0))
    result["frame_useful_bytes_per_active_cycle"] = ratio(
        counters.get("frame_l1d_useful_bytes", 0),
        counters.get("active_cycles", 0))
    result["frame_grants_while_rt_unserved_per_1k_rt_inflight_cycles"] = ratio(
        counters.get("frame_grants_while_rt_unserved", 0),
        counters.get("rt_inflight_cycles", 0), 1000.0)
    result["rt_frame_conflict_fraction"] = ratio(
        counters.get("rt_frame_conflict_cycles", 0),
        counters.get("active_cycles", 0))
    return result


def analyze(records):
    by_sm = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    aggregate = defaultdict(lambda: defaultdict(int))
    for record in records:
        phase = record["phase"]
        for name, value in record["counters"].items():
            by_sm[record["sm"]][phase][name] += value
            aggregate[phase][name] += value

    return {
        "record_count": len(records),
        "sm_count": len(by_sm),
        "per_sm": {
            str(sm): {phase: derive(counters)
                      for phase, counters in sorted(phases.items())}
            for sm, phases in sorted(by_sm.items())
        },
        "aggregate": {
            phase: derive(aggregate.get(phase, {})) for phase in PHASES
        },
    }


def display(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def print_human(result):
    print("phase active rt_inflight frame_attempt accepted denied "
          "frame_grant_while_rt_unserved "
          "rt_ready rt_accepted compute_issued issue_per_1k payload_eff "
          "frame_B_per_cycle displaced_per_1k_rt")
    for phase in PHASES:
        row = result["aggregate"][phase]
        names = (
            "active_cycles", "rt_inflight_cycles", "frame_l1d_attempts",
            "frame_l1d_accepted", "frame_l1d_arbiter_denied",
            "frame_grants_while_rt_unserved", "rt_frontend_ready_requests",
            "rt_frontend_accepted_requests", "compute_issued",
            "compute_issues_per_1k_rt_inflight_cycles",
            "frame_payload_efficiency",
            "frame_transport_bytes_per_active_cycle",
            "frame_grants_while_rt_unserved_per_1k_rt_inflight_cycles",
        )
        print(phase, *(display(row.get(name, 0)) for name in names))
    print("record_count", result["record_count"])
    print("sm_count", result["sm_count"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", help="simulator log(s), or -")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = analyze(parse(args.logs))
    if args.json:
        json.dump(result, sys.stdout, indent=2, sort_keys=True)
        print()
    else:
        print_human(result)


if __name__ == "__main__":
    main()
