#!/usr/bin/env python3
"""Validate ordered Resident warp-phased SERVICE/FINAL runtime events."""

import argparse
import json
import re
import sys


FIELD_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)")


def fields(line):
    return dict(FIELD_RE.findall(line))


def number(value):
    return int(value, 0)


def identity(record):
    return (
        number(record["owner_hw_sid"]),
        number(record["warp_uid"]),
        number(record["warp_id"]),
    )


def validate(path):
    errors = []
    finals = {}
    counts = {
        "service_launches": 0,
        "final_starts": 0,
        "final_launches": 0,
        "final_no_shader": 0,
        "returns": 0,
        "same_call_resubmits": 0,
        "max_round_index": 0,
    }

    def reject(line_number, message):
        errors.append(f"line {line_number}: {message}")

    with open(path, "r", encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            if "RTCORE_V05_WARP_PHASED_FAULT" in line or (
                "RTCORE_V05_" in line and "_FAULT" in line
            ):
                reject(line_number, "runtime fault event present")

            if "RTCORE_V05_WARP_PHASED_SAME_CALL_RESUBMIT" in line:
                record = fields(line)
                counts["same_call_resubmits"] += 1
                round_index = number(record["round_index"])
                counts["max_round_index"] = max(
                    counts["max_round_index"], round_index
                )
                round_mask = number(record["round_mask"])
                terminal_mask = number(record["terminal_mask"])
                service_mask = number(record["service_mask"])
                if terminal_mask & service_mask:
                    reject(line_number, "terminal/service masks overlap")
                if service_mask & ~round_mask:
                    reject(line_number, "SERVICE mask exceeds current RT round")

            if "RTCORE_V05_WARP_PHASED_FINAL_START" in line:
                record = fields(line)
                key = identity(record)
                call_mask = number(record["call_mask"])
                skip_mask = number(record["skip_shader_mask"])
                cohort_count = number(record["cohort_count"])
                counts["final_starts"] += 1
                if key in finals:
                    reject(line_number, f"duplicate FINAL_START for {key}")
                if call_mask == 0 or (skip_mask & ~call_mask):
                    reject(line_number, "invalid FINAL call/skip mask")
                finals[key] = {
                    "call_mask": call_mask,
                    "skip_mask": skip_mask,
                    "cohort_count": cohort_count,
                    "seen_mask": 0,
                    "seen_cohorts": set(),
                }

            if "RTCORE_SHADER_CONTINUATION_CALL_FRAME_LAUNCH" in line:
                record = fields(line)
                phase = record.get("dispatch_phase")
                if phase not in ("service", "final", "immediate"):
                    reject(line_number, "missing or invalid dispatch_phase")
                    continue
                reason = number(record["cohort_reason"])
                lane_mask = number(record["cohort_lane_mask"])
                if lane_mask == 0:
                    reject(line_number, "empty shader cohort")
                if phase == "service":
                    counts["service_launches"] += 1
                    if reason not in (3, 4):
                        reject(line_number, f"SERVICE launched terminal reason {reason}")
                elif phase == "final":
                    counts["final_launches"] += 1
                    if reason not in (1, 2):
                        reject(line_number, f"FINAL launched service reason {reason}")
                    key = identity(record)
                    final = finals.get(key)
                    if final is None:
                        reject(line_number, f"FINAL launch before FINAL_START for {key}")
                        continue
                    cohort = number(record["cohort_index"])
                    if cohort in final["seen_cohorts"]:
                        reject(line_number, f"duplicate FINAL cohort {cohort} for {key}")
                    if lane_mask & ~final["call_mask"]:
                        reject(line_number, f"FINAL mask exceeds call mask for {key}")
                    if lane_mask & final["seen_mask"]:
                        reject(line_number, f"overlapping FINAL lane mask for {key}")
                    final["seen_cohorts"].add(cohort)
                    final["seen_mask"] |= lane_mask

            if "RTCORE_SHADER_CONTINUATION_SBT_NO_SHADER" in line:
                record = fields(line)
                phase = record.get("dispatch_phase")
                reason = number(record["cohort_reason"])
                lane_mask = number(record["cohort_lane_mask"])
                if phase == "service" and reason not in (3, 4):
                    reject(line_number, f"SERVICE no-shader used reason {reason}")
                elif phase == "final":
                    counts["final_no_shader"] += 1
                    if reason not in (1, 2):
                        reject(line_number, f"FINAL no-shader used reason {reason}")
                    key = identity(record)
                    final = finals.get(key)
                    if final is None:
                        reject(line_number, f"FINAL no-shader before FINAL_START for {key}")
                        continue
                    cohort = number(record["cohort_index"])
                    if cohort in final["seen_cohorts"]:
                        reject(line_number, f"duplicate FINAL cohort {cohort} for {key}")
                    if lane_mask & ~final["call_mask"] or lane_mask & final["seen_mask"]:
                        reject(line_number, f"invalid FINAL no-shader mask for {key}")
                    final["seen_cohorts"].add(cohort)
                    final["seen_mask"] |= lane_mask

            if "RTCORE_V05_WARP_PHASED_RETURN" in line:
                record = fields(line)
                key = identity(record)
                final = finals.pop(key, None)
                counts["returns"] += 1
                if final is None:
                    reject(line_number, f"RETURN without FINAL_START for {key}")
                    continue
                call_mask = number(record["call_mask"])
                terminal_mask = number(record["terminal_mask"])
                valid_mask = number(record["terminal_result_valid_mask"])
                done_mask = number(record["shader_done_mask"])
                if not (
                    call_mask
                    == final["call_mask"]
                    == terminal_mask
                    == valid_mask
                    == done_mask
                ):
                    reject(line_number, f"incomplete FINAL masks for {key}")
                if len(final["seen_cohorts"]) != final["cohort_count"]:
                    reject(line_number, f"FINAL cohort count mismatch for {key}")
                if final["seen_mask"] | final["skip_mask"] != call_mask:
                    reject(line_number, f"FINAL lane coverage mismatch for {key}")

    if finals:
        errors.append(f"{len(finals)} FINAL invocation(s) never returned")
    if counts["final_starts"] == 0 or counts["returns"] == 0:
        errors.append("no completed warp-phased FINAL invocation observed")
    if counts["service_launches"] == 0:
        errors.append("no warp-phased SERVICE shader launch observed")
    if counts["same_call_resubmits"] == 0:
        errors.append("no same-call resubmit observed")
    return errors, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    errors, counts = validate(args.log)
    result = {"status": "failed" if errors else "passed", **counts}
    if args.summary or not errors:
        print(json.dumps(result, sort_keys=True))
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
