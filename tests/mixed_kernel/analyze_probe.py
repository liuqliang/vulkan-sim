#!/usr/bin/env python3
"""Summarize opt-in mixed RT/compute timing evidence from one simulator log."""

import argparse
import json
import re
from collections import defaultdict


EVENT = re.compile(r"GPGPU-Sim MIXED_KERNEL_(\w+) (.*)")
FIELD = re.compile(r"([a-z_]+)=([^\s]+)")


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def same_sm_colocation_cycles(compute, rt):
    """Wall-clock cycles with at least one CTA of each kernel on one SM."""
    events = defaultdict(list)
    for sm, start, end in compute:
        events[sm].extend(((start, 1, 0), (end, -1, 0)))
    for sm, start, end in rt:
        events[sm].extend(((start, 0, 1), (end, 0, -1)))
    total = 0
    for sm_events in events.values():
        active_compute = active_rt = 0
        previous = None
        for cycle, compute_delta, rt_delta in sorted(sm_events):
            if previous is not None and active_compute and active_rt:
                total += cycle - previous
            active_compute += compute_delta
            active_rt += rt_delta
            previous = cycle
    return total


def cta_occupancy_by_sm(intervals):
    result = {}
    for sm in sorted({sm for sm, _, _ in intervals}):
        events = []
        slot_cycles = 0
        for sid, start, end in intervals:
            if sid != sm:
                continue
            events.extend(((start, 1), (end, -1)))
            slot_cycles += end - start
        active = peak = 0
        for _, change in sorted(events):
            active += change
            peak = max(peak, active)
        result[str(sm)] = {"peak_ctas": peak,
                           "active_cta_slot_cycles": slot_cycles}
    return result


def analyze(path):
    start = {}
    intervals = defaultdict(list)
    finish = {}
    sm_progress = defaultdict(list)
    begin = None
    end = None
    for line in path.open(encoding="utf-8", errors="replace"):
        match = EVENT.search(line)
        if not match:
            continue
        event = match.group(1)
        fields = dict(FIELD.findall(match.group(2)))
        if event == "PROBE_BEGIN":
            if begin is not None:
                raise ValueError("more than one probe in log")
            begin = fields
        elif event == "PROBE_END":
            end = fields
        elif event == "CTA_BEGIN":
            key = (int(fields["sm"]), int(fields["hw_cta"]))
            if key in start:
                raise ValueError(f"CTA slot started twice without exit: {key}")
            start[key] = (int(fields["kernel_uid"]), int(fields["cycle"]))
        elif event == "CTA_END":
            key = (int(fields["sm"]), int(fields["hw_cta"]))
            if key not in start:
                raise ValueError(f"CTA exit without start: {key}")
            uid, cycle = start.pop(key)
            if uid != int(fields["kernel_uid"]):
                raise ValueError(f"CTA slot changed owner: {key}")
            intervals[uid].append((key[0], cycle, int(fields["cycle"])))
        elif event == "FINISH":
            finish[int(fields["kernel_uid"])] = {
                "name": fields["name"],
                "start": int(fields["start"]),
                "end": int(fields["end"]),
                "retire": int(fields["retire"]),
            }
        elif event == "SM_PROGRESS":
            uid = int(fields["kernel_uid"])
            sm_progress[uid].append({
                key: int(value) for key, value in fields.items()
                if key != "kernel_uid"})
    if begin is None or end is None:
        raise ValueError("probe did not complete")
    if start:
        raise ValueError(f"CTA slots still active: {start}")
    if end.get("validated") != "1":
        raise ValueError("compute output was not validated")

    compute_uid = int(begin["compute_uid"])
    rt_uid = int(begin["rt_uid"])
    if compute_uid not in finish or not intervals[compute_uid]:
        raise ValueError("compute kernel did not execute")
    compute = intervals[compute_uid]
    result = {
        "mode": begin["mode"],
        "makespan_cycles": int(end["cycles"]),
        "compute_kernel": finish[compute_uid],
        "compute_ctas": len(compute),
        "compute_sms": sorted({sm for sm, _, _ in compute}),
        "compute_cta_occupancy_by_sm": cta_occupancy_by_sm(compute),
        "compute_sm_progress": sm_progress[compute_uid],
        "output_validated": True,
    }
    if begin["mode"] == "both":
        if rt_uid not in finish or not intervals[rt_uid]:
            raise ValueError("RT kernel did not execute")
        rt = intervals[rt_uid]
        rt_lifetime = (finish[rt_uid]["start"], finish[rt_uid]["end"])
        result.update({
            "rt_kernel": finish[rt_uid],
            "rt_ctas_or_segments": len(rt),
            "rt_sms": sorted({sm for sm, _, _ in rt}),
            "rt_cta_occupancy_by_sm": cta_occupancy_by_sm(rt),
            "rt_sm_progress": sm_progress[rt_uid],
            "compute_cta_cycles_during_rt_kernel": sum(
                overlap((c0, c1), rt_lifetime) for _, c0, c1 in compute
            ),
            "same_sm_colocation_wall_cycles": same_sm_colocation_cycles(
                compute, rt
            ),
            "pairwise_cta_overlap_cycles": sum(
                overlap((c0, c1), (r0, r1))
                for csm, c0, c1 in compute
                for rsm, r0, r1 in rt if csm == rsm
            ),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=__import__("pathlib").Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.log), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
