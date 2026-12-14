"""Compare strict RT NAK issue and completion times in program order within each warp."""
from collections import defaultdict

from rt_scene import require


def read_cycles(root):
    warps = defaultdict(list)
    by_uid = {}
    signatures = {}
    bounds = {}
    completions = 0
    with (root / "issue").open() as stream:
        for line in stream:
            tag, *items = line.split()
            d = dict(item.split("=", 1) for item in items)
            uid, kernel, cycle = int(d["uid"]), int(d["kernel"]), int(d["cycle"])
            interval = bounds.setdefault(kernel, [cycle, cycle])
            if tag == "NAK_ISSUE":
                require(uid not in by_uid, f"duplicate issue {uid}")
                signature = tuple(d[f] for f in ("pc", "op", "site", "object", "role", "mask", "effect_mask"))
                # Shader instructions recur across many pixels. Store their description once.
                event = (signatures.setdefault(signature, signature), cycle, [])
                warps[kernel, int(d["sm"]), int(d["warp"])].append(event)
                by_uid[uid] = (kernel, event)
                interval[0] = min(interval[0], cycle)
            else:
                require(tag == "NAK_COMPLETE" and uid in by_uid, f"orphan completion {uid}")
                issued_kernel, (instruction, issued, retired) = by_uid[uid]
                require(issued_kernel == kernel and instruction[0] == d["pc"] and issued <= cycle,
                        f"completion does not match issue {uid}")
                retired.append(cycle)
                interval[1] = max(interval[1], cycle)
                completions += 1
    require(warps, f"empty journal in {root}")
    return warps, bounds, completions


def record_peak(item, phase, magnitude, cycle, other_cycle, warp, ordinal, instruction):
    """Break equal maxima by reference cycle and then by stable warp position."""
    maximum = f"max_relative_{phase}_delta"
    if magnitude == 0 or magnitude < item[maximum]:
        return
    first = f"first_max_relative_{phase}"
    _, sm, warp_id = warp
    if magnitude == item[maximum]:
        prev = item[first]
        if (other_cycle, sm, warp_id, ordinal) >= (prev["other_cycle"], prev["sm"], prev["warp"], prev["ordinal0"]):
            return
    item[maximum] = magnitude
    item[first] = {"sm": sm, "warp": warp_id, "ordinal0": ordinal, "pc": instruction[0],
                   "op": instruction[1], "site": instruction[2], "mask": instruction[5],
                   "cycle": cycle, "other_cycle": other_cycle}


def compare_issue_cycles(root, other_root):
    warps, bounds, completions = read_cycles(root)
    other_warps, other_bounds, other_completions = read_cycles(other_root)
    require(warps.keys() == other_warps.keys() and completions == other_completions,
            "different dynamic warps or completion counts")
    result = {
        kernel: {"first_issue_cycle_difference": start - other_bounds[kernel][0],
                 "last_retire_cycle_difference": end - other_bounds[kernel][1],
                 "different_absolute_issue_cycles": 0, "different_absolute_retirement_cycles": 0,
                 "different_relative_issue_cycles": 0, "different_relative_retirement_cycles": 0,
                 "max_relative_issue_delta": 0, "max_relative_retirement_delta": 0}
        for kernel, (start, end) in bounds.items()
    }
    for warp, events in warps.items():
        # Issuing workers can allocate different global UIDs. Each warp's Nth issue
        # in the same dispatch identifies the instruction whose completion(s) to match.
        peers = other_warps[warp]
        require(len(events) == len(peers), f"different instruction counts in {warp}")
        item = result[warp[0]]
        offset = item["first_issue_cycle_difference"]
        for ordinal, (event, other_event) in enumerate(zip(events, peers)):
            instruction, issue, retired = event
            peer, other_issue, other_retired = other_event
            if instruction != peer or not retired or len(retired) != len(other_retired):
                raise ValueError(f"different instruction, active lanes or completions at {warp}, ordinal {ordinal}")
            if issue == other_issue and retired == other_retired and offset == 0:
                continue
            issue_delta = issue - other_issue
            item["different_absolute_issue_cycles"] += issue_delta != 0
            relative_issue = abs(issue_delta - offset)
            item["different_relative_issue_cycles"] += relative_issue != 0
            record_peak(item, "issue", relative_issue, issue, other_issue, warp, ordinal, instruction)
            different_retirement = different_relative_retirement = False
            for cycle, other_cycle in zip(sorted(retired), sorted(other_retired)):
                relative = abs(cycle - other_cycle - offset)
                different_retirement |= cycle != other_cycle
                different_relative_retirement |= relative != 0
                record_peak(item, "retirement", relative, cycle, other_cycle, warp, ordinal, instruction)
            item["different_absolute_retirement_cycles"] += different_retirement
            item["different_relative_retirement_cycles"] += different_relative_retirement
    exact = all(not (v["different_absolute_issue_cycles"] or v["different_absolute_retirement_cycles"])
                for v in result.values())
    return {"exact_absolute_cycles": exact, "matched_dynamic_warp_instructions": sum(map(len, warps.values())),
            "completion_records": completions, "per_dispatch": result}
