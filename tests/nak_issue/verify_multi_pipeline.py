"""Verify every issue, retirement and Vulkan staging word of the A/B/A run."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
from typing import NamedTuple

from issue_cycles import compare_issue_cycles


SHAPES = [(4, 4), (33, 17), (4, 4)]


class Program(NamedTuple):
    instructions: dict
    sites: dict
    stages: dict
    digest: str


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(line):
    return dict(item.split("=", 1) for item in line.split()[1:])


def load_program(directory):
    sites = {}
    instructions = {}
    stages = {}
    bundle = directory.with_suffix(".native") / "pipeline.nak"
    raw = bundle.read_bytes()
    for line in raw.decode().splitlines():
        row = line.split()
        if row[0] == "S":
            source = directory / row[1]
            require(hashlib.sha256(source.read_bytes()).hexdigest() == row[2], f"stale {source}")
            kind, ordinal = source.stem.removeprefix("MESA_SHADER_").rsplit("_", 1)
            stages[kind.lower()] = int(ordinal)
        elif row[0] == "V":
            sites[int(row[1])] = "/".join(row[2:5])
        elif row[0] == "N":
            instructions[int(row[1]) * 16] = (row[5], int(row[2]))
    require(set(stages) == {"raygen", "miss", "closest_hit"} and instructions, f"incomplete {bundle}")
    return Program(instructions, sites, stages, hashlib.sha256(raw).hexdigest())


def read_render_log(root):
    log = defaultdict(list)
    stores = {}
    returns = defaultdict(Counter)
    current = None
    with (root / "render.log").open() as stream:
        for line in stream:
            tag = line.partition(" ")[0]
            if tag in ("MULTI_DEVICE", "MULTI_SUBMIT", "MULTI_WAIT", "MULTI_BATCH",
                       "MULTI_PROGRAM", "MULTI_SLOT", "NAK_RT_PROGRAM", "NVK_SIM_TRACE",
                       "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL"):
                log[tag].append(fields(line))
            elif tag in ("gpu_sim_cycle", "gpu_tot_sim_cycle"):
                log[tag].append(int(line.split("=")[1]))
            elif tag == "gpu_occupancy":
                log[tag].append(line.split()[2])
            elif tag == "NAK_RT_DISPATCH":
                d = fields(line)
                current = int(d["kernel"])
                require(current not in stores, "duplicate kernel id")
                stores[current] = {}
                log[tag].append(d)
            elif tag == "STORAGE_IMAGE_WRITE":
                d = fields(line)
                xy = (int(d["x"]), int(d["y"]))
                require(current in stores and xy not in stores[current] and d["binding"] == "2",
                        f"wrong or duplicate image write {current} {xy}")
                stores[current][xy] = bytes.fromhex(d["data"])
            elif line.startswith("GPGPU-Sim RTCORE_RESIDENT_DISPATCH_FRAME_RETURN "):
                d = fields(line.removeprefix("GPGPU-Sim "))
                require(current in stores and d["validated"] == "1", f"invalid shader return in {current}")
                returns[current][d["stage"], int(d["entry_id"])] += int(d["cohort_lane_mask"], 16).bit_count()
    return log, stores, returns


def verify_submissions(log):
    batch = log["MULTI_BATCH"]
    devices = log["MULTI_DEVICE"]
    require(len(devices) == 1 and devices[0]["driver"] == "NVK", "expected one simulated NVK device")
    require([(int(b["batch"]), b["extent"], b["traces"], b["planes"]) for b in batch] ==
            [(i, f"{w}x{h}", "3", "3") for i, (w, h) in enumerate(SHAPES)], "incomplete batches")
    require(len({b["cmd"] for b in batch}) == len({b["fence"] for b in batch}) == 1,
            "command buffer or fence was replaced")
    for tag, keys in (("MULTI_SUBMIT", ("batch", "cmd", "fence")), ("MULTI_WAIT", ("batch", "fence"))):
        require(log[tag] == [{key: b[key] for key in keys} for b in batch],
                f"expected one {tag} per batch on the same objects")
    programs = log["MULTI_PROGRAM"]
    require([p["label"] for p in programs] == ["A","B"] and all(p["group"] == "0" for p in programs)
            and len({p["sbt"] for p in programs}) == len({p["image"] for p in programs}) == 2,
            "pipelines did not use separate group-0 SBTs and images")
    slots = log["MULTI_SLOT"]
    require([int(s["index"]) for s in slots] == [0, 1, 2] and len({s["staging"] for s in slots}) == 3,
            "expected three independent staging buffers")
    return {"profile": devices[0]["profile"], "batches": len(batch), "fence_waits_per_batch": 1,
            "same_command_buffer": True, "same_reset_fence": True,
            "command_buffer": batch[0]["cmd"], "fence": batch[0]["fence"], "programs": programs,
            "staging_buffers": [s["staging"] for s in slots]}


def verify_dispatches(root, log, code, stores, returns):
    dispatches = log["NAK_RT_DISPATCH"]
    require(len(dispatches) == len(log["NVK_SIM_TRACE"]) == 9, "expected nine real NVK dispatches")
    require(all(len(log[tag]) == len(dispatches) for tag in
                ("gpu_sim_cycle", "gpu_tot_sim_cycle", "gpu_occupancy")), "missing dispatch statistics")
    windows = log["VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL"]
    require(not windows or len(windows) == len(dispatches), "incomplete window records")
    kernels = {}
    high_water = 0
    for i, d in enumerate(dispatches):
        bi, slot = divmod(i, 3)
        which = int(slot == 1)
        w, h = SHAPES[bi]
        cols = (w + 31) // 32
        high_water = max(high_water, cols * h)
        uid = int(d["kernel"])
        trace = log["NVK_SIM_TRACE"][i]
        require((int(trace["width"]), int(trace["height"]), int(trace["depth"])) == (w, h, 1),
                f"wrong ICD launch at {uid}")
        directory = root / "mesa/gpgpusimShaders" / f"pipeline_{which}"
        require(Path(d["bundle"]) == directory and (int(d["width"]), int(d["height"])) == (w, h)
                and d["table_grid"] == f"{cols}x{h}" and int(d["table_capacity"]) == high_water,
                f"wrong program, extent or RT table at dispatch {uid}")
        kernel = {"kernel": uid, "program": "AB"[which], "extent": [w, h], "rt_table": [cols, h],
                  "rt_capacity": high_water, "warp_issues": 0, "warp_retirements": 0,
                  "traversal_lanes": 0, "store_lanes": 0, "stage_lanes": Counter()}
        kernels[uid] = (code[which], kernel)
        kernel["gpu_cycles"] = log["gpu_sim_cycle"][i]
        kernel["total_gpu_cycles"] = log["gpu_tot_sim_cycle"][i]
        kernel["gpu_occupancy"] = log["gpu_occupancy"][i]
        previous_total = log["gpu_tot_sim_cycle"][i - 1] if i else 0
        require(previous_total + kernel["gpu_cycles"] == kernel["total_gpu_cycles"], f"invalid GPU clock at {uid}")
        if windows:
            window = windows[i]
            require(int(window["ticks"]) == kernel["gpu_cycles"], f"inconsistent window clock at {uid}")
            kernel["window_count"] = int(window["windows"])
            kernel["batched_core_cycles"] = int(window["window_core_ticks"])
        data = (root / f"batch-{bi}-slot-{slot}.rgba32f").read_bytes()
        expected = b"".join(struct.pack("<4f", x + 64 * which, y, -1 if x & 1 else 1, i + 1)
                            for y in range(h) for x in range(w))
        require(data == expected and len(stores[uid]) == w * h and
                b"".join(stores[uid][(x, y)] for y in range(h) for x in range(w)) == data,
                f"staging and dynamic stores differ for {uid}")
        kernel["rgba32f_bytes"] = len(data)
        kernel["rgba32f_sha256"] = hashlib.sha256(data).hexdigest()
        stage_ids = code[which].stages
        expected_returns = {("miss", stage_ids["miss"]): (w // 2) * h,
                            ("closest_hit", stage_ids["closest_hit"]): ((w + 1) // 2) * h}
        require(returns[uid] == expected_returns, f"wrong shader ID or lane count on return at {uid}")
        kernel["validated_lane_returns"] = {stage: count for (stage, _), count in returns[uid].items()}
    return kernels


def verify_fetch_ranges(log):
    dispatches = log["NAK_RT_DISPATCH"]
    fetch = defaultdict(set)
    for item in log["NAK_RT_PROGRAM"]:
        fetch[item["kernel"]].add((int(item["fetch_base"], 16), int(item["instructions"]) * 16))
    entries = [dispatches[i]["entry"] for i in (0, 1)]
    require(all(d["entry"] == entries[int(i % 3 == 1)] for i, d in enumerate(dispatches)), "wrong raygen entry")
    require(entries[0] != entries[1] and all(len(fetch[e]) == 1 for e in entries), "unstable program address")
    intervals = sorted(next(iter(fetch[e])) for e in entries)
    require(intervals[0][0] + intervals[0][1] <= intervals[1][0], "instruction fetch ranges alias")
    return {entry: next(iter(fetch[entry])) for entry in entries}


def verify_journal(root, kernels):
    issued = {}
    completed = set()
    with (root / "issue").open() as stream:
        for line in stream:
            d = fields(line)
            uid, pc, cycle, kid = int(d["uid"]), int(d["pc"], 16), int(d["cycle"]), int(d["kernel"])
            program, kernel = kernels[kid]
            op, site = program.instructions[pc]
            if line.startswith("NAK_ISSUE "):
                require(uid not in issued and (d["op"], int(d["site"])) == (op, site) and
                        d["object"] == program.sites.get(site, "-"), f"wrong program instruction for {uid}")
                issued[uid] = kid, pc, cycle
                kernel["warp_issues"] += 1
                kernel["first_issue_cycle"] = min(kernel.get("first_issue_cycle", cycle), cycle)
                active = int(d["effect_mask"], 16).bit_count()
                if d["object"] != "-":
                    kernel["stage_lanes"][int(d["object"].split("/")[0])] += active
                if op == "sim.rt_traverse":
                    kernel["traversal_lanes"] += active
                elif op == "sim.image_deref_store":
                    kernel["store_lanes"] += active
            else:
                require(line.startswith("NAK_COMPLETE ") and uid in issued and issued[uid][:2] == (kid, pc)
                        and cycle >= issued[uid][2], f"unmatched retirement {uid}")
                if uid not in completed:
                    kernel["warp_retirements"] += 1
                    completed.add(uid)
                kernel["last_retire_cycle"] = max(kernel.get("last_retire_cycle", cycle), cycle)
    require(issued.keys() == completed, "unretired NAK instructions")
    last = -1
    for program, kernel in kernels.values():
        w, h = kernel["extent"]
        stages = set(program.stages.values())
        require(set(kernel["stage_lanes"]) == stages and all(kernel["stage_lanes"].values())
                and kernel["traversal_lanes"] == kernel["store_lanes"] == w * h,
                f"missing shader execution, rays or stores at {kernel['kernel']}")
        require(kernel["first_issue_cycle"] > last, "overlapping synchronous dispatches")
        last = kernel["last_retire_cycle"]


def verify(root):
    log, stores, returns = read_render_log(root)
    report = verify_submissions(log)
    code = [load_program(root / "mesa/gpgpusimShaders" / f"pipeline_{i}") for i in range(2)]
    require(set(code[0].stages.values()).isdisjoint(code[1].stages.values()), "overlapping registered shader IDs")
    require(code[0].digest != code[1].digest, "expected distinguishable native programs")
    kernels = verify_dispatches(root, log, code, stores, returns)
    report["program_fetch_ranges"] = verify_fetch_ranges(log)
    verify_journal(root, kernels)
    report["bundle_sha256"] = [p.digest for p in code]
    report["dispatches"] = [kernel for _, kernel in kernels.values()]
    return report


def compare_profiles(root, report, other_root):
    other = verify(other_root)
    require({report["profile"], other["profile"]} == {"optimized", "reference"},
            "expected one optimized and one reference capture")
    for capture in (report, other):
        dispatches = capture["dispatches"]
        require(all("window_count" in d for d in dispatches), "missing causal-window statistics")
        windows = sum(d["window_count"] for d in dispatches)
        ticks = sum(d["batched_core_cycles"] for d in dispatches)
        if capture["profile"] == "optimized":
            require(ticks > windows > 0, "optimized capture never exercised a multi-cycle window")
        else:
            require(ticks == windows == 0, "reference capture batched core cycles")
    require(report["bundle_sha256"] == other["bundle_sha256"], "profiles compiled different code")
    result = compare_issue_cycles(root, other_root)
    result.update(first_profile=report["profile"], second_profile=other["profile"])
    result["same_occupancy"] = True
    for k, other_k in zip(report["dispatches"], other["dispatches"], strict=True):
        for field in ("kernel", "program", "extent", "rgba32f_sha256"):
            require(k[field] == other_k[field], f"profile mismatch in {field}")
        end_delta = k["total_gpu_cycles"] - other_k["total_gpu_cycles"]
        result["per_dispatch"][k["kernel"]]["total_gpu_cycle_difference"] = end_delta
        if end_delta:
            result["exact_absolute_cycles"] = False
        result["same_occupancy"] &= k["gpu_occupancy"] == other_k["gpu_occupancy"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare-profile", type=Path, help="require identical absolute issue and completion cycles")
    args = parser.parse_args()
    root = args.directory.resolve()
    result = verify(root)
    if args.compare_profile:
        result["profile_comparison"] = compare_profiles(root, result, args.compare_profile.resolve())
    print(json.dumps(result, indent=2))
    if args.compare_profile and not result["profile_comparison"]["exact_absolute_cycles"]:
        raise SystemExit("NAK absolute issue, retirement or dispatch-end cycles differ")
    if args.compare_profile and not result["profile_comparison"]["same_occupancy"]:
        raise SystemExit("reported occupancy differs between profiles")
