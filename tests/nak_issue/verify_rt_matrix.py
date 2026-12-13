"""Check one strict RayTracer capture per shader type in directories 0 through 29."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

from issue_cycles import read_cycles
from rt_scene import require
from verify_recursive_priority import check as check_recursion


def validate(root, shader, baseline):
    scene = 34 if shader == 29 else 33 if shader in (16, 17, 18, 19, 20, 26, 27, 28) else 0
    width, height = (3, 1) if shader == 21 else (4, 4)
    log = (root / "render.log").read_text(errors="replace")
    require("SIM_BACKEND nvk frontend=nvk nak=timing" in log and
            "NVK_SIM_LINK " in log and "NVK_SIM_TRACE " in log and
            re.search(rf"NAK_RT_DISPATCH kernel=\d+ .*width={width} height={height} ", log),
            f"missing strict launch in {root}")
    if shader in (8, 9, 10, 11):
        check_recursion(root, scene, shader, "optimized")
    if shader == 11:
        require(not list(root.glob("binding-*.rgba32f")), "unexpected output after guard")
        return dict(scene=scene, expected_depth_trap=True)
    require(log.count("RT_IMAGE_READBACK completion=fence source=application") == 1 and
            "RT_IMAGE_OUTPUT " in log and "NAK_ISSUE_ERROR" not in log, str(root))
    require(re.search(r"RTCORE_KHR_LIFECYCLE_FINAL .*live_frames=0 .*live_children=0 "
                      r"live_returns=0 semantic_faults=0 .*conservation_valid=1", log),
            f"RT lifetime failure in {root}")
    warps, _, retired = read_cycles(root)
    calls = 0
    pixels = 0
    for events in warps.values():
        depth, stores = Counter(), Counter()
        for (_, _, _, _, role, _, mask), _, completions in events:
            require(len(completions) == 1, f"missing or extra retirement in {root}")
            if role not in ("call", "ret", "image_deref_store"):
                continue
            active = int(mask, 16)
            while active:
                lane = active & -active
                active ^= lane
                require(depth[lane] >= 0, f"work after entry return in {root}")
                if role == "image_deref_store":
                    stores[lane] += 1
                elif role == "call":
                    depth[lane] += 1
                    calls += 1
                else:
                    depth[lane] -= 1
        require(depth.keys() == stores.keys() and all(d == -1 for d in depth.values()) and
                all(v == 2 for v in stores.values()), f"unbalanced per-lane call or store in {root}")
        pixels += len(stores)
    require(pixels == width * height, f"wrong lane count in {root}")
    digests = []
    for binding in (1, 2):
        name = f"binding-{binding}.rgba32f"
        data = (root / name).read_bytes()
        require(len(data) == pixels * struct.calcsize("<4f"), f"bad readback in {root}")
        if baseline:
            require(data == (baseline / name).read_bytes(), f"changed legacy capture {baseline / name}")
        digests.append(hashlib.sha256(data).hexdigest())
    return dict(scene=scene, pixels=pixels, issue_retire_pairs=retired, lane_calls=calls,
                checked_baseline=bool(baseline), sha256=digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--before", type=Path, help="pre-P0 audit captures, with 22 successful shaders")
    args = parser.parse_args()
    report = {}
    for shader in range(30):
        prior = args.before and args.before / str(shader)
        if shader in (4, 8, 9, 11, 21, 23, 24, 25):
            prior = None
        report[shader] = validate(args.root / str(shader), shader, prior)
    print(json.dumps(report, indent=2))
