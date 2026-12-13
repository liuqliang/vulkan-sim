"""Check 4x4 recursive RayTracer captures for shader types 8 through 11."""
import argparse
import re
import struct
from pathlib import Path

from issue_cycles import compare_issue_cycles
from rt_scene import require

COLORS = {8: (.125, .875, .25, 0.), 9: (.125, .25, .875, 0.), 10: (.625, .375, .125, 0.)}


def check(root, scene, shader, profile):
    log = (root / "render.log").read_text(errors="replace")
    require(f"SIM_PROFILE {profile}" in log and "NAK_RT_DISPATCH kernel=" in log and
            "PRIVATE139_WARP_PRIORITY_FAULT" not in log, f"bad dispatch in {root}")
    trap = "RT model validation: compiler continuation trap"
    if shader == 11:
        issue = (root / "issue").read_text()
        require(trap in log and "RT_IMAGE_READBACK completion=fence" not in log and
                re.search(r"op=isetp.ge.u32 .*object=2/0/43 ", issue) and
                re.search(r"op=sel .*object=2/0/44 ", issue), f"missing depth guard in {root}")
        return
    require(trap not in log and "RT_IMAGE_READBACK completion=fence source=application" in log,
            f"no fence readback in {root}")
    active = set()
    restored = retained = 0
    for action, fields in re.findall(r"RECURSIVE_TRACE_PARENT_OWNER_(SUSPEND|RESTORE) (.*)", log):
        d = dict(re.findall(r"(\w+)=(\w+)", fields))
        key = tuple(d[k] for k in ("owner_hw_sid", "warp_id", "parent_warp_uid"))
        if action == "SUSPEND":
            require(key not in active and d["parent_software_record_retained"] == "1", str(key))
            active.add(key)
            retained += int(d["parent_rt_owner_retained"])
        else:
            require(key in active and d["validated"] == "1", str(key))
            active.remove(key)
            restored += 1
    require(not active and restored > 0 and (scene or shader == 10 or retained > 0),
            f"unpaired or untested parent in {root}")
    final = re.findall(r"RTCORE_KHR_LIFECYCLE_FINAL (.*)", log)
    require(final and all(f"{k}=0 " in final[-1] for k in
                          ("live_frames", "live_children", "live_returns", "semantic_faults")),
            f"invalid lifecycle in {root}")
    first, second = [(root / f"binding-{n}.rgba32f").read_bytes() for n in (1, 2)]
    require(len(first) == 256 and first == second, f"bad images in {root}")
    hits = 16 if shader == 10 else (6 if scene == 34 else 4)
    require(list(struct.iter_unpack("<4f", first)).count(COLORS[shader]) == hits,
            f"incorrect recursive payload in {root}")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=int, choices=(0, 34))
    parser.add_argument("optimized", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    for shader in range(8, 12):
        opt, ref = args.optimized / str(shader), args.reference / str(shader)
        require(check(opt, args.scene, shader, "optimized") == check(ref, args.scene, shader, "reference"),
                f"image mismatch in {opt}")
        if shader == 11:
            print(args.scene, shader, "depth trap")
        else:
            cycles = compare_issue_cycles(opt, ref)
            count = cycles["matched_dynamic_warp_instructions"]
            require(cycles["exact_absolute_cycles"] and count == cycles["completion_records"], str(cycles))
            print(args.scene, shader, count, "issues and completions matched")
