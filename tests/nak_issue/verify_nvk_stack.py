"""Validate nvk_stack_probe runs against linked RTIR and unmodified dispatches."""
import argparse
import json
from pathlib import Path
import re

from issue_cycles import compare_issue_cycles
from rt_scene import require


KINDS = {256: ("RAYGEN", 0), 512: ("ANY_HIT", 2), 1024: ("CLOSEST_HIT", 1),
         2048: ("MISS", 0), 4096: ("INTERSECTION", 3), 8192: ("CALLABLE", 0)}
QUERY = re.compile(r"STACK_QUERY group=(\d+) slot=(\d+) stage=(\d+) type=(\d+) bytes=(\d+)")


def verify_members(run, text, expected_members=11):
    program = json.loads((run / "mesa/gpgpusimShaders/pipeline_0.native/pipeline.rtir").read_text())
    shaders = {shader["file"]: shader for shader in program["stages"]}
    maxima = dict.fromkeys(KINDS, 0)
    members, queried = set(), set()
    for record in QUERY.findall(text):
        group, slot, index, stage, size = map(int, record)
        kind, expected_slot = KINDS[stage]
        shader = shaders.get(f"MESA_SHADER_{kind}_{index}.ptx")
        require((group, slot) not in members and slot == expected_slot, f"bad member {record}")
        require(shader is not None, f"bad stage {record}")
        frames = [fn["frame_bytes"] for fn in shader["functions"].values()]
        require(size == max(frames), f"bad frame size {record}, linked frames {frames}")
        members.add((group, slot))
        queried.add(shader["file"])
        maxima[stage] = max(size, maxima[stage])
    require(len(members) == expected_members, f"unexpected number of member queries in {run}")
    if "NVK_SIM_STAGE_SET " in text:
        require(queried == shaders.keys(), "stack queries differ from referenced stages")
    depth = program["trace_depth"]
    terminal = max(maxima[1024], maxima[2048])
    default = (maxima[256] + min(depth, 1) * max(terminal, maxima[4096] + maxima[512])
               + max(depth - 1, 0) * terminal + 2 * maxima[8192])
    return default, len(members)


def verify(root, case, budget, overflow=None, expected_members=11):
    static = root / "abi" / case / "nak"
    run = root / f"dynamic-{budget}" / "abi" / case / "nak"
    log = (run / "render.log").read_text(errors="replace")
    default, members = verify_members(run, log, expected_members)
    code = json.loads((run / "run.json").read_text())["exit_code"]
    entry = dict(case=case, budget=budget, default=default, queries=members)
    if overflow:
        expected = f"NVK_SIM_STACK_OVERFLOW budget={budget} required={budget+1} function={overflow}"
        require(code == 134 and expected in log and "RT_IMAGE_READBACK completion=fence" not in log,
                f"expected an isolated reject at {overflow} in {run}")
        return dict(entry, overflow=overflow)
    require(code == 0 and json.loads((static / "run.json").read_text())["exit_code"] == 0,
            f"execution failed in {run} or {static}")
    require(f"NVK_SIM_STACK budget={default} peak={budget}" in (static / "render.log").read_text(),
            f"bad static stack in {static}")
    require(f"NVK_SIM_STACK budget={budget} peak={budget}" in log, f"bad dynamic stack in {run}")
    require(log.count("RT_IMAGE_READBACK completion=fence") == 1, f"missing readback in {run}")
    for binding in (1, 2):
        image = f"binding-{binding}.rgba32f"
        data = (run / image).read_bytes()
        require(len(data) == 4 * 4 * 16 and data == (static / image).read_bytes(),
                f"mismatch in {run / image}")
    cycles = compare_issue_cycles(run, static)
    require(cycles["exact_absolute_cycles"], f"stack state altered issue or retirement in {run}")
    return dict(entry, matched_warp_instructions=cycles["matched_dynamic_warp_instructions"],
                peak=budget, matching_images=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing abi/ and dynamic-*/abi/")
    root = parser.parse_args().root
    print(json.dumps([verify(root, "accepted", 592), verify(root, "ignored", 592),
                      verify(root, "callable", 576),
                      verify(root, "accepted", 591, "__rt_sm_terminal_6"),
                      verify(root, "callable", 575, "__rt_sm_callable_entry_10")], indent=2))
