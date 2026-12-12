"""Cross-check a completed NVK release run against its raw staging images."""
import argparse
import hashlib
import json
from pathlib import Path

from run_nvk_contracts import CASES
from verify_nvk_icd import binding_test, code_files, require, staging_planes


def load(path):
    return json.loads(path.read_text())


def compare_scene(case, run, previous, hardware):
    data = load(run / "validation.json")
    width, height = (33, 17) if case == "instance" else (64, 64)
    require((data["width"], data["height"]) == (width, height), case + " extent")
    issues = data["total_warp_issues"]
    require(issues == data["completed_warp_instructions"] > 0, case + " retirement")
    require(not (run / "nak/mesa/src").is_symlink(), case + " mounted legacy source")
    code = code_files(run / "nak")
    require(code and code == code_files(previous / "nak"), case + " changed shader code")
    require(sorted(map(str, code)) == data["identical_compiler_artifacts"], case + " artifact set")
    if case == "instance":
        calls = {r["stage"]: (r["lane_calls"], r["validated_lane_returns"])
                 for r in data["whole_nvk"]["cross_stage"]}
        require(calls.get("any_hit") == (1122, 1122), "Scene 34 Any-Hit")
        require(calls.get("closest_hit") == (561, 561), "Scene 34 Closest-Hit")
        require(data["whole_nvk"]["image_write_lanes"] == {"1": 561, "2": 561},
                "Scene 34 image write masks")
    images = {}
    for backend in ("nak", "ptx"):
        capture = run / backend
        result = load(capture / "run.json")
        require(result["exit_code"] == 0 and result["two_staging_planes"], str(capture))
        images[backend] = staging_planes(capture, width * height * 16)
        for binding, image in enumerate(images[backend], 1):
            archived = previous / backend / f"binding-{binding}.rgba32f"
            require(image == archived.read_bytes(), f"{case} {backend} changed {binding}")
    images["5060"] = [(hardware / f"binding-{i}.rgba32f").read_bytes() for i in (1, 2)]
    pixels = []
    for i in range(2):
        plane = data["storage_images"][str(i + 1)]
        for backend, planes in images.items():
            require(len(planes[i]) == width * height * 16, case + " raw length")
            require(hashlib.sha256(planes[i]).hexdigest() == plane["sha256"][backend],
                    f"{case} stale hashes for {backend}")
        counts = {}
        for a, b in (("nak", "ptx"), ("nak", "5060"), ("ptx", "5060")):
            x, y = images[a][i], images[b][i]
            key = f"{a}_vs_{b}"
            counts[key] = sum(x[j:j+16] != y[j:j+16] for j in range(0, len(x), 16))
            if case in ("instance", "mixed"):
                require(x == y, f"{case} binding {i+1} {key} mismatch")
        require(counts == plane["different_pixels"], case + " changed pixel counts")
        pixels.append(counts)
    return dict(issued_and_retired=issues, matching_code_files=len(code),
                different_pixels=pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "contracts", "previous", "hardware"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    root = args.release
    matrix = load(args.contracts / "summary.json")
    require(set(matrix) == set(CASES) and all(row["pass"] for row in matrix.values()),
            "incomplete or failed API matrix")
    profile = load(root / "profiles.json")
    match = profile["profile_comparison"]
    require(profile["same_command_buffer"] and profile["same_reset_fence"] and
            len(profile["dispatches"]) == 9 and match["same_occupancy"] and
            match["exact_absolute_cycles"] and
            match["matched_dynamic_warp_instructions"] == match["completion_records"] == 71817,
            "multi-pipeline profile comparison")
    stack = load(root / "stack.json")
    require({(row["case"], row["budget"], "overflow" in row) for row in stack} == {
        ("accepted", 592, False), ("ignored", 592, False), ("callable", 576, False),
        ("accepted", 591, True), ("callable", 575, True)}, "stack matrix")
    scenes = {}
    for case in ("instance", "mixed", "cornell", "shadow", "weekend"):
        scenes[case] = compare_scene(case, root / "scenes" / case,
                                     args.previous / case, args.hardware / case)
    swaps = [
        binding_test(root / "unique-33/direct", root / "unique-33/swapped", 33, 17),
        binding_test(root / "scenes/mixed/nak", root / "swapped", 64, 64),
    ]
    print(json.dumps(dict(contracts=len(matrix), matched_instructions=match[
        "matched_dynamic_warp_instructions"], scenes=scenes, bindings=swaps), indent=2))


if __name__ == "__main__":
    main()
