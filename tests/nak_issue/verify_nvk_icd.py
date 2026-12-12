"""Validate a driver migration against the previous strict render, PTX and RTX 5060."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from compare_nvk_scene import compare, pipeline
from issue_cycles import compare_issue_cycles
from rt_scene import require


def code_files(run):
    root = run / "mesa/gpgpusimShaders"
    files = [*(root / "pipeline_0").glob("*.ptx"),
             *(root / "pipeline_0.native").glob("*.nak")]
    return {p.relative_to(root): p.read_bytes() for p in files}


def staging_planes(run, size):
    require(json.loads((run / "run.json").read_text())["exit_code"] == 0, f"{run} failed")
    with (run / "render.log").open() as log:
        require(sum(line.startswith("RT_IMAGE_READBACK completion=fence") for line in log) == 1,
                f"{run} lacks a single completed Vulkan readback")
    planes = [(run / f"binding-{b}.rgba32f").read_bytes() for b in (1, 2)]
    require(all(len(data) == size for data in planes), f"{run} has truncated staging images")
    return planes


def binding_test(direct, swapped, width, height):
    pixels = width * height
    accum, output = staging_planes(direct, pixels * 16)
    require(staging_planes(swapped, pixels * 16) == [output, accum],
            "physical images did not exchange values")
    for i in range(pixels):
        start = 16 * i
        rgb, alpha = slice(start, start + 12), slice(start + 12, start + 16)
        require(accum[rgb] == output[rgb] and accum[alpha] == struct.pack("<f", i + 1)
                and output[alpha] == struct.pack("<f", 1), f"wrong channel at pixel {i}")
    return {"pixels_per_image": pixels, "unequal_direct_pixels": pixels - 1,
            "swapped_images_match": True,
            "direct_sha256": [hashlib.sha256(p).hexdigest() for p in (accum, output)]}


def verify_scene(args):
    result = compare(args.scene, args.hardware, raw_storage=True, require_whole=True,
                     mixed=args.case == "mixed", require_icd_readback=True,
                     original_ptx=args.original_ptx)
    before = json.loads(args.baseline_summary.read_text())["cases"][args.case]
    modules = code_files(args.scene / "nak")
    require(modules and modules == code_files(args.previous),
            "driver change altered functional PTX or timing NAK")
    for binding, plane in result["storage_images"].items():
        require(plane["sha256"]["nak"] == before["strict_sha256_matches_previous"][str(binding)],
                f"binding {binding} differs from the previous strict run")
        require(plane["different_u32_words"] == before["different_rgba32f_u32"][str(binding)],
                f"binding {binding} changed the three-way word difference counts")
    result["identical_compiler_artifacts"] = sorted(str(p) for p in modules)
    if args.timing_reference:
        current, reference = args.scene / "nak", args.timing_reference
        require(pipeline(reference) == result["pipeline"] and code_files(reference) == modules,
                "timing reference compiled different shaders")
        size = result["width"] * result["height"] * 16
        require(staging_planes(current, size) == staging_planes(reference, size),
                "timing profiles wrote different staging bytes")
        clocks = []
        occupancy = []
        for run, profile in ((current, "optimized"), (reference, "reference")):
            totals = []
            samples = []
            profiles = []
            with (run / "render.log").open("rb") as log:
                for line in log:
                    if line.startswith(b"SIM_PROFILE "):
                        profiles.append(line.split()[1].decode())
                    elif b"gpu_tot_sim_cycle = " in line:
                        totals.append(int(line.split(b"gpu_tot_sim_cycle = ")[1].split()[0]))
                    elif b"gpu_occupancy = " in line:
                        samples.append(line.split(b"gpu_occupancy = ")[1].split()[0].decode())
            require(profiles == [profile], f"expected a {profile} capture in {run}")
            require(len(totals) == len(samples) == 1, f"expected one completed dispatch in {run}")
            clocks.append(totals[0])
            occupancy.append(samples[0])
        timing = compare_issue_cycles(current, reference)
        timing.update(optimized_gpu_cycles=clocks[0], reference_gpu_cycles=clocks[1])
        timing["exact_absolute_cycles"] &= clocks[0] == clocks[1]
        timing.update(optimized_occupancy=occupancy[0], reference_occupancy=occupancy[1],
                      same_occupancy=occupancy[0] == occupancy[1])
        result["reference_timing"] = timing
    if args.lavapipe:
        require(pipeline(args.lavapipe) == result["pipeline"], "fresh Lavapipe pipeline inputs changed")
        require(code_files(args.lavapipe) == modules, "fresh Lavapipe compiler outputs changed")
        byte_count = result["width"] * result["height"] * 16
        require(staging_planes(args.lavapipe, byte_count) == staging_planes(args.scene / "nak", byte_count),
                "fresh Lavapipe and NVK staging bytes differ")
        result["fresh_lavapipe_strict"] = {"pipeline_inputs_match": True, "compiler_files": len(modules),
                                           "identical_staging_bytes_per_binding": byte_count}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="test", required=True)
    frame = subs.add_parser("scene")
    for name in ("scene", "hardware", "previous", "baseline_summary"):
        frame.add_argument(name, type=Path)
    frame.add_argument("case")
    frame.add_argument("--lavapipe", type=Path, help="fresh strict Lavapipe capture with fenced staging copies")
    frame.add_argument("--original-ptx", type=Path, help="archived baseline PTX module directory")
    frame.add_argument("--timing-reference", type=Path, help="require exact cycles against a reference-profile render")
    swap = subs.add_parser("bindings")
    for name in ("direct", "swapped"):
        swap.add_argument(name, type=Path)
    for name in ("width", "height"):
        swap.add_argument(name, type=int)
    args = parser.parse_args()
    if args.test == "bindings":
        result = binding_test(args.direct, args.swapped, args.width, args.height)
    else:
        result = verify_scene(args)
    print(json.dumps(result, indent=2))
    if "reference_timing" in result and not result["reference_timing"]["exact_absolute_cycles"]:
        raise SystemExit("scene absolute issue, retirement or dispatch-end cycles differ")
    if "reference_timing" in result and not result["reference_timing"]["same_occupancy"]:
        raise SystemExit("scene occupancy differs between profiles")


if __name__ == "__main__":
    main()
