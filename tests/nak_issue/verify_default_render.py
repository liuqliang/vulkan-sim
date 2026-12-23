"""Exercise the default RayTracer launcher without a driver override or interposer."""
import argparse
from collections import Counter
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from PIL import Image
from compare_nvk_scene import pipeline, referenced_stages, whole_nvk
from rt_scene import SIM, require


def render(args, out, hw):
    args_list = json.loads((hw / "run.json").read_text())["args"]
    options = dict(zip(args_list[::2], args_list[1::2]))
    out.mkdir(parents=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("VULKAN_SIM_NVK_", "VULKAN_SIM_NAK_", "RAYTRACER_")) or key in {
            "SIM_BACKEND", "SIM_RUNTIME", "SIM_PROCESS_LD_PRELOAD", "SIM_EXEC_MODE",
            "MESA_ROOT", "MESA_PATH", "RT_READBACK_DIR", "PTX_SIM_USE_PTX_FILE", "PTX_SIM_MODE_FUNC",
            "GPGPUSIM_ROOT", "RAYTRACING_ROOT", "WORKSPACE_ROOT", "VULKAN_SIM_RT_FRONTEND",
            "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "LD_PRELOAD",
        }:
            env.pop(key)
    for name in ("width", "height", "samples", "max-samples", "scene", "shader-type", "shadowrays"):
        key = "SHADOW_RAYS" if name == "shadowrays" else name.upper().replace("-", "_")
        env[key] = options["--" + name]
    if args.case == "mixed":
        # Keep the ordinary renderer untouched while substituting just raygen.
        renderer = out / "mixed-renderer"
        (renderer / "Scenes").mkdir(parents=True)
        source = args.renderer / "build/linux"
        dst = renderer / "build/linux"
        (dst / "bin").mkdir(parents=True)
        shutil.copyfile(source / "bin/RayTracer", dst / "bin/RayTracer")
        (dst / "bin/RayTracer").chmod(0o755)
        shutil.copytree(source / "assets", dst / "assets")
        subprocess.run(["glslangValidator", "--target-env", "vulkan1.2", "-V",
                        Path(__file__).with_name("warp_mixed.rgen"), "-o",
                        dst / "assets/shaders/TraceSemantic.rgen.spv"], check=True)
        env["RAYTRACING_ROOT"] = str(renderer)
    else:
        env["RAYTRACING_ROOT"] = str(args.renderer.resolve())
    env.update(SIM_CPU_LIST=args.cpu_list, SIM_SUPPRESS_PROCESS_STDOUT="0",
               GPGPUSIM_RUN_WORK_DIR=str(out / "build/linux/bin"), OUTPUT_DIR=str(out / "out"),
               VULKAN_SIM_ARTIFACT_DIR=str(out / "mesa"), RAYTRACER_READBACK_DIR=str(out),
               VULKAN_SIM_RT_EVENT_TRACE=str(out / "events"), VULKAN_SIM_NAK_TRACE="1",
               VULKAN_SIM_NAK_TRACE_FILE=str(out / "issue"), VULKAN_SIM_STORAGE_IMAGE_AUDIT="1")
    if args.case == "instance":
        env["ISPASS_SM_RESULT_OBSERVER"] = "1"
    with (out / "render.log").open("w") as log:
        subprocess.run(["bash", args.launcher.resolve()], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def artifacts(run):
    root = run / "mesa/gpgpusimShaders"
    names = [*(root / "pipeline_0").glob("*.ptx"), *(root / "pipeline_0.native").glob("*.nak"),
             root / "pipeline_0.native/pipeline.rtir"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in names}


def verify_clock_removal(source, out, previous, hardware_stage):
    """Rebuild the exact old and new GLSL revisions before accepting the input change."""
    source = source.resolve()
    text = source.read_text()
    require("clockARB" not in text and text.count("void main()") == 1, "unexpected raygen source")
    original = text.replace("#version 460\n", "#version 460\n"
                            "#extension GL_ARB_gpu_shader_int64 : require\n"
                            "#extension GL_ARB_shader_clock : require\n", 1)
    original = re.sub(r"(void main\(\)\s*{\n)",
                      r"\1\tconst uint64_t clock = Camera.ShowHeatmap ? clockARB() : 0;\n\n",
                      original, count=1)
    hashes = []
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / source.name
        binary = path.with_suffix(".spv")
        for root, glsl in ((previous, original), (out, text)):
            path.write_text(glsl)
            subprocess.run(["glslangValidator", "--target-env", "vulkan1.2", "-V",
                            "-I" + str(source.parent), path, "-o", binary], check=True,
                           stdout=subprocess.DEVNULL)
            data = binary.read_bytes()
            stage = root / "mesa/gpgpusimShaders/pipeline_0.nvk/stage-0.spv"
            require(data == stage.read_bytes(), f"raygen source does not reproduce {stage}")
            hashes.append(hashlib.sha256(data).hexdigest())
    old, new = hashes
    require(old != new and old == hardware_stage["sha256"], "wrong clock migration reference")
    # All bytes except the one source digest in the frozen program must match.
    rel = "mesa/gpgpusimShaders/pipeline_0.native/pipeline.rtir"
    before, after = (previous / rel).read_bytes(), (out / rel).read_bytes()
    require(before.count(old.encode()) == 1 and before.replace(old.encode(), new.encode()) == after,
            "changes beyond the raygen SPIR-V digest in RTIR")
    return {"historical_spirv": old, "current_spirv": new}


def compare_inputs(reference, out, hardware, report):
    """Permit a new compiler only when the actual stage inputs are unchanged."""
    def inputs(run):
        root = run / "mesa/gpgpusimShaders/pipeline_0.nvk"
        result = {}
        for file in root.glob("stage-*.nvk/input.json"):
            data = json.loads(file.read_text())
            spv = file.parent.with_suffix(".spv")
            require(hashlib.sha256(spv.read_bytes()).hexdigest() == data["spirv_sha256"],
                    f"shader input mismatch {spv}")
            for key in ("spv", "output"):
                data[key] = Path(data[key]).name
            result[file.parent.name] = data
        capture = {p.name: p.read_bytes() for p in root.glob("stage-*.spv*")}
        return result, capture

    modules, capture = inputs(reference)
    current, recapture = inputs(out)
    active = referenced_stages(hardware)
    declared = set(range(len(hardware["stages"])))
    require(capture == recapture and {f"stage-{i}.spv" for i in declared} <= capture.keys(),
            "SPIR-V or specialization data changed")
    expected = {f"stage-{i}.nvk" for i in active}
    require(current.keys() == expected and all(modules.get(k) == v for k, v in current.items()),
            "changed or missing referenced shader")
    root = out / "mesa/gpgpusimShaders/pipeline_0.nvk"
    for suffix in ("nvk", "request.json"):
        require({p.name for p in root.glob(f"stage-*.{suffix}")} ==
                {f"stage-{i}.{suffix}" for i in active}, f"incorrect {suffix} stage set")
    mask = sum(1 << i for i in active)
    tag = f"NVK_SIM_STAGE_SET first=0 declared={len(declared)} compiled={len(active)} mask={mask:#x}"
    with (out / "render.log").open() as log:
        require(sum(tag in line for line in log) == 1, "incorrect shader selection")
    report["unchanged_modules"] = len(declared)
    report["compiled_ids"] = sorted(active)
    report["skipped_ids"] = sorted(declared - active)
    return {Path(modules[k]["output"]).with_suffix(ext).name
            for k in modules.keys() - expected for ext in (".ptx", ".nak")}


def check_stack(out, ir, hardware):
    """Check the VST1 table and static stack budget by original stage ID."""
    sizes = Counter()
    frames = {s["file"]: max(fn["frame_bytes"] for fn in s["functions"].values())
              for s in ir["stages"]}
    ids = sorted(referenced_stages(hardware))
    depth = ir["trace_depth"]
    table = bytearray(struct.pack("<4sII", b"VST1", len(ids), depth))
    directory = out / "mesa/gpgpusimShaders/pipeline_0"
    for sid in ids:
        stage = int(hardware["stages"][sid]["stage"])
        req = json.loads((directory.with_suffix(".nvk") / f"stage-{sid}.request.json").read_text())
        size = frames[Path(req["output"]).name]
        sizes[stage] = max(sizes[stage], size)
        table.extend(struct.pack("<III", sid, stage, size))
    # These five fixtures do not access inline SBT data.
    require((directory / "stack.bin").read_bytes() == table, "incorrect linked stack table")
    terminal = max(sizes[1024], sizes[2048])
    budget = (sizes[256] + min(depth, 1) * max(terminal, sizes[4096] + sizes[512])
              + max(depth - 1, 0) * terminal + 2 * sizes[8192])
    with (out / "render.log").open() as log:
        rows = [m for line in log if (m := re.search(r"NVK_SIM_STACK budget=(\d+) peak=(\d+)", line))]
    require(len(rows) == 1 and int(rows[0][1]) == budget >= int(rows[0][2]), "bad stack budget")
    return dict(budget=budget, peak=int(rows[0][2]), raygen=sizes[256])


def retirement_counts(issue):
    live = {}
    counts = Counter()
    for line_number, line in enumerate(issue.open(), 1):
        event, *args = line.split()
        row = dict(v.split("=", 1) for v in args)
        uid = (row["kernel"], row["uid"])
        cycle = int(row["cycle"])
        if event == "NAK_ISSUE":
            if uid in live:
                raise ValueError(f"{issue}:{line_number} duplicate issue {uid} after {live[uid]}")
            live[uid] = row["pc"], cycle
        else:
            if event != "NAK_COMPLETE" or uid not in live:
                raise ValueError(f"{issue}:{line_number} orphan NAK retirement {line.rstrip()}")
            pc, start = live.pop(uid)
            if pc != row["pc"] or cycle < start:
                raise ValueError(f"{issue}:{line_number} issued {(pc, start)} but got {line.rstrip()}")
        counts[event] += 1
    if live:
        raise ValueError(f"{issue} unfinished NAK instructions {next(iter(live.items()))}")
    return counts


def compare(case, out, hw, previous, clock_source=None, recompiled_from=None):
    width, height = (33, 17) if case == "instance" else (64, 64)
    tags = ("SIM_BACKEND nvk frontend=nvk nak=timing", "NVK_SIM_DEVICE ", "NVK_SIM_LINK ",
            "RT_NAK_ADMISSION ", "NAK_RT_DISPATCH kernel=", "RT_IMAGE_READBACK completion=fence source=application",
            "RT_IMAGE_OUTPUT ")
    found = Counter()
    # stdout can be in the middle of a buffered disassembly line when
    # stderr emits the dispatch. Require the actual geometry and entry.
    dispatch = re.compile(r"NAK_RT_DISPATCH kernel=\d+ entry=\S+ bundle=\S+ "
                          rf"width={width} height={height} table_grid=")
    with (out / "render.log").open() as log:
        for line in log:
            if "NAK_RT_DISPATCH kernel=" in line:
                require(dispatch.search(line), "wrong NAK dispatch dimensions")
                found[tags[4]] += 1
            elif line.startswith(tags):
                if line.startswith(("RT_NAK_ADMISSION ", "NVK_SIM_DEVICE ")):
                    require("sm=120" in line.split(), "unexpected compilation target")
                found.update(tag for tag in tags if line.startswith(tag))
    require(all(found[t] for t in tags) and found[tags[-2]] == 1, "incomplete NVK render")
    with Image.open(out / "SCENE.png") as png:
        require(png.size == (width, height), "incorrect PNG extent")
        png.verify()
    counts = retirement_counts(out / "issue")
    require(counts["NAK_ISSUE"] == counts["NAK_COMPLETE"] > 0, "unretired NAK instructions")
    code = artifacts(out)
    reference = artifacts(previous / "nak")
    hardware = pipeline(hw)
    report = dict(case=case, counts=counts, files=len(code), images={})
    if recompiled_from:
        require(not clock_source, "use the already migrated input as reference")
        removed = compare_inputs(recompiled_from, out, hardware, report)
        prior = json.loads((recompiled_from / "validation.json").read_text())
        require(prior["case"] == case, "wrong recompile reference")
        if "removed_unused_clock" in prior:
            migration = prior["removed_unused_clock"]
            stage = hardware["stages"][0]
            require(stage["sha256"] == migration["historical_spirv"], "wrong hardware module")
            stage["sha256"] = migration["current_spirv"]
            report["removed_unused_clock"] = migration
        reference = artifacts(recompiled_from)
        require(code.keys() == reference.keys() - removed, "changed set of compiler outputs")
        report["changed_files"] = sorted(k for k, v in code.items() if reference[k] != v)
    elif clock_source:
        require(case in ("cornell", "weekend"), "unexpected clock migration case")
        stage = hardware["stages"][0]
        report["removed_unused_clock"] = verify_clock_removal(clock_source, out, previous / "nak", stage)
        stage["sha256"] = report["removed_unused_clock"]["current_spirv"]
        del code["pipeline.rtir"], reference["pipeline.rtir"]
    if not recompiled_from:
        require(code == reference, "PTX, NAK or frozen RTIR differs from reference")
    for binding in (1, 2):
        name = f"binding-{binding}.rgba32f"
        data = (out / name).read_bytes()
        require(len(data) == width * height * 16, f"bad readback size for {name}")
        require(data == (previous / "nak" / name).read_bytes(), f"NAK regression on {name}")
        if recompiled_from:
            require(data == (recompiled_from / name).read_bytes(), f"compiler regression on {name}")
        stats = {"sha256": hashlib.sha256(data).hexdigest()}
        for key, root in (("5060", hw), ("ptx", previous / "ptx")):
            other = (root / name).read_bytes()
            require(len(other) == len(data), f"invalid {key} reference")
            stats[key] = sum(x != y for x, y in zip(memoryview(data).cast("I"), memoryview(other).cast("I")))
            if case in ("instance", "mixed"):
                require(stats[key] == 0, f"{name} differs from {key}")
        report["images"][binding] = stats
    program = out / "mesa/gpgpusimShaders/pipeline_0.native"
    ir = json.loads((program / "pipeline.rtir").read_text())
    require(ir.get("target_sm") == 120 and ir["nvk_sources"] and
            all(s.get("sm") == 120 for s in ir["nvk_sources"].values()),
            "missing or mixed SM120 stages")
    with (program / "pipeline.nak").open() as bundle:
        require(bundle.readline().strip() == "NAK-SM120-RT-v2", "stale RT executable")
    for stage in ir["stages"]:
        with (program.with_suffix("") / stage["file"]).open() as ptx:
            require(ptx.readline().strip() == ".version 8.7" and
                    ptx.readline().strip() == ".target sm_120", "wrong PTX target")
    report["target_sm"] = ir["target_sm"]
    if recompiled_from:
        report["stack"] = check_stack(out, ir, hardware)
    details = whole_nvk(out, program, ir, hardware, True, width, height,
                        case if case in ("instance", "mixed") else None)
    for key in ("image_write_lanes", "cross_stage"):
        if key in details:
            report[key] = details[key]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("instance", "mixed", "cornell", "shadow", "weekend"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, help="omit to verify an existing capture")
    parser.add_argument("--renderer", type=Path)
    parser.add_argument("--recompiled-from", type=Path,
                        help="prior verified scene directory with identical shader inputs and images")
    parser.add_argument("--clock-source", type=Path,
                        help="rebuild both raygen revisions when comparing to an archive with the dead clock read")
    parser.add_argument("--cpu-list", default="0-7")
    args = parser.parse_args()
    out = args.out.resolve()
    hardware = args.hardware / args.case
    if args.launcher:
        if not args.renderer:
            parser.error("--launcher needs --renderer")
        render(args, out, hardware)
    result = compare(args.case, out, hardware, args.previous / args.case, args.clock_source,
                     args.recompiled_from)
    (out / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
