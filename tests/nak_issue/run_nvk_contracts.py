"""Run the AS, pipeline lifetime, dynamic stack and SBT Vulkan probes."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess

TEST = Path(__file__).resolve().parent
SIM = TEST.parents[1]
POSITIVE = ("base range first index16 index32 transform unbuilt rebuild as16 as16-swap "
            "switch inherit lifetime padded reorder retry-create").split()
REJECT = "bad-vertex bad-index bad-max bad-transform bad-rebuild bad-batch invalidate reset wrong-kind bad-raygen stale".split()
INVALID_SELECTION = {"sbt-oob": (2, 1), "zero-hit": (2, 0), "zero-miss": (1, 0),
                     "foreign-hit": (2, 0), "foreign-miss": (1, 0)}
CASES = POSITIVE + REJECT + list(INVALID_SELECTION)


def check_publications(name, text):
    published = re.findall(r"RTCORE_([BT]LAS)_ROOT_DESCRIPTOR_PUBLISHED object_id=(\d+) "
                           r"generation=(\d+) build_generation=(\d+)", text)
    released = re.findall(r"RT_REPLAY_RELEASE as_type=(\d+) object_id=(\d+) "
                          r"generation=(\d+) live=(\d+)", text)
    if name in ("bad-vertex", "bad-index", "bad-max", "bad-transform"):
        return not published and not released
    kinds = ["BLAS", "TLAS"]
    if name.startswith("as16"):
        kinds.append("TLAS")
    if [p[0] for p in published] != kinds * (2 if name == "rebuild" else 1):
        return False
    if name == "rebuild" and [p[:3] for p in published[:2]] != [p[:3] for p in published[2:]]:
        return False
    if [p[3] for p in published] != ["1"] * len(kinds) + (["2", "2"] if name == "rebuild" else []):
        return False
    keys = {("2" if kind == "BLAS" else "1", obj, gen) for kind, obj, gen, _ in published}
    return (len(keys) == len(kinds) and keys == {r[:3] for r in released} and
            [int(r[3]) for r in released] == list(reversed(range(len(kinds)))))


def check_launches(work, name, text, batches):
    expected = {"lifetime": 3, "stale": 2, "rebuild": 2, "bad-rebuild": 1,
                "bad-batch": 1, "reset": 1}.get(name, int(name in POSITIVE))
    entries = re.findall(r"NAK_RT_DISPATCH kernel=\d+ entry=MESA_SHADER_RAYGEN_func(\d+)_main", text)
    order = [0, 3, 0] * expected
    if name in ("lifetime", "stale"):
        order = [0, 3, 0, 3, 3, 3, 6, 3, 6][:expected * 3]
    if batches != expected or [int(e) for e in entries] != order:
        return False
    if name in REJECT and f"CONTRACT_REJECTED case={name} batch={expected} result=-4" not in text:
        return False
    if name in ("invalidate", "reset") and "NVK_SIM_STACK_UNSET" not in text:
        return False
    if name in ("wrong-kind", "stale") and "NVK_SIM_SBT_INVALID region=0" not in text:
        return False
    if name == "retry-create" and text.count("PIPELINE_RETRY unpublished=1") != 1:
        return False
    if name.startswith("as16"):
        if "AS_LIMITS stage=16 total=16 rejected_17=1 rejected_array=1" not in text:
            return False
        bindings = re.findall(r"GPU_DESCRIPTOR_BIND binding=(\d+) type=4 base=(0x\w+)", text)
        if len(bindings) != 48:
            return False
        for i in range(0, 48, 16):
            table = dict(bindings[i:i + 16])
            if set(map(int, table)) != {0, *range(4, 19)} or table["0"] == table["18"]:
                return False
    sizes = [(int(b), int(p)) for b, p in re.findall(r"NVK_SIM_STACK budget=(\d+) peak=(\d+)", text)]
    if len(sizes) != len(order) or any(peak > budget for budget, peak in sizes):
        return False
    if name == "inherit" and any(b != 4096 for b, _ in sizes):
        return False
    if name == "switch" and [b - p for b, p in sizes] != [0, 0, 2]:
        return False
    if expected:
        issue = work / "issue"
        if not issue.is_file():
            return False
        trace = issue.read_bytes()
        if not trace.count(b"NAK_ISSUE ") == trace.count(b"NAK_COMPLETE ") > 0:
            return False
    return True


def run_case(root, name, profile, icd):
    work = root / name
    (work / "mesa").mkdir(parents=True)
    (work / "mesa/src").symlink_to((icd.parent / "compiler-support/src").resolve())
    for f in ("gpgpusim.config", "config_turing_islip.icnt"):
        shutil.copyfile(SIM / "configs/tested-cfgs/SM75_RTX2060" / f, work / f)
    variant = "as" if name.startswith("as16") else "pad" if name in ("padded", "sbt-oob") else "std"
    for shape in ("a", "b", "miss", "hit"):
        (work / (shape + ".spv")).symlink_to(root / variant / (shape + ".spv"))
    cuda = os.getenv("CUDA_INSTALL_PATH", "/usr/local/cuda-11.8")
    env = dict(profile, NVK_TEST_CASE=name, GPGPUSIM_ROOT=str(SIM),
               PATH=cuda + "/bin:" + os.environ["PATH"], CUDA_INSTALL_PATH=cuda,
               MESA_ROOT=str(work / "mesa") + "/", VK_DRIVER_FILES=str(icd),
               VK_ICD_FILENAMES=str(icd), NOUVEAU_CHIPSET="162", PTX_SIM_MODE_FUNC="0",
               VULKAN_SIM_NAK_MODE="timing", VULKAN_SIM_RT_FRONTEND="nvk",
               VULKAN_SIM_NAK_TRACE="1", VULKAN_SIM_NAK_TRACE_FILE=str(work / "issue"),
               LD_PRELOAD=str(SIM / "build/nak-sm75/src/nouveau/drm-shim/libnouveau_noop_drm_shim.so"))
    with (work / "render.log").open("w") as log:
        proc = subprocess.run([root / "fixture"], cwd=work, env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=600)
    text = (work / "render.log").read_text(errors="replace")
    batches = text.count("MULTI_BATCH batch=")
    if name in INVALID_SELECTION:
        region, selector = INVALID_SELECTION[name]
        error = f"NVK_SIM_SBT_SELECTION region={region} selector={selector} "
        reason = ("outside_region" if name == "sbt-oob" else
                  "unsupported_zero_group" if name.startswith("zero") else "invalid_pipeline_group")
        ok = (proc.returncode == -signal.SIGABRT and f"reason={reason}" in text and
              error in text and not batches and "MULTI_SUBMIT" not in text)
    else:
        removed = re.findall(r"NVK_SIM_UNREGISTER id=(\d+) active=(\d+)", text)
        stages = 9 if name in ("lifetime", "stale") else 6
        ok = (proc.returncode == 0 and sorted(int(v[0]) for v in removed) == list(range(stages))
              and removed[-1][1] == "0" and check_publications(name, text)
              and check_launches(work, name, text, batches))
    return {"case": name, "exit": proc.returncode, "batches": batches, "pass": ok}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True)
    icd = Path(os.environ.get("RAYTRACER_SIM_ICD", SIM / "build/nvk-sim-icd/nvk_sim.json")).resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-std=c11",
                    TEST / "nvk_multi_pipeline.c", "-lvulkan", "-o", root / "fixture"], check=True)
    for key, flags in (("std", []), ("as", ["-DAS_BINDING=18"]), ("pad", ["-DHIT_OFFSET=1"])):
        dest = root / key
        dest.mkdir()
        for shader, ext in (("a", "rgen"), ("b", "rgen"), ("hit", "rchit"), ("miss", "rmiss")):
            defines = flags + (["-DPIPELINE_B=1"] if shader == "b" else [])
            subprocess.run(["glslangValidator", "--target-env", "vulkan1.2", "-V", *defines,
                            TEST / ("multi_pipeline." + ext), "-o", dest / (shader + ".spv")],
                           check=True, stdout=subprocess.DEVNULL)
    profile = dict(os.environ, SIM_PROFILE="optimized", SIM_EXEC_MODE="detailed")
    launcher = SIM.parents[1] / "run_sh/simulator_profile.py"
    raw = subprocess.check_output(["bash", "-ec", 'eval "$(python3 "$1")"; env -0', "profile", launcher], env=profile)
    profile = dict(pair.split("=", 1) for pair in raw.decode().split("\0") if pair)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run_case, root, n, profile, icd) for n in args.cases]
        for future in concurrent.futures.as_completed(jobs):
            item = future.result()
            results[item["case"]] = item
            print(item, flush=True)
    if "base" in results:
        for n in ("range", "first", "index16", "index32", "transform", "as16", "padded", "reorder"):
            if n in results and results[n]["pass"] and results["base"]["pass"]:
                results[n]["pass"] = all(
                    (root / "base" / f"batch-0-slot-{k}.rgba32f").read_bytes() ==
                    (root / n / f"batch-0-slot-{k}.rgba32f").read_bytes() for k in range(3))
    (root / "summary.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    if not all(r["pass"] for r in results.values()):
        raise SystemExit("failed cases: " + ", ".join(n for n, v in results.items() if not v["pass"]))


if __name__ == "__main__":
    main()
