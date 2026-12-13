"""Run an offscreen RayTracer capture on the NVK simulator ICD in a fresh directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess

SIM = Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("output","renderer","inputs-probe","readback-probe","reference"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--mesa", type=Path, help="legacy comparison only")
    p.add_argument("--legacy-library", type=Path, help="isolated Lavapipe simulator build")
    p.add_argument("--driver", choices=("nvk","lavapipe-nak","lavapipe-ptx"), default="nvk")
    p.add_argument("--profile", choices=("optimized", "reference"), default="optimized")
    p.add_argument("--renderer-sha256", help="explicit host-only rebuild hash, with unchanged shader inputs")
    p.add_argument("--swap-bindings",action="store_true")
    p.add_argument("--cpu-list",default="0-7")
    args=p.parse_args()
    for probe in (args.inputs_probe, args.readback_probe):
        if not probe.is_file():
            p.error(f"capture probe not found: {probe}")
    run=args.output.resolve()
    run.mkdir(parents=True)
    (run/"modules").mkdir()
    (run/"mesa/gpgpusimShaders").mkdir(parents=True)
    if args.driver != "nvk":
        if not args.mesa:
            p.error("Lavapipe comparison requires --mesa")
        (run/"mesa/src").symlink_to(args.mesa.resolve()/"src")
    reference=json.loads((args.reference/"run.json").read_text())
    renderer_hash=hashlib.sha256((args.renderer/"build/linux/bin/RayTracer").read_bytes()).hexdigest()
    if renderer_hash != (args.renderer_sha256 or reference["renderer_sha256"]):
        raise ValueError("renderer executable differs from the pinned hash")
    options=dict(zip(reference["args"][::2],reference["args"][1::2]))
    w,h=options["--width"],options["--height"]
    if args.driver == "nvk" and os.getenv("VULKAN_SIM_NVK_LIBRARY"):
        lib = Path(os.environ["VULKAN_SIM_NVK_LIBRARY"]).resolve(strict=True)
    elif args.driver != "nvk" and args.legacy_library:
        lib = args.legacy_library.resolve(strict=True)
    else:
        variant = "nvk" if args.driver == "nvk" else "lavapipe"
        lib, = (SIM / "lib").glob(f"gcc-*/cuda-11080/release/{variant}/libcudart.so")
    env=dict(os.environ,SIM_BACKEND=args.driver,SIM_PROFILE=args.profile,SIM_EXEC_MODE="detailed", SIM_CPU_LIST=args.cpu_list,
             SIM_SUPPRESS_PROCESS_STDOUT="0",RAYTRACER_MESA_ROOT=str(run/"mesa"),
             RAYTRACING_ROOT=str(args.renderer.resolve()),GPGPUSIM_RUN_WORK_DIR=str(run/"build/linux/bin"),
             RT_INPUT_DIR=str(run/"modules"),RT_READBACK_DIR=str(run),RT_READBACK_WIDTH=w,RT_READBACK_HEIGHT=h,
             WIDTH=w,HEIGHT=h,SCENE=options["--scene"],SAMPLES=options["--samples"],MAX_SAMPLES=options["--max-samples"],
             SHADER_TYPE=options["--shader-type"],SHADOW_RAYS=options["--shadowrays"],
             OUTPUT_DIR=str(run/"out"),VULKAN_SIM_RT_EVENT_TRACE=str(run/"events"),
             VULKAN_SIM_NAK_TRACE="1",VULKAN_SIM_NAK_TRACE_FILE=str(run/"issue"),VULKAN_SIM_STORAGE_IMAGE_AUDIT="1",
             SIM_PROCESS_LD_PRELOAD=":".join(str(p.resolve()) for p in (args.readback_probe,args.inputs_probe,lib)))
    if options["--scene"]=="34": env["ISPASS_SM_RESULT_OBSERVER"]="1"
    if args.swap_bindings: env["RT_READBACK_SWAP_BINDINGS"]="1"
    launcher=SIM/"tools/nvk_sim/run.sh"
    if args.driver!="nvk":
        launcher=next(x/"run_sh/run_raytracer.sh" for x in SIM.parents if (x/"run_sh/run_raytracer.sh").is_file())
        env.update(MODE="sim",VULKAN_SIM_LAVAPIPE_LIBRARY=str(lib),SIM_RUNTIME="source",GPGPUSIM_ROOT=str(SIM),
                   RAYTRACER_SIM_ICD=str(args.mesa.resolve()/"build/src/gallium/targets/lavapipe/lvp_devenv_icd.x86_64.json"),
                   VULKAN_SIM_NAK_MODE="off" if args.driver=="lavapipe-ptx" else "timing",
                   VULKAN_SIM_RT_FRONTEND="legacy" if args.driver=="lavapipe-ptx" else "nvk")
        config=run/"config"
        shutil.copytree(SIM/"configs/tested-cfgs/SM75_RTX2060",config)
        cfg=config/"gpgpusim.config"
        text=cfg.read_text()
        old="-gpgpu_max_simulated_rt_kernels 1"
        if text.count(old)!=1:
            raise ValueError("expected the single-frame SM75 config")
        cfg.write_text(text.replace(old, "-gpgpu_max_simulated_rt_kernels 0"))
        env["GPGPUSIM_RUNTIME_CONFIG_DIR"]=str(config)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    with (run/"render.log").open("w") as log:
        r=subprocess.run(["bash",launcher],env=env,stdout=log,stderr=subprocess.STDOUT)
    readback=all((run/f"binding-{i}.rgba32f").is_file() and
                 (run/f"binding-{i}.rgba32f").stat().st_size==int(w)*int(h)*16 for i in (1,2))
    if not r.returncode and renderer_hash != reference["renderer_sha256"]:
        def spirv(directory):
            return {f.name: f.read_bytes() for f in (directory/"modules").glob("*.spv")}
        expected = spirv(args.reference)
        if not expected or spirv(run) != expected:
            raise ValueError("rebuilt renderer changed the reference SPIR-V inputs")
    (run/"run.json").write_text(json.dumps({"exit_code":r.returncode, "driver":args.driver, "profile":args.profile,
                                "renderer_sha256":renderer_hash, "reference_renderer_sha256":reference["renderer_sha256"],"two_staging_planes":readback,
                                "args":reference["args"]},indent=2)+"\n")
    if r.returncode: raise SystemExit(r.returncode)
    if not readback: raise SystemExit("frame ended before both staging copies completed")

if __name__=="__main__":
    main()
