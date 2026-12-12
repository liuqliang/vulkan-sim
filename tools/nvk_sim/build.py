"""Relink the pinned Mesa NVK driver with the simulator's queue and shared BVH builder."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]


def compile_like(build, sample, source, output, extra):
    entries = json.loads((build / "compile_commands.json").read_text())
    rule = next(row for row in entries if Path(row["file"]).name == sample)
    args = shlex.split(rule["command"])
    if Path(args[0]).name == "ccache":
        args.pop(0)
    for flag in ("-o", "-MF", "-MQ", "-MT"):
        if flag in args:
            i = args.index(flag)
            del args[i:i + 2]
    args.remove(rule["file"])
    subprocess.run([*args, *extra, "-o", output, source], cwd=rule["directory"], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("nvk-build", "legacy-mesa", "sim-library", "embree", "output"):
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    build, old, lib, embree, out = (p.resolve() for p in
        (args.nvk_build, args.legacy_mesa, args.sim_library, args.embree, args.output))
    out.mkdir(parents=True, exist_ok=True)
    capsule = out / "compiler-support"
    capsule.mkdir(exist_ok=True)
    src = capsule / "src"
    if src.exists():
        if src.resolve() != (old / "src").resolve():
            raise ValueError(f"{src} points to a different compiler support tree")
    else:
        src.symlink_to(old / "src", target_is_directory=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        link_driver(build, old, lib, embree, Path(tmp), out)


def link_driver(build, old, lib, embree, stage, out):
    lvp = old / "src/gallium/frontends/lavapipe"
    objects = []
    for name in ("device", "resources", "descriptors", "rt"):
        obj = stage / (name + ".o")
        compile_like(build, "nvk_device.c", HERE / (name + ".c"), obj,
                     ["-I" + str(SIM / "src/cuda-sim"), "-I" + str(lvp), "-idirafter", str(old / "include")])
        objects.append(obj)
    bvh = stage / "bvh.o"
    compile_like((old / "build").resolve(), "vsim_bvh_build.c", lvp / "vsim_bvh_build.c", bvh,
                 ["-O2", "-fvisibility=hidden"])
    # Keep the two Mesa versions' internal utility symbols in their respective DSOs.
    bridge = stage / "libvsim_bvh.so"
    subprocess.run(["cc", "-shared", "-Wl,-z,defs,-Bsymbolic,-soname,libvsim_bvh.so", "-o", bridge, bvh,
                    old / "build/src/util/libmesa_util.a", old / "build/src/util/libmesa_util_sse41.a",
                    "-L"+str(embree / "lib"), "-Wl,-rpath,"+str(embree / "lib"), "-lembree3",
                    lib, "-Wl,-rpath,"+str(lib.parent), "-lm", "-pthread"], check=True)
    target = "src/nouveau/vulkan/libvulkan_nouveau.so"
    commands = subprocess.check_output(["ninja", "-C", build, "-t", "commands", target], text=True)
    cmd = shlex.split(commands.splitlines()[-1])
    library = stage / "libvulkan_nvk_sim.so"
    cmd[cmd.index("-o")+1] = str(library)
    cmd[cmd.index("-Wl,-soname,libvulkan_nouveau.so")] = "-Wl,-soname," + library.name
    cmd[1:1] = [*map(str,objects), "-Wl,--wrap=nvk_create_drm_physical_device"]
    cmd += [str(bridge), str(lib), "-Wl,-rpath,$ORIGIN", "-Wl,-rpath,"+str(lib.parent)]
    subprocess.run(cmd, cwd=build, check=True)
    (stage/"nvk_sim.json").write_text(json.dumps({"file_format_version":"1.0.0","ICD":{
        "library_path":str(out/library.name),"api_version":"1.2.0"}}, indent=2)+"\n")
    for file in (bridge, library, stage/"nvk_sim.json"):
        file.replace(out/file.name)



if __name__ == "__main__":
    main()
