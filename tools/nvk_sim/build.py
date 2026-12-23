"""Build the private NVK simulator ICD and compiler tools with Mesa Meson."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TOOLS = {
    "VULKAN_SIM_NVK_LINKER": "vulkan/vsim/nvk-vsim-link",
    "VULKAN_SIM_NVK_COMPILER": "vulkan/nvk-vsim-rt",
    "VULKAN_SIM_NAK_BRIDGE": "compiler/nak-vsim-compile",
    "VULKAN_SIM_NVK_SHIM": "drm-shim/libnouveau_noop_drm_shim.so",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("nvk-build", "sim-library", "embree", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    build = args.nvk_build.resolve()
    lib = args.sim_library.resolve(strict=True)
    embree = args.embree.resolve(strict=True)
    out = args.output.resolve()
    # The caller owns setup options such as the native file, LLVM and Rust.
    # Use the pinned source of this build, independent of the checkout layout.
    info = json.loads((build / "meson-info/meson-info.json").read_text())
    source = Path(info["directories"]["source"])
    subprocess.run([sys.executable, "-B", HERE.parent / "nak_rt/prepare.py", source],
                   check=True)
    subprocess.run(["meson", "configure", build, "-Dvsim-nak=true", "-Dvsim-icd=true",
                    f"-Dvsim-library={lib}", f"-Dvsim-embree={embree}"], check=True)
    targets = ["vulkan/vsim/libvulkan_nvk_sim.so", *TOOLS.values()]
    subprocess.run(["ninja", "-C", build, "-j", str(args.jobs),
                    *("src/nouveau/" + name for name in targets)], check=True)
    root = build / "src/nouveau"
    manifest = root / "vulkan/vsim/nvk_sim.json"
    out.mkdir(parents=True, exist_ok=True)
    if manifest != out / manifest.name:
        shutil.copyfile(manifest, out / manifest.name)
    env = {key: str((root / name).resolve(strict=True)) for key, name in TOOLS.items()}
    env["NOUVEAU_CHIPSET"] = "1b6"
    env["VULKAN_SIM_NVK_LIBRARY"] = str(lib)
    env["RAYTRACER_SIM_ICD"] = str(out / manifest.name)
    (out / "env.sh").write_text("".join(f"export {k}={shlex.quote(v)}\n"
                                         for k, v in env.items()))
    print(out / "env.sh")


if __name__ == "__main__":
    main()
