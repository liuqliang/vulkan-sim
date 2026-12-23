"""Replay an archived whole-NVK pipeline through the native linker and inject faults."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SIM = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SIM / "tools/nak_rt"), str(SIM / "src/gpgpu-sim")]
from rt_stage import compile_stage, pipeline_session
from compile_rt_nak import compile_program


def replay(ref, out):
    out.mkdir(parents=True)
    target = out / "pipeline_0"
    target.mkdir()
    requests = target.with_suffix(".nvk")
    requests.mkdir()
    for file in ref.with_suffix(".nvk").glob("*.request.json"):
        req = json.loads(file.read_text())
        spv = requests / f"stage-{req['shader_id']}.spv"
        src = file.with_suffix("").with_suffix(".spv")
        shutil.copyfile(src, spv)
        if Path(str(src) + ".spec").is_file():
            shutil.copyfile(str(src) + ".spec", str(spv) + ".spec")
        compile_stage(req["stage"], req["entry"], spv, req["shader_id"],
                      target / Path(req["output"]).name)
    native = ref.with_suffix(".native")
    frozen = json.loads((native / "pipeline.rtir").read_text())
    for key in ("nak_registers", "nvk_link"):
        del frozen[key]
    for stage in frozen["stages"]:
        del stage["sha256"]
        for fn in stage["functions"].values():
            for inst in fn["ops"]:
                del inst["text"]
    ir = out / "lowering.rtir"
    ir.write_text(json.dumps(frozen))
    with pipeline_session(target) as (_, link):
        compile_program(ir, out, object_link=link)
    expected = [*ref.glob("*.ptx"), *native.glob("*.nak"), native / "pipeline.rtir"]
    for original in expected:
        if original.read_bytes() != (out / original.name).read_bytes():
            raise ValueError(f"native export differs from {original}")
    return len(expected)


def reject_faults(out):
    original = (out / "physical.nak").read_text().splitlines()
    cases = {"allocation": ("R ", -2, "0"), "receipt": ("O ", -1, "invalid"),
             "control": ("G ", 4, "99999999"), "register": ("I ", 7, "r255"),
             "legacy": ("NVK-RT ", 2, "sm=75"), "cb0": ("I ldc.b32 ", 10, "260")}
    for name, (prefix, field, corrupt) in cases.items():
        folder = out / name
        folder.mkdir()
        physical = out / (name + ".nak")
        lines = original.copy()
        index = next(i for i, line in enumerate(lines) if line.startswith(prefix))
        row, tab, asm = lines[index].partition("\t")
        tokens = row.split()
        tokens[field] = corrupt
        lines[index] = " ".join(tokens) + tab + asm
        physical.write_text("\n".join(lines) + "\n")
        proc = subprocess.run([os.environ["VULKAN_SIM_NVK_LINKER"], out / "lowering.rtir",
                               physical, folder], capture_output=True, text=True)
        if proc.returncode != 1 or "NVK_SIM_LINK_ERROR" not in proc.stderr or list(folder.iterdir()):
            raise ValueError(f"bad {name} did not fail cleanly")
    # Copies on a predicated trap's non-trapping path are legal. Other
    # instructions there, and any tail after CALL, must still be rejected.
    tails = []
    for op, extra in (("sim.trap", "nop"), ("sim.call", "mov")):
        pos = next((i for i, row in enumerate(original) if row.startswith(f"I {op} ")), None)
        if pos is None:
            continue
        name = "after_" + op[4:]
        folder = out / name
        folder.mkdir()
        lines = original.copy()
        lines.insert(pos + 1, next(row for row in original if row.startswith(f"I {extra} ")))
        physical = out / (name + ".nak")
        physical.write_text("\n".join(lines) + "\n")
        proc = subprocess.run([os.environ["VULKAN_SIM_NVK_LINKER"], out / "lowering.rtir",
                               physical, folder], capture_output=True, text=True)
        if (proc.returncode != 1 or "instruction after control transfer" not in proc.stderr or
                list(folder.iterdir())):
            raise ValueError(f"bad {name} did not fail cleanly: {proc.stderr}")
        tails.append(name)
    for name in ("target_sm", "mixed_stage"):
        folder = out / name
        folder.mkdir()
        ir = json.loads((out / "lowering.rtir").read_text())
        if name == "target_sm":
            ir["target_sm"] = 75
        else:
            next(iter(ir["nvk_sources"].values()))["sm"] = 75
        path = out / (name + ".rtir")
        path.write_text(json.dumps(ir))
        proc = subprocess.run([os.environ["VULKAN_SIM_NVK_LINKER"], path,
                               out / "physical.nak", folder], capture_output=True, text=True)
        if proc.returncode != 1 or "NVK_SIM_LINK_ERROR" not in proc.stderr or list(folder.iterdir()):
            raise ValueError(f"bad {name} did not fail cleanly")
    return [*cases, *tails, "target_sm", "mixed_stage"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path, help="archived gpgpusimShaders/pipeline_0 directory")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.environ["GPGPUSIM_ROOT"] = str(SIM)
    print(json.dumps({"matched_files": replay(args.pipeline.resolve(), args.out.resolve()),
                      "rejected": reject_faults(args.out.resolve())}))
