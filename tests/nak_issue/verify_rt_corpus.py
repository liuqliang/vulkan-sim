"""Validate original RT modules and assemble all independent SM120 functional parts."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/nak_rt"))
from rt_ptx import PTX_HEADER, RT_SM, verify_target
from rt_stage import STAGES, compile_stage, pipeline_session


EXT = dict(rgen=256, rahit=512, rchit=1024, rmiss=2048, rint=4096, rcall=8192)


def check(src, out, stage):
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", src], check=True)
    directory = out / src.stem / "pipeline"
    directory.mkdir(parents=True)
    spv = directory.with_suffix(".nvk") / "stage-0.spv"
    spv.parent.mkdir()
    shutil.copyfile(src, spv)
    compile_stage(stage, "main", spv, 0, directory / "stage.ptx")
    with pipeline_session(directory) as (stages, _):
        if len(stages) != 1:
            raise ValueError(f"unexpected stage count for {src}")
    obj = spv.with_suffix(".nvk")
    meta = dict(s.split() for s in (obj / "stage").read_text().splitlines())
    verify_target(obj, meta)
    if int(meta["stage"]) != stage or not (obj / "abi.nir").stat().st_size:
        raise ValueError(f"invalid stage export for {src}")
    parts = []
    for i in range(int(meta["parts"])):
        part = obj / f"part-{i}"
        ptx = part / "shader.ptx"
        sites = (part / "sites").read_text().splitlines()
        bindings = json.loads((part / "bindings.json").read_text())["sites"]
        if (not sites or [row["origin"] for row in bindings] != sites or
                [row["pc"] for row in bindings] != list(range(0, len(sites)*16, 16))):
            raise ValueError(f"missing functional bindings in {part}")
        if ptx.read_text().splitlines()[:3] != PTX_HEADER:
            raise ValueError(f"unexpected functional PTX target in {part}")
        elf = part / "stage.o"
        subprocess.run([os.environ.get("NVK_RT_PTXAS", "ptxas"), f"-arch=sm_{RT_SM}",
                        "-c", ptx, "-o", elf], check=True)
        # For CUDA ELF64, e_flags[15:8] records the physical SM.
        with elf.open("rb") as f:
            header = f.read(64)
        if (len(header) != 64 or header[:6] != b"\x7fELF\x02\x01" or
                int.from_bytes(header[18:20], "little") != 190 or header[49] != RT_SM):
            raise ValueError(f"unexpected CUDA ELF target in {elf}")
        parts.append(dict(sites=len(sites), ptx=hashlib.sha256(ptx.read_bytes()).hexdigest(),
                          nak=hashlib.sha256((part / "scheduled.nak").read_bytes()).hexdigest()))
    if not parts:
        raise ValueError(f"empty export for {src}")
    return dict(stage=STAGES[stage], sm=RT_SM, sha256=hashlib.sha256(src.read_bytes()).hexdigest(), parts=parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected", type=int, default=57)
    args = parser.parse_args()
    report = {}
    for src in sorted(args.modules.glob("*.spv")):
        stage = EXT.get(src.stem.split(".")[-1])
        if stage:
            report[src.name] = check(src, args.output.resolve(), stage)
    if len(report) != args.expected:
        raise ValueError(f"expected {args.expected} RT shaders, got {len(report)}")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(report), "modules", sum(len(m["parts"]) for m in report.values()), "parts",
          Counter(m["stage"] for m in report.values()))
