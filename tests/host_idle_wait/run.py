#!/usr/bin/env python3
import argparse
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("--helgrind", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix="host-idle-wait-") as tmp:
    text = (root / "src/gpgpusim_entrypoint.cc").read_text()
    begin = text.index("void gpgpu_context::exit_simulation() {")
    end = text.index("\ngpgpu_sim *gpgpu_context::gpgpu_ptx_sim_init_perf()", begin)
    exit_source = Path(tmp) / "exit.cc"
    exit_source.write_text(Path(__file__).with_name("exit_probe.cc.in").read_text()
                          .replace("// @PRODUCTION_EXIT@", text[begin:end]))
    for source in [Path(__file__).with_name("probe.cc"), exit_source]:
        executable = Path(tmp) / source.stem
        subprocess.run(["g++", "-std=c++11", "-O1", "-g", "-Wall", "-Wextra",
            "-Werror", "-pthread", "-I", str(root / "src"),
            str(source), "-o", str(executable)], check=True)
        command = [str(executable)]
        if args.helgrind:
            command = ["valgrind", "--tool=helgrind", "--error-exitcode=87",
                       "--exit-on-first-error=yes"] + command
        subprocess.run(command, check=True, timeout=60)
