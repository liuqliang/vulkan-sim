#!/usr/bin/env python3
import argparse
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("--helgrind", action="store_true")
parser.add_argument("--asan", action="store_true")
args = parser.parse_args()
assert not (args.helgrind and args.asan)
root = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix="host-owner-lazy-") as tmp:
    executable = Path(tmp) / "probe"
    command = ["g++", "-std=c++11", "-O1", "-g", "-Wall", "-Wextra",
        "-Werror", "-pthread", "-I", str(root / "src/abstract_hardware_model"),
        str(Path(__file__).with_name("probe.cc")), "-o", str(executable)]
    if args.asan:
        command += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    subprocess.run(command, check=True)
    command = [str(executable)]
    if args.helgrind:
        command = ["valgrind", "--tool=helgrind", "--error-exitcode=87",
                   "--exit-on-first-error=yes"] + command
    subprocess.run(command, check=True, timeout=60)
