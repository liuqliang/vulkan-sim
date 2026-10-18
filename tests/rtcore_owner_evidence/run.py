#!/usr/bin/env python3
"""Check the production boundary-evidence lookup with a foreign shard writer."""

import argparse
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--helgrind", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source = args.source or root / "src/cuda-sim/vulkan_ray_tracing.cc"
    text = source.read_text()
    begin = text.index("static void rtcore_emit_boundary_candidate_evidence(")
    end = text.index('\nextern "C"', begin)
    helper = text[begin:end]
    # Observe the resolved context without changing the lookup being tested.
    marker = "    const unsigned launch_x ="
    assert helper.count(marker) == 1
    helper = helper.replace(marker, "    observed = context_ptr;\n" + marker)
    template = Path(__file__).with_name("probe.cc.in").read_text()
    assert template.count("// @PRODUCTION_HELPER@") == 1

    with tempfile.TemporaryDirectory(prefix="rtcore-owner-evidence-") as temp:
        work = Path(temp)
        probe = work / "probe.cc"
        executable = work / "probe"
        probe.write_text(template.replace("// @PRODUCTION_HELPER@", helper))
        subprocess.run(
            ["g++", "-std=c++11", "-O1", "-g", "-pthread", "-I",
             str(root / "src/abstract_hardware_model"), str(probe),
             "-o", str(executable)],
            check=True,
        )
        command = [str(executable)]
        if args.helgrind:
            command = ["valgrind", "--tool=helgrind", "--error-exitcode=87",
                       "--exit-on-first-error=yes"] + command
        subprocess.run(command, check=True, timeout=60)


if __name__ == "__main__":
    main()
