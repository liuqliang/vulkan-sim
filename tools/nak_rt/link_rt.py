"""Compile and link a complete resident NVK RT pipeline from its SPIR-V stage requests."""

import argparse
import os
from pathlib import Path
import sys

from rt_stage import pipeline_session
from resident import link


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--pipeline-trace-depth", required=True, type=int)
    p.add_argument("--execution-mode", required=True)
    args = p.parse_args()
    sys.path.insert(0, str(Path(os.environ["MESA_ROOT"]) / "src/compiler/ptx"))
    with pipeline_session(args.directory) as (stages, object_link):
        link(stages, args.directory, args.pipeline_trace_depth, args.execution_mode, object_link)


if __name__ == "__main__":
    main()
