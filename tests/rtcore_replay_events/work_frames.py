from pathlib import Path
import subprocess
import tempfile

sim = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix="replay-work-frames-") as temporary:
    root = Path(temporary)
    for mode, flags in (
        ("O0", ["-O0"]),
        ("O3", ["-O3"]),
        ("san", ["-O1", "-g", "-fsanitize=address,undefined", "-no-pie"]),
    ):
        executable = root / mode
        subprocess.run([
            "g++", "-std=c++11", "-Wall", "-Wextra", "-Werror",
            "-fstack-clash-protection", "-fstack-usage", *flags,
            "-I" + str(sim / "src/cuda-sim"),
            str(Path(__file__).with_suffix(".cc")), "-o", str(executable),
        ], check=True)
        subprocess.run([str(executable)], check=True)
        if mode == "O3":
            usage = (root / "O3-work_frames.su").read_text().splitlines()
            sizes = {}
            for line in usage:
                for variant in ("false", "true"):
                    if "unsigned int service(" in line and f"Outline = {variant}" in line:
                        sizes[variant] = int(line.split("\t")[1])
            assert sizes["false"] >= 786432, sizes
            assert sizes["true"] < 4096, sizes
            print("Stack protection retained; per-cycle frame bytes:", sizes)
