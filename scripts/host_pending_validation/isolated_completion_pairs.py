#!/usr/bin/env python3
"""Strict wall-time pairs: optimized main versus an isolated S6 build."""

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from compare import signature


root = Path(__file__).resolve().parents[3]
out = root / "tmp/host-pending-validation-20260927"
runner = Path(__file__).with_name("run.py")
manifest = json.loads((out / "manifest.json").read_text())
libraries = {
    "A": out / "libcudart-baseline.so",
    "B": Path(
        "/home/liuql/projects/vulkan-sim-s6-isolated/"
        "lib/gcc-13.3.0/cuda-11080/release/libcudart.so"
    ),
}
expected = {
    "A": manifest["baseline_sha256"],
    "B": "73fd09ac25dbed4a6d9d8ee29da4f81f05611de3ea8bdf525d26173d6030166e",
}
evidence_path = out / "isolated-s6-pairs.json"


def verify_inputs():
    for mode, library in libraries.items():
        assert hashlib.sha256(library.read_bytes()).hexdigest() == expected[mode]
    for path, digest in manifest["dependencies"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest


def snapshot():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields and fields[0].startswith("cpu") and fields[0][3:].isdigit():
            result[int(fields[0][3:])] = list(map(int, fields[1:9]))
    return result


def choose_cpu():
    before = snapshot()
    time.sleep(3)
    after = snapshot()
    ranked = []
    for cpu in os.sched_getaffinity(0):
        siblings = list(
            map(
                int,
                Path(
                    f"/sys/devices/system/cpu/cpu{cpu}/topology/"
                    "thread_siblings_list"
                )
                .read_text()
                .split(","),
            )
        )
        if cpu != min(siblings):
            continue
        busy = [
            100
            * (
                1
                - (
                    after[item][3]
                    - before[item][3]
                    + after[item][4]
                    - before[item][4]
                )
                / max(1, sum(after[item]) - sum(before[item]))
            )
            for item in siblings
        ]
        ranked.append((max(busy), cpu, siblings, busy))
    load, cpu, siblings, busy = min(ranked)
    return {"cpu": cpu, "siblings": siblings, "busy": busy, "maximum": load}


record = {
    "contrast": "optimized main ae7b6627 versus ae7b6627 plus isolated S6",
    "required_pairs": 4,
    "acceptance": {
        "preflight_maximum_percent": 10,
        "runtime_sibling_mean_percent": 6,
        "identical_signature": True,
        "affinity_violations": 0,
        "verified_library_mapping": True,
    },
    "library_sha256": expected,
    "attempts": [],
    "accepted_pairs": 0,
}


def save():
    evidence_path.write_text(json.dumps(record, indent=2) + "\n")


verify_inputs()
for attempt_number in range(1, 13):
    if record["accepted_pairs"] >= record["required_pairs"]:
        break
    verify_inputs()
    preflight = choose_cpu()
    attempt = {
        "attempt": attempt_number,
        "preflight": preflight,
        "runs": [],
        "accepted": False,
    }
    record["attempts"].append(attempt)
    save()
    print("PREFLIGHT", attempt_number, preflight, flush=True)
    if preflight["maximum"] >= 10:
        attempt["reason"] = "preflight_load"
        save()
        continue
    order = ["A", "B"] if record["accepted_pairs"] % 2 == 0 else ["B", "A"]
    for mode in order:
        name = f"isolated-pair-s6-{attempt_number:02d}-{mode}"
        command = [
            "python3",
            str(runner),
            "--name",
            name,
            "--cpu",
            str(preflight["cpu"]),
            "--library",
            str(libraries[mode]),
        ]
        if mode == "B":
            command += ["--candidate", "completion"]
        print("START", name, flush=True)
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        path = out / name
        result = json.loads((path / "result.json").read_text())
        assert result["exit_code"] == 0
        assert result["library"]["mapped_expected"]
        assert result["library"]["unchanged"]
        assert result["library"]["sha256"] == expected[mode]
        sibling_samples = [
            value
            for sample in result["cpu_samples"]
            for cpu, value in sample.items()
            if int(cpu) != preflight["cpu"]
        ]
        times = dict(
            line.split("=")
            for line in result["time"].splitlines()
            if "=" in line
        )
        attempt["runs"].append(
            {
                "mode": mode,
                "name": name,
                "times": {key: float(value) for key, value in times.items()},
                "sibling_mean": statistics.mean(sibling_samples),
                "affinity_violations": result["affinity_violations"],
                "signature": signature(path),
            }
        )
        save()
    verify_inputs()
    baseline = next(item for item in attempt["runs"] if item["mode"] == "A")
    candidate = next(item for item in attempt["runs"] if item["mode"] == "B")
    attempt["correct"] = baseline["signature"] == candidate["signature"]
    attempt["reductions_percent"] = {
        metric: 100
        * (baseline["times"][metric] - candidate["times"][metric])
        / baseline["times"][metric]
        for metric in ("wall", "user", "system")
    }
    attempt["accepted"] = (
        attempt["correct"]
        and all(item["sibling_mean"] < 6 for item in attempt["runs"])
        and not any(item["affinity_violations"] for item in attempt["runs"])
    )
    if attempt["accepted"]:
        record["accepted_pairs"] += 1
    else:
        attempt["reason"] = "runtime_interference_or_signature"
    save()
    print("RESULT", attempt_number, attempt["accepted"],
          attempt["reductions_percent"], flush=True)

accepted = [item for item in record["attempts"] if item["accepted"]]
record["summary"] = {}
for metric in ("wall", "user", "system"):
    values = [item["reductions_percent"][metric] for item in accepted]
    if not values:
        continue
    mean = statistics.mean(values)
    critical = {2: 12.706, 3: 4.303, 4: 3.182}.get(len(values))
    half_width = (
        critical * statistics.stdev(values) / math.sqrt(len(values))
        if critical is not None
        else None
    )
    record["summary"][metric] = {
        "values": values,
        "mean_reduction_percent": mean,
        "ci95_percent": (
            None if half_width is None else [mean - half_width, mean + half_width]
        ),
    }
record["decision"] = (
    "positive_pilot_requires_broader_validation"
    if record["accepted_pairs"] == record["required_pairs"]
    and record["summary"]["wall"]["ci95_percent"][0] > 0
    and record["summary"]["user"]["ci95_percent"][0] > 0
    else "inconclusive_no_promotion"
)
save()
print(json.dumps({
    "accepted_pairs": record["accepted_pairs"],
    "summary": record["summary"],
    "decision": record["decision"],
}, indent=2))
