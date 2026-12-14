"""Build the functional kernel and check native issue, lane masks, pixels and admission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(SIM / "src/gpgpu-sim"))
from export_nak_program import export


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cuda", default=Path("/usr/local/cuda-11.8"), type=Path)
    ap.add_argument("--library", type=Path)
    opts = ap.parse_args()
    # The deliberate admission failures run as children of this test process.
    _, hard_limit = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard_limit))
    root = opts.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cuda = opts.cuda.resolve()
    if opts.library:
        lib = opts.library.resolve(strict=True)
    else:
        lib, = (SIM / "lib").glob("gcc-*/cuda-11080/release/nvk/libcudart.so")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PTX_", "GPGPUSIM_", "VULKAN_SIM_", "CUOBJDUMP_"))}
    env.update(json.loads((SIM / "tests/ordinary_lsu/runtime_env.json").read_text())["sram"])
    env.update(CUDA_INSTALL_PATH=str(cuda), PTXAS_CUDA_INSTALL_PATH=str(cuda),
               PATH=str(cuda / "bin") + ":" + env["PATH"], GPGPUSIM_ROOT=str(SIM),
               LD_LIBRARY_PATH=str(lib.parent), CUOBJDUMP_SIM_FILE="jj")
    def compile_fixture(name):
        binary = root / name
        subprocess.run([cuda / "bin/nvcc", "-ccbin", "g++-11", "-gencode", "arch=compute_75,code=sm_75",
                        "-gencode", "arch=compute_75,code=compute_75", "--cudart", "shared",
                        HERE / f"{name}.cu", "-o", binary], cwd=root, check=True)
        linkage = subprocess.check_output(["ldd", binary], env=env, text=True)
        if str(lib.parent / "libcudart.so.11.0") not in linkage:
            raise RuntimeError("fixture did not link to selected Simulator")
        ptx = subprocess.check_output([cuda / "bin/cuobjdump", "--dump-ptx", binary], text=True)
        ir = (HERE / f"{name}.post-ra").read_text()
        mapping = json.loads((HERE / f"{name}.map.json").read_text())
        program = export(ir, ptx, mapping)
        (root / f"{name}.nak").write_text(program)
        (root / f"{name}.ptx").write_text(ptx)
        return ir, ptx, mapping, program
    ir, ptx, mapping, program = compile_fixture("triangle")
    cfg = SIM / "configs/tested-cfgs/SM75_RTX2060"
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))[:8]))

    def run(name, mode, artifact, expect_error=None, config_extra="", kernel="triangle"):
        work = root / name
        work.mkdir()
        (work / "gpgpusim.config").write_text((cfg / "gpgpusim.config").read_text() +
                                              "\n-gpgpu_max_simulated_rt_kernels 0\n" + config_extra)
        shutil.copy2(cfg / "config_turing_islip.icnt", work)
        output, marker = (("scene.ppm", "TRIANGLE_OK pixels=64 hits=28 misses=36") if kernel == "triangle"
                          else ("sbt.bin", "SBT_OK launches=4 lanes=128"))
        with (work / "run.log").open("w") as f:
            proc = subprocess.run(["taskset", "-c", cpus, root / kernel, output], cwd=work,
                                  env=dict(env, VULKAN_SIM_NAK_MODE=mode, VULKAN_SIM_NAK_TRACE="1",
                                           VULKAN_SIM_NAK_PROGRAM=str(artifact)),
                                  stdout=f, stderr=subprocess.STDOUT, timeout=60)
        log = (work / "run.log").read_text()
        if expect_error:
            if proc.returncode == 0 or expect_error not in log or (work / output).exists():
                raise ValueError(f"expected rejection for {name}; see {work}/run.log")
        elif proc.returncode or marker not in log:
            raise ValueError(f"{name} exited {proc.returncode}; see {work}/run.log")
        return log

    off = run("off", "off", root / "unused")
    on = run("timing", "timing", root / "triangle.nak")
    assert "NAK_ISSUE " not in off
    pixels = (root / "off/scene.ppm").read_bytes()
    def inspect(name, log, expected_shadow):
        assert (root / name / "scene.ppm").read_bytes() == pixels
        assert "NAK_PROGRAM kernel=triangle instructions=23 ptx=17" in log
        issues = re.findall(r"NAK_ISSUE sm=(\d+) warp=(\d+) uid=(\d+) pc=([0-9a-f]+) "
                            r"op=(\S+) mask=([0-9a-f]+) cycle=(\d+) shadow=(\d+)", log)
        assert len(issues) == 46 and len({row[2] for row in issues}) == len(issues)
        assert {int(row[3], 16) for row in issues if row[7] == "1"} == expected_shadow
        completions = {uid: int(cycle) for uid, cycle in
                       re.findall(r"NAK_COMPLETE uid=(\d+) pc=\w+ cycle=(\d+)", log)}
        warps = sorted({(sm, warp) for sm, warp, *_ in issues})
        assert len(warps) == 2
        waits, masks = [], []
        for ordinal, identity in enumerate(warps):
            hit = sum(1 << lane for lane in range(32)
                      if lane % 8 + (ordinal * 32 + lane) // 8 < 7)
            visits = {int(pc, 16): (uid, int(mask, 16), int(cycle))
                      for sm, warp, uid, pc, op, mask, cycle, sh in issues if (sm, warp) == identity}
            expected = {i * 16: (hit if 8 <= i <= 13 else (0xffffffff ^ hit) if i in (14, 15)
                                 else 0xffffffff) for i in range(23)}
            assert {pc: v[1] for pc, v in visits.items()} == expected
            load, _, issue = visits[0xc0]
            consumer = visits[0xd0][2]
            assert issue < completions[load] <= consumer
            waits.append(consumer - issue)
            masks.append(f"{hit:08x}")
        return masks, waits
    masks, waits = inspect("timing", on, set())

    delayed = run("delayed", "timing", root / "triangle.nak", config_extra="-gpgpu_l2_rop_latency 240\n")
    _, delayed_waits = inspect("delayed", delayed, set())
    assert all(b > a for a, b in zip(waits, delayed_waits)), (waits, delayed_waits)
    del mapping["sites"]["0x70"]
    mapping["cbuf_pointer_arguments"] = {"0x28": 0, "0x30": 1}
    mapping["native_values"] = {"0x70": "guard", "0xc0": "addr", "0x150": "addr"}
    shadow_program = export(ir, ptx, mapping)
    shadow_path = root / "native-values.nak"
    shadow_path.write_text(shadow_program)
    inspect("native-values", run("native-values", "timing", shadow_path), {0x70, 0xc0, 0x150})
    changed = [line + " 4 add64" if line.startswith("X 12 addr ") else line
               for line in shadow_program.splitlines()]
    bad_addr = root / "wrong-address.nak"
    bad_addr.write_text("\n".join(changed) + "\n")
    run("wrong-address", "timing", bad_addr, "native address disagrees")
    bad_store = root / "wrong-store.nak"
    bad_store.write_text("\n".join(line + " tid.x 63 eq 2 shl add64" if line.startswith("X 21 addr ")
                                   else line for line in shadow_program.splitlines()) + "\n")
    run("wrong-store", "timing", bad_store, "native address disagrees with PTX at offset 336 lane 31")
    bad_guard = root / "wrong-guard.nak"
    bad_guard.write_text("\n".join("X 7 guard 0" if line.startswith("X 7 guard ") else line
                                  for line in shadow_program.splitlines()) + "\n")
    run("wrong-guard", "timing", bad_guard, "active for a predicated-off PTX lane")
    bad = root / "stale.nak"
    bad.write_text(program.replace("0x18243a", "0x18243b"))
    run("stale", "timing", bad, "PTX binding differs")
    run("missing", "timing", root / "absent", "missing program")
    compile_fixture("sbt")
    run("sbt-off", "off", root / "unused", kernel="sbt")
    sbt = run("sbt-timing", "timing", root / "sbt.nak", kernel="sbt")
    assert (root / "sbt-off/sbt.bin").read_bytes() == (root / "sbt-timing/sbt.bin").read_bytes()
    # One warp per launch. Uniform cases omit one or both predicated context loads.
    assert re.findall(r"NAK_ISSUE [^\n]*pc=0130 [^\n]*mask=(\w+)", sbt) == ["22222222", "ffffffff"]
    assert re.findall(r"NAK_ISSUE [^\n]*pc=0200 [^\n]*mask=(\w+)", sbt) == ["cccccccc", "ffffffff"]
    assert len(re.findall(r"NAK_ISSUE [^\n]* op=exit ", sbt)) == 4
    assert len(re.findall(r"NAK_ISSUE [^\n]*op=bsync [^\n]*yield=1", sbt)) == 8
    report = {"native_static_instructions": 23, "native_warp_issues": 46,
              "load_masks": masks, "pixels": 64, "hits": 28, "misses": 36,
              "native_value_sites": ["0x70 predicate", "0xc0 load address", "0x150 store address"],
              "sbt": {"static_instructions": 41, "launches": 4, "lanes": 128, "context_load_lanes": 88,
                      "native_warp_issues": sbt.count("NAK_ISSUE ")},
              "load_to_waiting_consumer": waits, "after_injected_delay": delayed_waits,
              "image_sha256": hashlib.sha256(pixels).hexdigest(),
              "library": str(lib), "library_sha256": hashlib.sha256(lib.read_bytes()).hexdigest(),
              "negative_tests": ["stale PTX", "missing program", "native load address +4",
                                 "native store address +4 on last lane", "incorrect native guard"]}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
