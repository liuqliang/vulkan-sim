"""A shader resume and a loop back-edge share a destination, but not live-ins."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from rt_scene import SIM, require

sys.path[:0] = [str(SIM / "src/gpgpu-sim"), str(SIM / "tools/nak_rt")]
from compile_rt_nak import normalize
from rt_program import parse_stage


def check(compiler):
    # The old r3 is live on loop iterations, but undefined on initial resume.
    # Both the ABI pointer and predicate must survive either call.
    source = """
.entry caller() {
.reg .b32 %n1_r3;
.reg .pred %abi_pred;
.reg .b64 %abi_payload;
.local .align 8 .b8 frame[16];
call.uni target, (%abi_payload);
bra nvk_part_1;
nvk_part_1:
loop:
@%abi_pred st.local.b32 [frame], %n1_r3;
st.local.b64 [frame+8], %abi_payload;
mov.b32 %n1_r3, 42;
call.uni target, (%abi_payload);
@%abi_pred bra loop;
ret;
}
"""
    fn = parse_stage("resume.ptx", source)["caller"]
    fn["local_offsets"] = {"frame": 0}
    for i, op in enumerate(fn["ops"]):
        op["site"] = i
    rows = ["CALL_FRAMES", "F caller", *normalize(fn, call_frames=True), "END"]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "input", Path(tmp) / "output"
        src.write_text("\n".join(rows) + "\n")
        subprocess.run([compiler, src, dst], check=True)
        plan = dst.read_text().splitlines()
    require(plan[0] == "NAK-CALL-FRAMES 2 sm=120", "wrong NAK target")
    for pc in (0, 5):
        for side in ("B", "A"):
            moves = [line for line in plan if line.startswith(f"{side} {pc} ")]
            for reg in ("%abi_payload", "%abi_pred", "%n1_r3"):
                expected = int(pc == 5 or reg != "%n1_r3")
                require(sum(reg in line for line in moves) == expected,
                        f"wrong transfer of {reg} at {side} {pc}: {moves}")
    print("resume and loop live-ins verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path, help="path to nak-vsim-compile")
    check(parser.parse_args().compiler.resolve())
