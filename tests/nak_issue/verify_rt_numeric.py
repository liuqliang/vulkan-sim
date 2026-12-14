"""Validate strict Scene 0 captures of five shader types and the rt_numeric.rgen fixture."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct

from issue_cycles import read_cycles
from rt_scene import require


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def capture(root, width, height):
    log = (root / "render.log").read_text(errors="replace")
    require("SIM_BACKEND nvk frontend=nvk nak=timing" in log and
            "RT_IMAGE_READBACK completion=fence source=application" in log and
            "NAK_RT_DISPATCH kernel=" in log, f"failed render in {root}")
    images = [(root / f"binding-{i}.rgba32f").read_bytes() for i in (1, 2)]
    require(all(len(image) == width * height * 16 for image in images), str(root))
    warps, _, retired = read_cycles(root)
    ops, stores, masks = Counter(), Counter(), []
    for warp in warps.values():
        for (pc, op, _, obj, role, mask, effects), _, completions in warp:
            require(len(completions) == 1, f"incomplete issue at {root} {pc}")
            if obj != "-":
                ops[op] += 1
            if role == "image_deref_store":
                stores[pc] += int(effects, 16).bit_count()
            if role == "rt_traverse":
                masks.append(int(mask, 16))
    require(sorted(stores.values()) == [width * height] * 2, str(stores))
    ir = json.loads((root / "mesa/gpgpusimShaders/pipeline_0.native/pipeline.rtir").read_bytes())
    regs = ir["nak_registers"]
    stage = regs["stages"]["MESA_SHADER_RAYGEN_0.ptx"]
    budget = max(regs["functions"][fn]["allocated_gprs"] + regs["functions"][fn]["reserved_gprs"]
                 for fn in stage["reachable"])
    require(stage["registers"] == budget, f"wrong linked register budget in {root}")
    print(root, retired, "instructions", budget, "registers")
    return images, ops, masks


def check_matrix(root, camera):
    checksum = 0x3e000000
    for word in struct.unpack_from("<64I", camera.read_bytes()):
        checksum = ((checksum ^ word) * 16777619 + 0x9e3779b9) & 0xffffffff
    encoded = [((checksum >> shift) & 255) * f32(1 / 255) for shift in (0, 8, 16)]
    green, blue, miss = (.125, .875, .25, 0.), (.25, .125, .875, 0.), (1., 0., 1., 0.)
    for num in (4, 21, 23, 24, 25):
        w, h = (3, 1) if num == 21 else (4, 4)
        images, ops, masks = capture(root / str(num), w, h)
        if num == 4:
            require(ops["f2i.i32.f32.rz.ftz"] and len(masks) >= 16, "missing foveated samples")
            linear = struct.unpack("<64f", images[0])
            require(any(linear) and struct.pack("<64f", *map(math.sqrt, linear)) == images[1],
                    "foveated gamma image")
            continue
        if num == 21:
            require(masks == [7, 6, 4], f"wrong recursive masks {masks}")
            colors = [((x+1)/4, (3-x)/4, .25, 0.) for x in range(w)]
        else:
            require(ops["lop3.LUT[0x3c]"], f"missing native XOR in {num}")
            if num == 23:
                # The four central rays hit. The other rays have no hit seed.
                colors = [green if i in (5, 6, 9, 10) else miss for i in range(16)]
            if num == 24:
                colors = [green, blue] * 8
            if num == 25:
                colors = [(*encoded, 0.)] * 16
        expected = b"".join(struct.pack("<4f", *c) for c in colors)
        require(images == [expected, expected], f"wrong result for {num}")


def check_numeric(root):
    images, ops, _ = capture(root, 4, 4)
    require(ops["vote.any"] == 4 and ops["f2i.i32.f32.rz.ftz"] and
            ops["i2f.f32.i32.re"] and ops["lop3.LUT[0x3c]"], "numeric op coverage")
    first, second = bytearray(), bytearray()
    for y in range(4):
        for x in range(4):
            val = (x - 2) * 1.75
            first += struct.pack("<4f", val, int(val) ^ 1, x ^ 3, int(y % 2 == 0))
            second += struct.pack("<4f", 4 - x, x, y, 1)
    require(images == [first, second], "conversion, LUT, subtraction or active vote mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("camera", type=Path, help="Scene 0 square view camera uniform buffer")
    parser.add_argument("numeric", type=Path)
    args = parser.parse_args()
    check_matrix(args.matrix, args.camera)
    check_numeric(args.numeric)
