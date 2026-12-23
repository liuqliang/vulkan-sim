"""Link NAK stage bodies and NIR continuations against Vulkan-Sim's SM RT ABI."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from rt_ptx import Part, atomic_ptx, instruction_lines, verify_target, words

STAGES = {
    256: "RAYGEN",
    512: "ANY_HIT",
    1024: "CLOSEST_HIT",
    2048: "MISS",
    4096: "INTERSECTION",
    8192: "CALLABLE",
}


class RuntimePart(Part):
    def __init__(self, stage, index):
        super().__init__(f"nvk_{index}")
        self.stage = stage
        self.index = index
        self.code = []
        self.site = 0

    def var(self, name, kind="b32"):
        return super().var(f"n{self.index}_{name}", kind)

    def pack(self, low, high):
        lo, hi = self.temp("b64"), self.temp("b64")
        self.put("cvt.u64.u32", lo, low)
        self.put("cvt.u64.u32", hi, high)
        self.put("shl.b64", hi, hi, "32")
        self.put("or.b64", lo, lo, hi)
        return lo

    def unpack(self, dst, reg):
        hi = self.temp("b64")
        self.put("cvt.u32.u64", dst[0], reg)
        self.put("shr.b64", hi, reg, "32")
        self.put("cvt.u32.u64", dst[1], hi)

    def abi(self, op, dst, args):
        from resident import abi_register, leaf

        name, *fields = op.split(".")[1:]
        indices = list(map(int, fields))
        w = [self.value(v) for v in args]
        out = [self.value(v) for v in dst]

        def reg(key, ty="b32"):
            return abi_register(self.stage, key, ty)

        if name.startswith("vsim_abi_"):
            leaf(self, name, indices, w, out)
        elif name == "rt_resume":
            if indices[0] + 1 != self.index:
                raise ValueError("wrong NIR resume index")
        elif name in ("vsim_resource", "vsim_image_store", "vsim_image_load", "vsim_texture_lod"):
            desc_set, binding = indices[:2]
            push = desc_set == 4 and binding < 6 and name == "vsim_resource"
            if (desc_set >= 4 and not push) or binding >= 32:
                raise ValueError("unsupported descriptor set or binding")
            addr = self.temp("b64")
            self.put("ld.global.u64", addr, f"[{reg('descriptor', 'b64')}+{(desc_set * 32 + binding) * 8}]")
            if name == "vsim_resource":
                self.put("ld.global.u64", addr, "[" + addr + "]")
                self.unpack(out, addr)
                return
            offset = self.temp("b64")
            self.put("mul.wide.u32", offset, w[0], "64")
            self.put("add.u64", addr, addr, offset)
            image = [self.temp("b64") for _ in range(8 if name == "vsim_texture_lod" else 5)]
            for i, word in enumerate(image):
                self.put("ld.global.u64", word, f"[{addr}+{8 * i}]")
            if name == "vsim_image_store":
                self.put(
                    "image_deref_store",
                    image[0],
                    *w[1:],
                    "1",
                    "0",
                    "0",
                    *map(str, indices[3:]),
                    *image[1:],
                    str(binding),
                )
            elif name == "vsim_image_load":
                self.put(
                    "image_deref_load",
                    image[0],
                    *out,
                    *w[1:],
                    "1",
                    "0",
                    "0",
                    *map(str, indices[3:]),
                    *image[1:],
                    str(binding),
                )
            else:
                x, y, z, lod = w[1:]
                self.put("txl", image[0], addr, *out, x, y, lod, z, *image[1:], str(binding))
        elif name in ("load_ray_launch_id", "load_ray_launch_size"):
            if name == "load_ray_launch_id":
                lane = self.temp()
                self.put("mov.u32", lane, "%tid.x")
                self.put("mov.u32", out[0], "%ctaid.x")
                self.put("mad.lo.u32", out[0], out[0], "32", lane)
                for dst, dim in zip(out[1:], "yz"):
                    self.put("mov.u32", dst, "%ctaid." + dim)
            else:
                for i, d in enumerate(out):
                    self.put("ld.global.u32", d, f"[{reg('launch', 'b64')}+{64 + 4 * i}]")
        else:
            ctx = reg("context", "b64")
            final = self.stage.role == 2
            if name == "load_ray_t_max" and self.stage.role == 5:
                self.put("mov.b32", out[0], reg("report_t"))
                return
            if name == "load_ray_hit_kind" and self.stage.role == 5:
                self.put("and.b32", out[0], reg("report_kind"), "255")
                return
            offsets = {
                "load_ray_world_origin": 32,
                "load_ray_world_direction": 44,
                "load_ray_t_min": 56,
                "load_ray_t_max": {1: 60, 2: 136, 3: 392, 4: 240}.get(self.stage.role),
                "load_ray_instance_custom_index": 152 if final else 408,
                "load_ray_geometry_index": 144 if final else 400,
                "vsim_primitive_id": 140 if final else 396,
                "load_ray_flags": 64,
                "load_ray_hit_kind": 132 if final else 428,
            }
            if name in (
                "load_ray_world_to_object",
                "load_ray_object_to_world",
                "load_ray_object_origin",
                "load_ray_object_direction",
            ):
                metadata = self.temp("b64")
                self.put("ld.global.u64", metadata, f"[{ctx}+{160 if final else 416}]")
                cols = (
                    (80, 92, 104, 52) if name == "load_ray_object_to_world" else (16, 28, 40, 116)
                )
                if name.endswith("_object") or name.endswith("_world"):
                    (col,) = indices
                    for i, d in enumerate(out):
                        self.put("ld.global.b32", d, f"[{metadata}+{cols[col] + 4 * i}]")
                else:
                    origin = name.endswith("_origin")
                    world = [self.temp() for _ in range(3)]
                    for i, v in enumerate(world):
                        self.put("ld.global.b32", v, f"[{ctx}+{(32 if origin else 44) + 4 * i}]")
                    for i, d in enumerate(out):
                        terms = []
                        for j, v in enumerate(world):
                            a = self.temp()
                            self.put("ld.global.b32", a, f"[{metadata}+{cols[j] + 4 * i}]")
                            self.put("mul.f32", a, a, v)
                            terms.append(a)
                        self.put("add.f32", d, terms[0], terms[1])
                        self.put("add.f32", d, d, terms[2])
                        if origin:
                            trans = self.temp()
                            self.put("ld.global.b32", trans, f"[{metadata}+{cols[3] + 4 * i}]")
                            self.put("add.f32", d, d, trans)
                return
            if offsets.get(name) is None:
                raise ValueError("unsupported RT builtin " + name)
            for i, d in enumerate(out):
                self.put("ld.global.b32", d, f"[{ctx}+{offsets[name] + 4 * i}]")
            if name == "load_ray_hit_kind":
                if not final:
                    self.put("shr.u32", out[0], out[0], "16")
                self.put("and.b32", out[0], out[0], "255")

    def memory(self, op, dst, args):
        if ".local." not in op:
            return super().memory(op, dst, args)
        m = re.fullmatch(r"\[rZ(?:\+(0x[0-9a-f]+))?\]", args[0])
        if not m:
            raise ValueError("dynamic Local scratch addressing requires a frame address")
        n = int(op.rsplit("b", 1)[1]) // 32
        off = int(m[1] or "0", 0)
        if off + 4 * n > self.stage.scratch:
            raise ValueError("Local access outside NIR frame")
        regs = words(dst[0] if dst else args[1])
        if len(regs) != n:
            raise ValueError("NAK Local width mismatch")
        values = [self.value(r) for r in regs]
        value = values[0] if n == 1 else "{" + ", ".join(values) + "}"
        opcode = ("ld" if dst else "st") + ".local" + (f".v{n}" if n > 1 else "") + ".b32"
        addr = f"[nvk_frame+{off}]"
        self.put(opcode, *([value, addr] if dst else [addr, value]))

    def build(self, directory):
        for label, ni in instruction_lines(directory):
            if label:
                self.code.append(f"nvk_{self.index}_{label}:")
                continue
            origin, guard, dst, op, args = ni
            self.ops = []
            prefix = (
                ""
                if not guard
                else "@" + ("!" if "!" in guard else "") + self.value(guard.lstrip("@!")) + " "
            )
            if op == "bra":
                self.put(prefix + "bra", f"nvk_{self.index}_{args[0]}")
            elif op == "exit":
                self.put(prefix + "bra", "shader_exit")
            elif guard:
                raise ValueError(f"predicated NAK operation {op}")
            elif op == "bclear":
                self.put("mov.b32", self.var(dst[0]), "0")
            elif op == "bssy":
                # NAK's bar_set_nv always sets a cleared barrier for the
                # participating lanes. BMOV can spill this mask across CALL.
                if args[1] != "pT":
                    raise ValueError("unsupported conditional NAK barrier set")
                self.put("activemask.b32", self.var(dst[0]))
            elif op == "bsync":
                self.put("mov.b32", self.temp(), self.var(args[0]))
            elif op == "nop":
                pass
            elif op.startswith("sim."):
                self.abi(op, dst, args)
            elif op.startswith(("ld.", "st.", "atom.")):
                self.memory(op, dst, args)
            else:
                self.alu(op, dst, args)
            if not op.startswith("sim."):
                for token in [*dst, *args]:
                    for bar in re.findall(r"\bb\d+\b", token):
                        self.var(bar)
                if not self.ops:
                    self.put("mov.b32", self.var("nop"), "0")
                key = f"{self.stage.shader_id} {self.index} {self.site}"
                self.code.append("// nvk_object_begin " + key)
                self.code.extend(self.ops)
                self.code.append("// nvk_object_end " + key)
            elif op.split(".")[1] in ("vsim_image_store", "vsim_image_load", "vsim_texture_lod"):
                key = f"{self.stage.shader_id} {self.index} {self.site}"
                self.code.extend(
                    ["// nvk_image_begin " + key, *self.ops, "// nvk_image_end " + key]
                )
            else:
                self.code.extend(self.ops)
            self.site += 1
        head = [f".reg .{typ} %{name};" for name, typ in self.regs.items()]
        for n, cmp in [("always", "eq"), ("never", "ne")]:
            if f"n{self.index}_{n}" in self.regs:
                head.append(f"setp.{cmp}.u32 %n{self.index}_{n}, 0, 0;")
        return head, [f"nvk_part_{self.index}:", *self.code]


class Stage:
    def __init__(self, root):
        self.root = root
        self.meta = dict(line.split() for line in (root / "stage").read_text().splitlines())
        if self.meta.get("abi_version") != "1":
            raise ValueError("NVK compiler did not emit resident NIR ABI version 1")
        self.attr = 0
        with (root / "parameters").open() as parameters:
            tag, size = next(parameters).split()
            if tag != "outgoing":
                raise ValueError("missing NIR outgoing frame size")
            self.outgoing_bytes = int(size)
            fields = [line.split() for line in parameters]
            self.parameters = {key: (ty, int(offset)) for _, key, ty, offset in fields}
            self.arguments = [key for kind, key, _, _ in fields if kind == "argument"]
            self.report_arguments = [key for kind, key, _, _ in fields
                                     if kind in ("argument", "report_argument")]
        self.calls = {}
        for line in (root / "interface").read_text().splitlines():
            tag, *fields = line.split()
            if tag == "attribute":
                self.attr = max(self.attr, int(fields[0]))
            elif tag == "call":
                self.calls[int(fields[0])] = fields[1:]
            else:
                raise ValueError(f"unknown NIR interface {line}")
        self.scratch = int(self.meta["scratch"])


def compile_stage(stage, entry, spv, shader_id, output):
    request = dict(
        stage=stage,
        entry=entry,
        shader_id=shader_id,
        spv=str(spv.resolve()),
        output=str(output.resolve()),
        spirv_sha256=hashlib.sha256(spv.read_bytes()).hexdigest(),
    )
    spv.with_suffix(".request.json").write_text(json.dumps(request) + "\n")


def verify_bindings(directory, program):
    root = Path(str(Path(directory).resolve()) + ".nvk")
    parts = {}
    for stage in program["stages"]:
        for fn in stage["functions"].values():
            for inst in fn["ops"]:
                if "nvk_object" not in inst:
                    continue
                sid, part, pc = inst["nvk_object"]
                if (sid, part) not in parts:
                    path = root / f"stage-{sid}.nvk" / f"part-{part}"
                    parts[sid, part] = [ni for _, ni in instruction_lines(path) if ni]
                _, guard, _, op, args = parts[sid, part][pc]
                if op in ("bra", "exit"):
                    predicate = guard.removeprefix("@").removeprefix("!")
                    pred = ("!" if "!" in guard else "") + f"%n{part}_{predicate}" if guard else ""
                    label = "shader_exit" if op == "exit" else f"nvk_{part}_{args[0]}"
                    if inst["op"] != "bra" or inst["args"] != [label] or inst["pred"] != pred:
                        raise ValueError(
                            f"changed NVK control target or predicate at {sid}/{part}/{pc}"
                        )
                elif op.startswith("atom."):
                    if inst["role"] != "global_atomic" or inst["op"] != atomic_ptx(op):
                        raise ValueError(f"changed NVK atomic effect at {sid}/{part}/{pc}")
                elif op.startswith(("ld.", "st.")):
                    head, space, *_ = op.split(".")
                    kind = "load" if head == "ld" else "store"
                    width = int(op.rsplit("b", 1)[1])
                    ptx = inst["op"].split(".")
                    vector = next((int(k[1:]) for k in ptx if k.startswith("v")), 1)
                    if inst["role"] != f"{space}_{kind}" or width != vector * int(ptx[-1][1:]):
                        raise ValueError(f"changed NVK memory effect or width at {sid}/{part}/{pc}")
                elif op == "bssy":
                    if inst["op"] != "activemask.b32":
                        raise ValueError(f"changed NVK barrier mask at {sid}/{part}/{pc}")
                elif op == "vote.any":
                    if inst["op"] != "vote.sync.any.pred":
                        raise ValueError(f"changed NVK vote at {sid}/{part}/{pc}")
                elif inst["role"] != "alu":
                    raise ValueError(f"changed NVK scalar effect at {sid}/{part}/{pc}")


def sources(directory):
    root = Path(str(Path(directory).resolve()) + ".nvk")
    stages = {}
    for path in root.glob("stage-*.nvk"):
        req = json.loads((path / "input.json").read_text())
        sid = req["shader_id"]
        spv = path.with_suffix(".spv")
        if sid in stages or hashlib.sha256(spv.read_bytes()).hexdigest() != req["spirv_sha256"]:
            raise ValueError("original module differs from NVK pipeline input")
        meta = dict(line.split() for line in (path / "stage").read_text().splitlines())
        verify_target(path, meta)
        parts = []
        for ix in range(int(meta["parts"])):
            part = path / f"part-{ix}"
            blob = (part / "scheduled.nak").read_bytes()
            ops = [op[3] for _, op in instruction_lines(part) if op]
            parts.append(dict(ops=ops, scheduled_sha256=hashlib.sha256(blob).hexdigest()))
        stages[sid] = dict(
            sm=int(meta["sm"]),
            stage=req["stage"],
            entry=req["entry"],
            spirv_sha256=req["spirv_sha256"],
            **(
                dict(abi_version=int(meta["abi_version"]), shader_parts=int(meta["shader_parts"]))
                if "abi_version" in meta
                else {}
            ),
            scratch=int(meta["scratch"]),
            parts=parts,
        )
    return stages


@contextmanager
def pipeline_session(directory):
    from rt_ptx import export_stage

    sim = Path(__file__).resolve().parents[2]
    compiler = Path(
        os.environ.get(
            "VULKAN_SIM_NVK_COMPILER", sim / "build/nak-sm120/src/nouveau/vulkan/nvk-vsim-rt"
        )
    )
    root = Path(str(Path(directory).resolve()) + ".nvk")
    env = dict(os.environ, NOUVEAU_CHIPSET="1b6", MESA_SHADER_CACHE_DISABLE="true")
    shim = env.get("VULKAN_SIM_NVK_SHIM")
    bundled_shim = sim / "build/nak-sm120/src/nouveau/drm-shim/libnouveau_noop_drm_shim.so"
    if shim or bundled_shim.is_file():
        env["LD_PRELOAD"] = str(Path(shim or bundled_shim).resolve(strict=True))
    for key in ("NAK_DEBUG", "NVK_DEBUG", "VSIM_NVK_EXPORT", "VSIM_NVK_SESSION_STAGE"):
        env.pop(key, None)
    proc = subprocess.Popen(
        [compiler, "--session"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )

    def send(*args):
        proc.stdin.write(b"".join(os.fsencode(str(arg)) + b"\0" for arg in args))
        proc.stdin.flush()
        if proc.stdout.readline() != b"VSIM_OK\n":
            raise RuntimeError("NVK compiler failed during " + str(args[0]))

    try:
        requests = [json.loads(p.read_text()) for p in root.glob("stage-*.request.json")]
        if not requests:
            raise ValueError("missing original SPIR-V for NVK pipeline")
        for req in sorted(requests, key=lambda r: r["shader_id"]):
            spv = Path(req["spv"])
            if hashlib.sha256(spv.read_bytes()).hexdigest() != req["spirv_sha256"]:
                raise ValueError("SPIR-V changed during pipeline compilation")
            stage_root = spv.with_suffix(".nvk")
            sid = req["shader_id"]
            send("stage", sid, req["stage"], req["entry"], spv, stage_root)
            (stage_root / "input.json").write_text(json.dumps(req, indent=2) + "\n")
        send("finish")
        stages = []
        for req in sorted(requests, key=lambda r: r["shader_id"]):
            path = Path(req["spv"]).with_suffix(".nvk")
            s = Stage(path)
            s.shader_id = req["shader_id"]
            s.output = Path(req["output"])
            export_stage(path, s.shader_id)
            stages.append(s)
        yield stages, lambda normalized, physical: send("link", normalized, physical)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        rc = proc.wait()
    if rc:
        raise RuntimeError(f"NVK compiler exited with {rc}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=int)
    p.add_argument("entry")
    p.add_argument("spv", type=Path)
    p.add_argument("shader_id", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    compile_stage(**vars(args))
