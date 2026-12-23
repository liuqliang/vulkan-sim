"""Relocate the leaf operations of a resident RT NIR program into CUDA-Sim.

The stage selector, Context field operations, payload arithmetic and traversal
loop are already in the native shader. The only cross-function machine
argument after Local block layout is the pointer to that block.
"""

from pathlib import Path
import os
import re
import struct
from types import SimpleNamespace

# Mirrors enum abi_slot. Keep state for a shader invocation across its NIR
# resume parts. Report Any-Hit is an ordinary function returning one word.
SLOTS = [
    name.lower()
    for name in re.findall(
        r"^VSIM_ABI_SLOT\((\w+)\)$", Path(__file__).with_name("abi_slots.def").read_text(), re.M
    )
]


def slot(n):
    if not 0 <= n < len(SLOTS) - 1 + 16:
        raise ValueError("invalid invocation input")
    return SLOTS[n] if n < len(SLOTS) - 1 else "saved_attr_" + str(n - len(SLOTS) + 1)


def symbol(role, sid):
    if sid == 0xFFFFFFFF:
        return {3: "__rt_sm_null_anyhit", 4: "__rt_sm_null_intersection"}.get(
            role, "__rt_sm_null_final"
        )
    return {5: "__rt_sm_report_anyhit_", 6: "__rt_sm_callable_entry_"}.get(
        role, "__rt_sm_terminal_"
    ) + str(sid)


BLOCK = "%__rt_param_block"
OUTGOING = "__rt_outgoing_params"


def signature(role, sid):
    return f".func {symbol(role, sid)}(.reg .b64 {BLOCK})"


class Layout:
    def __init__(self, stages, depth):
        from rtcore_storage import validate, lane_stride, warp_prefix

        validate()
        if not 0 < depth <= 31:
            raise ValueError("invalid pipeline recursion depth")
        self.depth = depth
        self.attrs = max(s.attr for s in stages)
        if self.attrs % 4 or self.attrs > 64:
            raise ValueError("unsupported hit attribute size")
        self.layer = max(
            [16]
            + [
                ((int(c[1]) + 32 * int(c[2]) + 15) // 16) * 16
                for s in stages
                for c in s.calls.values()
                if c[0] == "outgoing"
            ]
        )
        self.attr_offset = self.layer * (depth + 1)
        self.stride = self.attr_offset + self.attrs * 32
        if self.stride > 0xFFFFFFFF:
            raise ValueError("resident object arena exceeds ABI limit")
        self.targets = [(r, 0xFFFFFFFF) for r in range(1, 5)]
        self.owner = stages[0].shader_id
        roles = {512: 3, 1024: 2, 2048: 1, 4096: 4, 8192: 6}
        for s in stages:
            stage = int(s.meta["stage"])
            if stage in roles:
                self.targets.append((roles[stage], s.shader_id))
            if stage == 512:
                self.targets.append((5, s.shader_id))
        self.constants = dict(
            layer_bytes=self.layer,
            attr_offset=self.attr_offset,
            max_depth=depth,
            context_base=int(
                os.environ.get("VULKAN_SIM_RTCORE_DRIVER_RUNTIME_CONTEXT_BASE", "0x10000000"), 0
            ),
            lane_stride=lane_stride(),
            warp_prefix=warp_prefix(),
        )
        if not 0 <= self.constants["context_base"] < 1 << 64 or self.constants["context_base"] % 64:
            raise ValueError("invalid Context arena address")
        self.frames = {"trace": 0, "callable": 0, "report": 0}

    def descriptor(self):
        sizes = self.frames
        depths = {
            k: (n if sizes[k] else 0)
            for k, n in [("trace", self.depth), ("callable", 8), ("report", 1)]
        }
        total = sum(depths[k] * sizes[k] for k in sizes)
        if total > 4096:
            raise ValueError(f"pipeline needs {total} bytes of continuation stack")
        largest = max(depths.values())
        fields = (
            ["version=1"]
            + [f"{k}_depth={depths[k]}" for k in depths]
            + [f"{k}_frame_bytes={sizes[k]}" for k in depths]
        )
        fields.extend(
            [
                f"stack_bytes_per_lane={total}",
                f"ccs_depth_class={1 << (largest - 1).bit_length() if largest else 0}",
                "compile_time_frozen=1",
            ]
        )
        return "// rtcore_continuation_resource_descriptor " + " ".join(fields)


def abi_register(stage, name, ty="b32"):
    if stage.registers.setdefault(name, ty) != ty:
        raise ValueError("incompatible ABI slot " + name)
    return "%abi_" + name


def leaf(part, name, indices, w, out):
    s = part.stage
    reg = lambda n, t="b32": abi_register(s, n, t)
    if name == "vsim_abi_input":
        key = slot(int(indices[0]))
        src = s.layout.constants.get(key)
        if key == "report_mode":
            src = int(s.role == 5)
        if key == "lane":
            src = "%tid.x"
        wide = len(out) == 2
        if src is None:
            src = reg(key, "b64" if wide else "b32")
        if isinstance(src, int):
            for i, dest in enumerate(out):
                part.put("mov.b32", dest, hex((src >> (32 * i)) & 0xFFFFFFFF))
        elif wide:
            part.unpack(out, src)
        else:
            part.put("mov.b32", out[0], src)
    elif name == "vsim_abi_callable_base":
        obj, size = indices
        symbol_name = f"nvk_callable_data_{obj}"
        if s.callable_objects.setdefault(symbol_name, size) != size:
            raise ValueError("inconsistent CallableData allocation")
        address = part.temp("b64")
        part.put("cvta.local.u64", address, symbol_name)
        part.unpack(out, address)
    elif name in ("vsim_abi_callable_load", "vsim_abi_callable_store"):
        (bits,) = indices
        if bits not in (8, 16, 32):
            raise ValueError("invalid CallableData access width")
        address = "[" + part.pack(*w[:2]) + "]"
        if name == "vsim_abi_callable_load":
            part.put(f"ld.u{bits}", out[0], address)
        else:
            part.put(f"st.u{bits}", address, w[2])
    elif name == "vsim_abi_state":
        part.put("mov.b32", reg(slot(int(indices[0]))), w[0])
    elif name == "vsim_abi_publish":
        if len(w) != 21:
            raise ValueError(f"publication has {len(w)} words")
        ctx, base = part.pack(*w[:2]), part.pack(*w[2:4])
        priv, payload = part.pack(*w[-4:-2]), part.pack(*w[-2:])
        part.put("st.global.u64", "[" + ctx + "+184]", "0")
        part.put(".rt_model_publish", ctx, base, *w[4:-4], priv, payload)
    elif name == "vsim_abi_traverse":
        result = f"%traversal_finished_{indices[0]}"
        s.observed[result] = "u32"
        part.put("rt_traverse", result, part.pack(*w[:2]), part.pack(*w[2:]))
        part.put("mov.b32", out[0], result)
    elif name == "vsim_abi_selection":
        for key, ty, src in zip(
            ("reason", "selector", "id", "component", "record", "final_id"),
            ("u32", "u32", "u32", "u32", "u64", "u32"),
            [*w[:4], part.pack(*w[4:6]), w[6]],
            strict=True,
        ):
            dst = f"%rt_dispatch_{indices[0]}_{key}"
            s.observed[dst] = ty
            part.put("mov." + ty, dst, src)
    elif name == "vsim_abi_release":
        part.put("rt_release", part.pack(*w))
    elif name == "vsim_abi_fence":
        if int(indices[0]) == 0:
            part.put("membar.cta")
        part.put("membar.gl")
    elif name == "vsim_abi_trap":
        flag = part.temp("pred")
        part.put("setp.ne.u32", flag, w[0], "0")
        part.put("@" + flag + " trap")
    elif name == "vsim_abi_resume":
        part.put("bra", "nvk_part_" + str(int(indices[0]) + 1))
    elif name == "vsim_abi_frame":
        site, spill, action = map(int, indices)
        typ = ("trace", "report", "callable")[action // 2]
        frame = (spill + 7) // 8 * 8 + 8
        s.frame = max(s.frame, frame)
        s.layout.frames[typ] = max(s.layout.frames[typ], frame)
        kind = {"trace": 1, "report": 3, "callable": 2}[typ]
        if site >= 128 or frame > 4096:
            raise ValueError("continuation frame cannot be encoded")
        tag = (1 << 26) | (kind << 24) | (site << 17) | (frame // 8 - 1)
        expected = part.temp("b64")
        part.put("mov.u64", expected, str(tag))
        part.put("shl.b64", expected, expected, "32")
        part.put("or.b64", expected, expected, "0x52544346")
        sp = reg("sp")
        addr = f"[nvk_frame+{frame - 8}]"
        flag = part.temp("pred")
        if action % 2 == 0:
            part.ops.append(
                f"// rtcore_continuation_push site={site} kind={typ} frame_bytes={frame}"
            )
            part.put("setp.ne.u32", flag, sp, "0")
            part.put("@" + flag + " trap")
            part.put("st.local.u64", addr, expected)
            part.put("add.u32", sp, sp, str(frame))
        else:
            actual = part.temp("b64")
            part.put("ld.local.u64", actual, addr)
            part.put("setp.ne.u64", flag, actual, expected)
            part.put("@" + flag + " trap")
            part.put("setp.ne.u32", flag, sp, str(frame))
            part.put("@" + flag + " trap")
            part.put("sub.u32", sp, sp, str(frame))
    elif name == "vsim_abi_call":
        role, sid = map(int, indices)
        sid &= 0xFFFFFFFF
        if (role, sid) not in s.layout.targets:
            raise ValueError("unresolved NIR call target")
        values = dict(context=part.pack(*w[:2]), launch=reg("launch", "b64"),
                      payload=part.pack(*w[2:4]), descriptor=reg("descriptor", "b64"),
                      depth=w[6], report_t=w[4], report_kind=w[5], record_index=w[7])
        for key in (s.report_arguments if role == 5 else s.arguments):
            ty, offset = s.parameters[key]
            if offset + int(ty[1:]) // 8 > s.outgoing_bytes:
                raise ValueError("CALL exceeds NIR parameter layout")
            part.put("st.local." + ty, f"[{OUTGOING}+{offset}]", values[key])
        s.calls_out = True
        part.put("cvta.local.u64", "%__rt_outgoing_ptr", OUTGOING)
        part.put("call.uni", symbol(role, sid), "(%__rt_outgoing_ptr)")
        if role == 5:
            ty, offset = s.parameters["result"]
            part.put("ld.local." + ty, reg("call_decision"), f"[{OUTGOING}+{offset}]")
    else:
        raise ValueError("unknown NIR ABI leaf " + name)


def body(stage, role, indices=None):
    from rt_stage import RuntimePart

    stage.role = role
    stage.calls_out = False
    stage.callable_objects = {}
    stage.observed = {}
    stage.registers = {}
    stage.frame = stage.scratch
    decls = []
    code = []
    for i in range(int(stage.meta["shader_parts"])) if indices is None else indices:
        declarations, instructions = RuntimePart(stage, i).build(stage.root / f"part-{i}")
        decls.extend(declarations)
        code.extend(instructions)
    start = []
    if role:
        for key in (stage.report_arguments if role == 5 else stage.arguments):
            if key in stage.registers:
                ty, offset = stage.parameters[key]
                start.append(f"ld.{ty} %abi_{key}, [{BLOCK}+{offset}];")
    else:
        for key, param in [
            ("launch", "__rt_launch_descriptor"),
            ("descriptor", "__vulkan_descriptor_table"),
        ]:
            if key in stage.registers:
                start.append(f"ld.param.u64 %abi_{key}, [{param}];")
        for key in ("context", "payload", "depth"):
            if key in stage.registers:
                start.append(f"mov.{stage.registers[key]} %abi_{key}, 0;")
        if "launch" not in stage.registers:
            abi_register(stage, "launch", "b64")
            start.append("ld.param.u64 %abi_launch, [__rt_launch_descriptor];")
        decls += [".reg .u32 %launch_coord, %launch_size, %launch_lane;", ".reg .pred %outside;"]
        for axis, dim in enumerate("xyz"):
            start.append(f"mov.u32 %launch_coord, %ctaid.{dim};")
            if axis == 0:
                start += [
                    "mov.u32 %launch_lane, %tid.x;",
                    "mad.lo.u32 %launch_coord, %launch_coord, 32, %launch_lane;",
                ]
            start += [
                f"ld.global.u32 %launch_size, [%abi_launch+{64 + 4 * axis}];",
                "setp.ge.u32 %outside, %launch_coord, %launch_size;",
                "@%outside bra shader_exit;",
            ]
    if "sp" in stage.registers:
        start.append("mov.u32 %abi_sp, 0;")
    if "warp" in stage.registers:
        decls += [".reg .u32 %grid_dim, %grid_cta;"]
        start += ["mov.u32 %abi_warp, %ctaid.z;"]
        for dim in "yx":
            start += [
                f"mov.u32 %grid_dim, %nctaid.{dim};",
                f"mov.u32 %grid_cta, %ctaid.{dim};",
                "mad.lo.u32 %abi_warp, %abi_warp, %grid_dim, %grid_cta;",
            ]
    decls += [f".reg .{t} {n};" for n, t in stage.observed.items()]
    decls += [f".reg .{t} %abi_{n};" for n, t in stage.registers.items()]
    if stage.calls_out:
        decls = [f".local .align 8 .b8 {OUTGOING}[{stage.outgoing_bytes}];",
                 ".reg .u64 %__rt_outgoing_ptr;"] + decls
    decls += [
        f".local .align 16 .b8 {name}[{size}];" for name, size in stage.callable_objects.items()
    ]
    if stage.frame:
        decls.append(f".local .align 16 .b8 nvk_frame[{stage.frame}];")
    end = ["membar.gl;"] if role in (3, 4) else []
    if role == 5:
        ty, offset = stage.parameters["result"]
        end = [f"st.{ty} [{BLOCK}+{offset}], %abi_call_decision;"]
    return "\n".join([*decls, *start, *code, "shader_exit:", *end, "ret;", "}"])


def module(s, layout):
    from rt_stage import STAGES

    s.layout = layout
    stage = STAGES[int(s.meta["stage"])]
    entry = f".entry MESA_SHADER_{stage}_func{s.shader_id}_main(.param .u64 __rt_launch_descriptor, .param .u64 __vulkan_descriptor_table) {{"
    from rt_ptx import PTX_HEADER
    lines = PTX_HEADER.copy()
    prototypes = {}
    for role, sid in layout.targets:
        own = sid == s.shader_id or (sid == 0xFFFFFFFF and s.shader_id == layout.owner)
        prototypes[signature(role, sid)] = own
    lines += [(".visible " if own else ".extern ") + sig + ";" for sig, own in prototypes.items()]
    lines.append(entry)
    if stage == "RAYGEN":
        lines.append(body(s, 0))
    else:
        lines.extend(["trap;", "exit;", "}"])
    for role, sid in layout.targets:
        if sid == s.shader_id:
            lines += [".visible " + signature(role, sid) + " {", body(s, role)]
    if s.shader_id == layout.owner:
        first = int(s.meta["shader_parts"])
        if int(s.meta["parts"]) != first + 2:
            raise ValueError("missing native null-stage programs")
        lines += [".visible " + signature(1, 0xFFFFFFFF) + " {", "ret;", "}"]
        for role, part in ((3, first), (4, first + 1)):
            lines += [".visible " + signature(role, 0xFFFFFFFF) + " {", body(s, role, [part])]
    return "\n".join(lines) + "\n"


def write_stack_sizes(directory, stages, frames, depth):
    """Publish per-stage Local bytes from the final NAK machine layout.

    VST1 is a little-endian u32 table. A stage with several ABI entry
    functions reports their maximum. Resume parts share the same activation.
    """
    data = bytearray(struct.pack("<4sII", b"VST1", len(stages), depth))
    for s in stages:
        stage, sid = int(s.meta["stage"]), s.shader_id
        if stage == 256:  # raygen
            names = [f"MESA_SHADER_RAYGEN_func{sid}_main"]
        elif stage == 8192:  # callable
            names = [symbol(6, sid)]
        elif stage == 512:  # regular and Report Any-Hit
            names = [symbol(3, sid), symbol(5, sid)]
        else:
            names = [symbol(1, sid)]
        size = max(frames[name][0] for name in names)
        data.extend(struct.pack("<III", sid, stage, size))
    extents = [int(s.meta["record_bytes"]) for s in stages]
    if any(extents):
        data.extend(b"SBT1")
        for size in extents:
            data.extend(struct.pack("<I", size))
    (directory / "stack.bin").write_bytes(data)


def link(stages, directory, depth, mode, object_link):
    import rt_program, rtcore_sm_retire
    from machine_frames import apply_machine_frames

    if mode != "resident-megakernel":
        raise ValueError("unsupported NVK execution mode " + mode)
    layout = Layout(stages, depth)
    shaders = []
    for s in stages:
        source = module(s, layout)
        shaders.append(
            SimpleNamespace(filePath=str(s.output), lines=[SimpleNamespace(fullLine=source)])
        )
    for shader in shaders:
        shader.lines[0].fullLine += "\n".join(
            [
                layout.descriptor(),
                f"// rtcore_execution_mode mode={mode}",
                f"// rtcore_sm_objects=2 attribute_bytes={layout.attrs} layer_bytes={layout.layer} layers={depth + 1} warp_bytes={layout.stride}",
                "// rtcore_sm_terminal_calls=1",
                "// rtcore_sm_attribute_instructions=1",
                f"// rtcore_sm_attribute_storage_bytes={layout.attrs}",
                "// rtcore_sm_anyhit_calls=1",
                "// rtcore_sm_intersection_calls=1",
                "// rtcore_sm_report_body_instructions=1",
                "// rtcore_sm_callable_calls=1 launch_descriptor_bytes=80",
                "// rtcore_sm_retire_model=release_v1",
                "// rtcore_sm_context_instructions=1",
                "// rtcore_sm_publication_model=store_v1",
                "// vulkan_gpu_descriptors=table_v1",
                "// rtcore_sm_launch=ordinary_v1 descriptor_bytes=80",
                "// rtcore_sm_report_instructions=range_v1",
                "// nvk_resident_abi=nir_v1",
                "// rtcore_sm_local_params=block_v1",
                "// rtcore_sm_caller_save=local_v1",
                "// nvk_machine_frames=1",
                "",
            ]
        )
    frames = apply_machine_frames(shaders, directory, object_link)
    rtcore_sm_retire.verify_final(shaders)
    rt_program.write_pipeline(
        shaders,
        directory,
        depth,
        mode,
        os.environ.get("VULKAN_SIM_NAK_MODE") == "timing",
        object_link=object_link,
        machine_frames=frames,
    )
    write_stack_sizes(directory, stages, frames, depth)
