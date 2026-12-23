"""Freeze the final SM software program, including the separately registered callees."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


NAME = r"[A-Za-z_$][\w$]*"
HEADER = re.compile(rf"(?:\.visible\s+)?\.(entry|func)\s+({NAME})\s*\((.*?)\)\s*\{{")
SCALAR = r"(?:pred|[busf](?:8|16|32|64))"
REGISTER = re.compile(rf"\.reg\s+\.({SCALAR})\s+(.+);")
FRAME = re.compile(rf"\.local\s+\.align\s+(\d+)\s+\.b8\s+({NAME})\[(\d+)\];")
ARG = re.compile(rf"\.(param|reg)\s+\.({SCALAR})\s+(%?{NAME})")
OP = re.compile(rf"(?:@(!?%?{NAME})\s+)?([\w.]+)(?:\s+(.*?))?\s*;")


def operands(text):
    """A vector, an address and a call argument list are each one operand."""
    if not text:
        return []
    args = re.findall(r"\{[^{}]*\}|\[[^\[\]]*\]|\([^()]*\)|[^,\s][^,]*", text.strip())
    result = [v.strip() for v in args]
    if re.sub(r"\s", "", ",".join(result)) != re.sub(r"\s", "", text):
        raise ValueError(f"invalid operands {text}")
    return result


def role(op):
    head = op.split(".")[0]
    if op.startswith("atom.global."):
        return "global_atomic"
    if head in ("ld", "st"):
        space = next((s for s in op.split(".")[1:] if s in ("local", "global", "param", "shared")), "generic")
        return f"{space}_{'load' if head == 'ld' else 'store'}"
    if head in ("bra", "call", "ret", "exit", "trap", "membar", "vote", "activemask",
                "rt_traverse", "rt_release", "image_deref_load", "image_deref_store", "txl"):
        return head
    if head not in ("mov", "add", "mad", "mul", "setp", "cvt", "selp", "sub", "or", "and", "xor",
                    "not", "shl", "shr", "cvta", "neg", "abs", "min", "max", "rcp", "rsqrt",
                    "sqrt", "lg2", "ex2", "div", "fma", "prmt", "set"):
        raise ValueError(f"unsupported lowered operation {op}")
    return "alu"


def parse_stage(filename, text, source_map=False):
    functions = {}
    fn = None
    scope = 0
    obj = image = None
    for line_no, raw in enumerate(text.splitlines(), 1):
        image_marker = re.fullmatch(r"\s*// nvk_image_(begin|end) (\d+) (\d+) (\d+)\s*",raw)
        if image_marker:
            key = list(map(int,image_marker.groups()[1:]))
            if fn is None or (image_marker[1]=='begin') != (image is None):
                raise ValueError(f'{filename}:{line_no}: misplaced image marker')
            if image is None:
                image = key,len(fn['ops'])
            else:
                effects = [op for op in fn['ops'][image[1]:]
                           if op['role'] in ('image_deref_store','image_deref_load','txl')]
                if image[0]!=key or len(effects)!=1: raise ValueError('NVK image event changed')
                effects[0]['nvk_image'] = key
                image = None
            continue
        marker = re.fullmatch(r"\s*// nvk_object_(begin|end) (\d+) (\d+) (\d+)\s*", raw)
        if marker:
            key = list(map(int, marker.groups()[1:]))
            if fn is None or (marker[1] == 'begin') != (obj is None):
                raise ValueError(f'{filename}:{line_no}: misplaced NVK object marker')
            if marker[1] == 'begin':
                obj = (key,len(fn['ops']))
            else:
                if key != obj[0] or obj[1] == len(fn['ops']):
                    raise ValueError(f'{filename}:{line_no}: missing NVK functional range')
                span = fn['ops'][obj[1]:]
                # The active mask is a functional input to a single native
                # vote, with no intervening branch or separate issue slot.
                if (len(span) >= 2 and span[-1]['op'] == 'vote.sync.any.pred' and
                        span[-2]['op'] == 'activemask.b32' and
                        span[-2]['args'] == span[-1]['args'][2:]):
                    span[-2]['role'] = 'alu'
                effects = [i for i in span if i['role'] != 'alu']
                if len(effects)>1 or (effects and effects[0] is not span[-1]):
                    raise ValueError(f'{filename}:{line_no}: invalid NVK operation range {key}')
                for inst in span[:-1]: inst['nvk_shadow'] = True
                span[-1]['nvk_object'] = key
                obj = None
            continue
        line = raw.partition("//")[0].strip()
        if not line:
            continue
        try:
            if fn is None:
                header = HEADER.fullmatch(line)
                if not header:
                    if line.startswith((".version ", ".target ", ".address_size ")) or re.fullmatch(
                            rf"\.(?:extern|visible)\s+\.func\s+{NAME}\s*\([^()]*\);", line):
                        continue
                    raise ValueError("unrecognized module declaration")
                kind, name, args = header.groups()
                if name in functions:
                    raise ValueError("duplicate function")
                params = []
                for arg in operands(args):
                    match = ARG.fullmatch(arg)
                    if not match:
                        raise ValueError(f"unsupported argument {arg}")
                    params.append(list(match.groups()))
                fn = functions[name] = dict(kind=kind, args=params, regs={}, local={}, labels={},
                                            ops=[], annotations=[])
                if source_map:
                    fn['header_line'] = line_no
                scope = 1
                continue
            if line == "{":
                scope += 1
                continue
            closing = line.endswith("}")
            if closing:
                line = line[:-1].strip()
            if line:
                if line.endswith(":") and re.fullmatch(NAME, line[:-1]):
                    label = line[:-1]
                    if label in fn["labels"]:
                        raise ValueError(f"duplicate label {label}")
                    fn["labels"][label] = len(fn["ops"])
                elif reg := REGISTER.fullmatch(line):
                    for r in operands(reg[2]):
                        if not re.fullmatch(rf"%?{NAME}", r) or r in fn["regs"]:
                            raise ValueError(f"invalid or duplicate register {r}")
                        fn["regs"][r] = reg[1]
                elif frame := FRAME.fullmatch(line):
                    align, symbol, size = frame.groups()
                    if symbol in fn["local"]:
                        raise ValueError(f"duplicate Local allocation {symbol}")
                    fn["local"][symbol] = [int(align), int(size)]
                elif line.startswith(".rt_model_publish "):
                    after = len(fn["ops"]) - 1
                    if (after < 0 or fn["ops"][after]["op"] != "st.global.u64"
                            or fn["ops"][after]["pred"] or
                            any(a["after"] == after for a in fn["annotations"])):
                        raise ValueError("publication must follow one unpredicated Context store")
                    fn["annotations"].append(dict(after=after, text=line))
                else:
                    inst = OP.fullmatch(line)
                    if not inst:
                        raise ValueError("unsupported instruction syntax")
                    guard, opc, args = inst.groups()
                    fn["ops"].append(dict(op=opc, args=operands(args), pred=guard or "", role=role(opc),
                                          line=line_no, text=line))
            if closing:
                scope -= 1
                if scope == 0:
                    fn = None
        except ValueError as error:
            raise ValueError(f"{filename}:{line_no}: {error} in {line}") from error
    if fn is not None or obj is not None or image is not None or not functions:
        raise ValueError(f"{filename}: incomplete functions")
    return functions


def ptx_layout(source, functions):
    # Keep declarations, labels, ABI publication directives, and line numbers.
    # Only instruction slots are filled from the shared lowering.
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    literal, last = [], 0
    for fn in functions.values():
        for inst in fn["ops"]:
            line = inst["line"] - 1
            token = inst.pop("text")
            pos = source.index(token, starts[line], starts[line + 1])
            literal.append(source[last:pos])
            last = pos + len(token)
    return literal + [source[last:]]


def legacy_local_layout(name, objects):
    # Match ptx_recognizer::add_identifier for the PTX frontend.
    size, offsets = 0, {}
    for symbol, (_, width) in objects.items():
        if width <= 0:
            raise ValueError(f"{name}: invalid Local object size")
        align = width if width < 128 and width & (width - 1) == 0 else 128
        size += (-size) % align
        offsets[symbol] = size
        size += width
    return size, offsets


def freeze(sources, depth, execution_mode, machine_frames=None):
    stages, definitions = [], {}
    for filename, source in sorted(sources, key=lambda item: int(Path(item[0]).stem.rsplit("_", 1)[1])):
        functions = parse_stage(filename, source)
        stages.append(dict(file=filename, functions=functions, ptx_layout=ptx_layout(source, functions)))
        for name, fn in functions.items():
            if name in definitions:
                raise ValueError(f"duplicate pipeline definition {name}")
            definitions[name] = fn
    site = 0
    for name, fn in definitions.items():
        if machine_frames is None:
            frame_bytes, offsets = legacy_local_layout(name, fn["local"])
        else:
            frame_bytes, placed = machine_frames[name]
            if {k: v[1] for k, v in placed.items()} != {k: v[1] for k, v in fn["local"].items()}:
                raise ValueError(f"{name}: NAK Local objects differ from functional declarations")
            offsets = {k: v[0] for k, v in placed.items()}
        fn["frame_bytes"], fn["local_offsets"] = frame_bytes, offsets
        for inst in fn["ops"]:
            inst["site"] = site
            site += 1
            if inst["role"] == "call" and inst["args"][0] not in definitions:
                raise ValueError(f"{name}: unresolved call {inst['args'][0]}")
            if inst["role"] == "bra" and inst["args"][0] not in fn["labels"]:
                raise ValueError(f"{name}: unresolved branch {inst['args'][0]}")
    return dict(format="vsim-rtir-2", trace_depth=depth, execution_mode=execution_mode, stages=stages)


def write_pipeline(shaders, directory, depth, execution_mode, native_timing, object_link=None,
                   machine_frames=None):
    # Each string is materialized once after all cross-stage lowering passes.
    sources = [(Path(s.filePath), "".join(line.fullLine for line in s.lines)) for s in shaders]
    if not native_timing and os.environ.get("VULKAN_SIM_RT_COMPILER") != "nvk":
        for path, text in sources:
            path.write_bytes(text.encode())
        return
    program = freeze([(path.name, text) for path, text in sources], depth, execution_mode, machine_frames)
    if object_link is not None:
        from rt_stage import sources as nvk_sources, verify_bindings
        verify_bindings(directory, program)
        program['nvk_sources'] = nvk_sources(directory)
        from rt_ptx import RT_SM
        program['target_sm'] = RT_SM
    native = Path(directory).with_name(Path(directory).name + ".native")
    if native_timing:
        native.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=native if native_timing else directory) as tmp:
        staging = Path(tmp)
        data = json.dumps(program, separators=(",", ":"), ensure_ascii=True).encode()
        lowering = staging / "lowering.rtir"
        lowering.write_bytes(data)
        compiler = Path(os.environ["GPGPUSIM_ROOT"]) / "src/gpgpu-sim/compile_rt_nak.py"
        options = [] if native_timing else ["--functional-only"]
        if object_link is not None:
            import sys
            sys.path.insert(0, str(compiler.parent))
            from compile_rt_nak import compile_program
            compile_program(lowering, staging, not native_timing, object_link=object_link)
        else:
            subprocess.run(["python3", "-B", compiler, *options, lowering, staging], check=True)
        if not native_timing:
            for path, _ in sources:
                os.replace(staging / path.name, path)
            return
        # Invalidate the previous generation before publishing any new member.
        # Pipeline registration consumes the bundle only after this call returns.
        bundle = native / "pipeline.nak"
        if bundle.exists():
            bundle.unlink()
        for path, _ in sources:
            os.replace(staging / path.name, path)
            listing = path.with_suffix(".nak").name
            os.replace(staging / listing, native / listing)
        os.replace(staging / "pipeline.rtir", native / "pipeline.rtir")
        os.replace(staging / "pipeline.nak", bundle)
