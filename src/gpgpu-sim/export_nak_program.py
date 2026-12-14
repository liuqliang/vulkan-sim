"""Bind a forward SM75 post-RA program to the exact PTX function providing its effects."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re


def ptx_body(text, name):
    starts = list(re.finditer(r"\.entry\s+" + re.escape(name) + r"\s*\([^)]*\)\s*\{", text))
    if len(starts) != 1:
        raise ValueError(f"expected one PTX entry {name}")
    text = re.sub(r"//[^\n]*", "", text[starts[0].end():])
    depth = 1
    for end, ch in enumerate(text):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            break
    else:
        raise ValueError("unterminated PTX body")
    statements = []
    for raw in text[:end].replace("{", "").replace("}", "").split(";"):
        statement = "".join(raw.split())
        if not statement or statement.startswith(".reg."):
            continue
        if statement.startswith(".") or ":" in statement:
            raise ValueError(f"unsupported PTX control or directive {raw.strip()}")
        statements.append(statement)
    return statements


def registers(operands):
    out = []
    for match in re.finditer(r"\b([a-zA-Z]+)(\d+)(?:\.\.(\d+))?\b", operands):
        bank, start, end = match.groups()
        if bank == "L" and end is None:
            continue
        first, stop = int(start), int(end) if end else int(start) + 1
        if not 0 <= first < stop <= {"r": 255, "p": 7, "b": 16, "ur": 63, "up": 7}.get(bank, 0):
            raise ValueError(f"unsupported physical register {match[0]}")
        for i in range(first, stop):
            reg = bank + str(i)
            if reg not in out:
                out.append(reg)
    return ",".join(out) or "-"


def validate_reconvergence(code, edges):
    """Only structured BSSY/BSYNC regions can use this post-dominator stack."""
    used = set()
    regions = []
    for pc, (_, join) in sorted(edges.items()):
        if join < 0:
            continue
        if pc < 2 or join + 1 >= len(code):
            raise ValueError("incomplete reconvergence region")
        clear, setup = code[pc-2], code[pc-1]
        sync, marker = code[join], code[join+1]
        bar = setup[3].strip()
        if (not re.fullmatch(r"@!?p[0-6]", code[pc][2]) or not re.fullmatch(r"b\d+", bar)
                or clear[:2] != ("bclear", []) or clear[3].strip() != bar
                or setup[0] != "bssy" or len(setup[1]) != 3 or setup[1][:2] != [bar, "pT"]
                or sync[:2] != ("bsync", [bar, "pT"]) or marker[:2] != ("nop", [setup[1][2]])
                or join in used):
            raise ValueError(f"unsupported reconvergence at native offset {16*pc:#x}")
        for start, end, previous_bar in regions:
            if start < pc < end and (join >= end or bar == previous_bar):
                raise ValueError("crossed or aliased reconvergence regions")
        used.update((pc-2, pc-1, join))
        regions.append((pc, join, bar))
    if used != {i for i, row in enumerate(code) if row[0] in ("bclear", "bssy", "bsync")}:
        raise ValueError("unmatched native reconvergence instruction")


def shadow_expressions(code, successors, mapping):
    """Slice only requested control/address values, back to immutable inputs.

    Dropping a definition at a CFG join when predecessors disagree prevents a
    physical register reused on two paths from receiving the wrong value.
    """
    before = [None] * len(code)
    before[0] = {}
    for pc, (_, _, _, dest, *_) in enumerate(code):
        if before[pc] is None:
            raise ValueError("unreachable native instruction")
        after = dict(before[pc])
        after.update((r, pc) for r in dest.split() if r != "null")
        for nxt in successors[pc]:
            previous = before[nxt]
            before[nxt] = (after.copy() if previous is None else
                           {r: d for r, d in previous.items() if after.get(r) == d})

    @lru_cache(None)
    def value(pc, operand):
        if operand in ("rZ", "pT"):
            return ["1" if operand == "pT" else "0"]
        imm = re.fullmatch(r"\[?(0x[0-9a-f]+|[0-9]+)\]?", operand)
        if imm:
            return [str(int(imm[1], 0))]
        cb = re.fullmatch(r"c\[0x0\]\[(0x[0-9a-f]+)\]", operand)
        if cb:
            off = int(cb[1], 16)
            for start, arg in mapping.get("cbuf_pointer_arguments", {}).items():
                word = off - int(start, 0)
                if word in (0, 4):
                    return [f"arg{arg}.{'hi' if word else 'lo'}"]
            raise ValueError(f"missing kernel argument binding for {operand}")
        if operand not in before[pc]:
            raise ValueError(f"no unique reaching definition of {operand} at {pc*16:#x}")
        definition = before[pc][operand]
        op, args, _, dest, *_ = code[definition]
        def expr(operands, suffix):
            result = [t for a in operands for t in value(definition, a)] + suffix
            if len(result) > 192:
                raise ValueError("native expression exceeds the supported slice size")
            return result
        if op == "s2r" and args == ["sr[0x21]"]:
            return ["tid.x"]
        if op == "mov":
            return expr(args, [])
        if op == "lop3.LUT[0xc0]":
            return expr(args[:2], ["and"])
        if op == "shf.r.w.u32.hi" and args[0] == "rZ":
            return expr(args[1:], ["shr"])
        if op == "shf.l.w.i32" and args[1] == "rZ":
            return expr([args[0], args[2]], ["shl"])
        if op in ("iadd3", "imad", "isetp.lt.u32", "isetp.eq.i32", "prmt", "lea.x.hi"):
            operator = {"iadd3": "add3", "imad": "mad", "isetp.lt.u32": "lt",
                        "isetp.eq.i32": "eq", "prmt": "prmt", "lea.x.hi": "leahi"}[op]
            return expr(args, [operator])
        if op == "lea":
            return expr(args, ["lealo" if operand == dest.split()[0] else "leacarry"])
        raise ValueError(f"unsupported native producer {op} for {operand} at {pc*16:#x}")

    expressions = []
    for off, mode in mapping.get("native_values", {}).items():
        offset = int(off, 0)
        if offset % 16 or not 0 <= offset // 16 < len(code):
            raise ValueError(f"invalid native expression site {off}")
        pc = offset // 16
        op, args, guard, *_ = code[pc]
        if mode == "guard" and op == "bra" and guard:
            tokens = value(pc, guard.lstrip("@!")) + (["invp"] if "!" in guard else [])
        elif mode == "addr" and op.startswith(("ld.global.", "st.global.")):
            pair = re.fullmatch(r"\[r(\d+)\.\.(\d+)(?:\+(0x[0-9a-f]+))?\]", args[0])
            if not pair or int(pair[2]) != int(pair[1]) + 2:
                raise ValueError(f"unsupported native address {args[0]}")
            lo = int(pair[1])
            tokens = value(pc, f"r{lo}") + value(pc, f"r{lo+1}") + ["pair"]
            if pair[3]:
                tokens += [str(int(pair[3], 16)), "add64"]
        else:
            raise ValueError(f"invalid native value role {mode} at {off}")
        expressions.append(" ".join(["X", str(pc), mode, *tokens]))
    return expressions


def export(ir, ptx, mapping):
    digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
    if digest(ir) != mapping["ir_sha256"]:
        raise ValueError("post-RA artifact differs from the reviewed bindings")
    source = ptx_body(ptx, mapping["kernel"])
    if digest("\n".join(source) + "\n") != mapping["ptx_sha256"]:
        raise ValueError("PTX body differs from the reviewed bindings")
    labels, code = {}, []
    for line in ir.splitlines():
        body, _, deps = line.strip().partition("//")
        if body.startswith("block"):
            label = re.match(r"block(?:\.u)? \d+ (L\d+) ", body)[1]
            if label in labels:
                raise ValueError(f"duplicate block {label}")
            labels[label] = len(code)
            continue
        if not body or body.startswith("}"):
            continue
        guard = ""
        if body.startswith("@"):
            guard, body = body.split(None, 1)
        dest, sep, operation = body.partition("=")
        if not sep:
            dest, operation = "", body
        op, *args = operation.split()
        dep = re.fullmatch(r"\s*delay=(\d+)((?:\s+(?:wr:[0-5]|rd:[0-5]|wt=[01]{6}|yld))*)\s*", deps)
        if not dep:
            raise ValueError(f"unsupported schedule {deps}")
        options = dict(t.split(sep) for t in dep[2].split()
                       for sep in (":", "=") if sep in t)
        options["yield"] = int("yld" in dep[2].split())
        code.append((op, args, guard, dest, int(dep[1]), options))
    edges, all_successors = {}, {}
    postdom = {}
    for i in reversed(range(len(code))):
        op, args, guard, *_ = code[i]
        if guard and op != "bra":
            raise ValueError(f"unsupported predicated instruction at {i*16:#x}")
        successors = [] if op == "exit" else [i + 1]
        if op == "bra":
            target = labels[args[0]]
            successors = [target, i + 1] if guard else [target]
        if any(n <= i or n >= len(code) for n in successors):
            raise ValueError(f"unsupported control edge at {i*16:#x}")
        all_successors[i] = successors
        shared = set.intersection(*(postdom[n] for n in successors)) if successors else set()
        postdom[i] = {i} | shared
        if op == "bra":
            if guard and not shared:
                raise ValueError("guarded branch has no common post-dominator")
            edges[i] = (successors[0], min(shared) if guard else -1)

    validate_reconvergence(code, edges)
    rows = [f"NAK-SM75-v1 {mapping['kernel']}", *("P " + s for s in source)]
    sites = {int(key, 0): val for key, val in mapping["sites"].items()}
    for i, (op, args, guard, dest, delay, dep) in enumerate(code):
        binding = sites.pop(16 * i, None)
        source_id = -1
        if binding is not None:
            if guard and not binding.startswith("unless "):
                raise ValueError("guarded BRA requires a binding to the skipped PTX predicate")
            statement = "".join(binding.removeprefix("unless ").split()).rstrip(";")
            if source.count(statement) != 1:
                raise ValueError(f"ambiguous or missing PTX site {binding}")
            source_id = source.index(statement)
        shadow_guard = mapping.get("native_values", {}).get(hex(i*16)) == "guard"
        if shadow_guard:
            if binding is not None or not guard:
                raise ValueError("native guard requires an unbound predicated branch")
            source_id = -2
        if (bool(guard) or op.startswith(("ld.", "st.")) or op == "exit") != (source_id != -1):
            raise ValueError(f"incomplete or extra binding at offset {16*i:#x}")
        target, join = edges.get(i, (-1, -1))
        rows.append(" ".join(map(str, ["I", op, delay, dep.get("rd", -1), dep.get("wr", -1),
                                      int(dep.get("wt", "0"), 2), dep["yield"], source_id, target, join,
                                      registers(" ".join([*args, guard])), registers(dest)])))
    if sites:
        raise ValueError(f"binding outside native program {sites}")
    for i, (op, args, *_) in enumerate(code):
        if op == "ldc.b32":
            offset = re.fullmatch(r"c\[0x0\]\[\+(0x[0-9a-f]+)\]", " ".join(args))
            if not offset:
                raise ValueError(f"unsupported constant load {args}")
            rows.append(f"K {i} {int(offset[1], 16)}")
    rows += shadow_expressions(code, all_successors, mapping)
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ir", "ptx", "map", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(export(args.ir.read_text(), args.ptx.read_text(), json.loads(args.map.read_text())))
