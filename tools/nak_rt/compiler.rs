// Simulator frontend for the separately built Mesa NAK 25.2.8 library.
use crate::ir::*;
use crate::sm70::ShaderModel70;

// Mesa uses ShaderModel70 for all SM70+ targets, including Blackwell.
pub(crate) const RT_SM: u8 = 120;
use compiler::cfg::CFGBuilder;
use rustc_hash::FxBuildHasher;
use std::collections::HashMap;
use std::{
    ffi::{c_char, CStr},
    fmt::Write,
    fs,
};

struct Site {
    id: usize,
    op: String,
    guard: String,
    args: Vec<String>,
}
#[derive(Default)]
struct Input {
    name: String,
    types: String,
    ports: HashMap<(usize, String), usize>,
    args: Vec<usize>,
    sites: Vec<Site>,
    names: Vec<(String, String)>,
    locals: Vec<(String, usize)>,
}
include!("vsim_call_frames.rs");
fn var(s: &str) -> usize {
    s.strip_prefix('v').unwrap().parse().unwrap()
}
fn label(s: &str) -> usize {
    s.strip_prefix('L').unwrap().parse().unwrap()
}
fn cbuf(offset: u16) -> Src {
    CBufRef {
        buf: CBuf::Binding(0),
        offset,
    }
    .into()
}

// All operands of a multi-word operation are single-word SSA components until
// the NAK legalizer and allocator choose physical register pairs.
fn words(b: &mut SSAInstrBuilder, regs: &[SSARef], s: &str, count: usize) -> Vec<Src> {
    if s.starts_with('v') && !s.contains(',') {
        let reg = &regs[var(s)];
        return (0..count)
            .map(|i| reg.get(i).map_or(Src::ZERO, |v| (*v).into()))
            .collect();
    }
    if s.contains(',') {
        let v: Vec<_> = s.split(',').flat_map(|p| words(b, regs, p, 1)).collect();
        assert_eq!(v.len(), count);
        return v;
    }
    if let Some(val) = s.strip_prefix('i') {
        let imm: u64 = val.parse().unwrap();
        return (0..count)
            .map(|i| ((imm >> (i * 32)) as u32).into())
            .collect();
    }
    if let Some(val) = s.strip_prefix("frame:") {
        let byte: u32 = val.parse().unwrap();
        let mut w: Vec<Src> = vec![byte.into()];
        w.resize(count, Src::ZERO);
        return w;
    }
    let src = match s {
        "tid.x" | "ctaid.x" | "ctaid.y" | "ctaid.z" => {
            let idx = match s {
                "tid.x" => 0x21,
                "ctaid.x" => 0x25,
                "ctaid.y" => 0x26,
                _ => 0x27,
            };
            let dst = b.alloc_ssa(RegFile::GPR);
            b.push_op(OpS2R {
                dst: dst.into(),
                idx,
            });
            dst.into()
        }
        "nctaid.x" => cbuf(0x10),
        "nctaid.y" => cbuf(0x14),
        _ => panic!("unsupported value {s}"),
    };
    assert_eq!(count, 1);
    vec![src]
}
fn tuple(b: &mut SSAInstrBuilder, words: &[Src]) -> SSARef {
    let v: Vec<_> = words.iter().map(|x| b.copy(x.clone())).collect();
    SSARef::new(&v)
}
fn assign(b: &mut SSAInstrBuilder, dst: &[SSAValue], vals: &[Src], guard: &str, regs: &[SSARef]) {
    assert_eq!(dst.len(), vals.len());
    for (d, s) in dst.iter().zip(vals) {
        let value = if guard == "-" {
            s.clone()
        } else {
            let p: Src = regs[var(guard.trim_start_matches('!'))][0].into();
            b.sel(
                if guard.starts_with('!') { p.bnot() } else { p },
                s.clone(),
                (*d).into(),
            )
            .into()
        };
        b.copy_to((*d).into(), value);
    }
}
fn pred(guard: &str, regs: &[SSARef]) -> Pred {
    if guard == "-" {
        return true.into();
    }
    let p: Pred = regs[var(guard.trim_start_matches('!'))][0].into();
    if guard.starts_with('!') {
        p.bnot()
    } else {
        p
    }
}
fn real_dsts(regs: &[SSARef], s: &str) -> Vec<SSAValue> {
    s.split(',')
        .flat_map(|r| regs[var(r)].iter().copied())
        .collect()
}
fn event(b: &mut SSAInstrBuilder, name: &str, inputs: Vec<Src>, dst: &[SSAValue], p: Pred) {
    // The compiler must see dependencies even when a simulator service owns
    // the values. Materializing input words makes their register file explicit.
    let inputs = inputs.into_iter().map(|s| b.copy(s).into()).collect();
    b.predicate(p).push_op(OpSimEvent {
        kind: SimEventKind::parse(name),
        inputs,
        outputs: dst.iter().map(|d| (*d).into()).collect(),
    });
}
fn lower(b: &mut SSAInstrBuilder, regs: &[SSARef], s: &Site, labels: &[Label]) {
    let op = s.op.as_str();
    let a = &s.args;
    let g = pred(&s.guard, regs);
    let mut sp = op.split('.');
    let head = sp.next().unwrap();
    let tp = op.rsplit('.').next().unwrap();
    let n = if tp.ends_with("64") { 2 } else { 1 };
    match head {
        "bra" => {
            b.predicate(g).push_op(OpBra {
                target: labels[label(&a[0])],
            });
            return;
        }
        "exit" => {
            b.predicate(g).push_op(OpExit {});
            return;
        }
        "ret" | "trap" => {
            event(b, head, vec![], &[], g);
            return;
        }
        "call" => {
            let args: Vec<_> = a[1..]
                .iter()
                .filter(|s| s.as_str() != "-")
                .flat_map(|x| words(b, regs, x, 2))
                .collect();
            event(b, "call", args, &[], g);
            return;
        }
        "membar" => {
            b.predicate(g).push_op(OpMemBar {
                scope: match tp {
                    "gl" => MemScope::GPU,
                    "cta" => MemScope::CTA,
                    _ => panic!("unsupported fence {op}"),
                },
            });
            return;
        }
        "rt_traverse" | "rt_release" | "image_deref_load" | "image_deref_store" | "txl" => {
            let writes = match head {
                "rt_traverse" => 0..1,
                "image_deref_load" => 1..5,
                "txl" => 2..6,
                _ => 0..0,
            };
            let mut ins = Vec::new();
            let mut dst = Vec::new();
            for (i, name) in a.iter().enumerate() {
                if writes.contains(&i) {
                    dst.extend(real_dsts(regs, name));
                } else {
                    let k = if name.starts_with('v') {
                        regs[var(name)].len()
                    } else {
                        1
                    };
                    ins.extend(words(b, regs, name, k));
                }
            }
            event(b, head, ins, &dst, g);
            return;
        }
        "ld" | "st" => {
            let read = head == "ld";
            let address = &a[if read { 1 } else { 0 }];
            let data = &a[if read { 0 } else { 1 }];
            let (base, off) = address.split_once('~').unwrap();
            let mut offset: i32 = off.parse().unwrap();
            let count = if op.contains(".v4.") { 4 } else { n };
            if op.contains(".param.") {
                let param: u16 = base.strip_prefix("param:").unwrap().parse().unwrap();
                let w: Vec<Src> = (0..count)
                    .map(|i| cbuf(0x100 + 8 * param + 4 * i as u16 + offset as u16))
                    .collect();
                assign(b, &real_dsts(regs, data), &w, &s.guard, regs);
                return;
            }
            let local = op.contains(".local.");
            let generic = !local && !op.contains(".global.");
            let aw = if local { 1 } else { 2 };
            let addr = if let Some(byte) = base.strip_prefix("frame:") {
                assert!(local);
                offset += byte.parse::<i32>().unwrap();
                Src::ZERO
            } else {
                let v = words(b, regs, base, aw);
                tuple(b, &v).into()
            };
            let dst = if read { real_dsts(regs, data) } else { vec![] };
            let w = if read {
                vec![]
            } else {
                words(b, regs, data, count)
            };
            if generic {
                let mut inputs = words(b, regs, base, aw);
                inputs.push((offset as u32).into());
                inputs.extend(w);
                event(
                    b,
                    if read { "ld.generic" } else { "st.generic" },
                    inputs,
                    &dst,
                    g,
                );
            } else {
                let access = MemAccess {
                    mem_type: MemType::from_size(
                        if tp.ends_with('8') {
                            1
                        } else {
                            (count * 4) as u8
                        },
                        tp.starts_with('s'),
                    ),
                    space: if local {
                        MemSpace::Local
                    } else {
                        MemSpace::Global(MemAddrType::A64)
                    },
                    order: if local {
                        MemOrder::Weak
                    } else {
                        MemOrder::Strong(MemScope::GPU)
                    },
                    eviction_priority: MemEvictionPriority::Normal,
                };
                if read {
                    let val = b.alloc_ssa_vec(RegFile::GPR, count as u8);
                    b.predicate(g).push_op(OpLd {
                        dst: val.clone().into(),
                        addr,
                        offset,
                        access,
                    });
                    let v: Vec<_> = val.iter().map(|x| (*x).into()).collect();
                    assign(b, &dst, &v, &s.guard, regs);
                } else {
                    let data = tuple(b, &w).into();
                    b.predicate(g).push_op(OpSt {
                        addr,
                        data,
                        offset,
                        access,
                    });
                }
            }
            return;
        }
        _ => (),
    }
    let dst = real_dsts(regs, &a[0]);
    let count = dst.len();
    let get = |b: &mut SSAInstrBuilder, i: usize, k: usize| words(b, regs, &a[i], k);
    macro_rules! word {
        ($i:expr) => {
            get(b, $i, 1)[0].clone()
        };
    }
    macro_rules! pair {
        ($i:expr) => {{
            let v = get(b, $i, 2);
            tuple(b, &v)
        }};
    }
    use compiler::bindings as nir;
    let scalar_nir = match op {
        "fma.rn.f32" | "fma.rn.ftz.f32" | "fma.rz.f32" | "fma.rz.ftz.f32" => Some(nir::nir_op_ffma),
        "add.f32" => Some(nir::nir_op_fadd),
        "mul.f32" => Some(nir::nir_op_fmul),
        "min.f32" => Some(nir::nir_op_fmin),
        "max.f32" => Some(nir::nir_op_fmax),
        "cvt.rn.f32.u32" => Some(nir::nir_op_u2f32),
        "add.u32" | "add.s32" => Some(nir::nir_op_iadd),
        "mul.lo.s32" => Some(nir::nir_op_imul),
        "and.b32" => Some(nir::nir_op_iand),
        "or.b32" => Some(nir::nir_op_ior),
        "xor.b32" => Some(nir::nir_op_ixor),
        "shl.b32" => Some(nir::nir_op_ishl),
        "shr.u32" => Some(nir::nir_op_ushr),
        _ => None,
    };
    if let Some(nir_op) = scalar_nir {
        let src: Vec<_> = (1..a.len()).map(|i| get(b, i, 1)[0].clone()).collect();
        let result = crate::from_nir::vsim_select_alu(
            b,
            nir_op,
            &src,
            op.contains(".ftz."),
            op.contains(".rz."),
        );
        assign(b, &dst, &[result], &s.guard, regs);
        return;
    }
    let result: Vec<Src> = match head {
        "mov" if tp == "u16" => {
            let x = word!(1);
            vec![b.lop2(LogicOp2::And, x, 0xffffu32.into()).into()]
        }
        "mov" => get(b, 1, count),
        "cvta" => {
            let v = get(b, 1, 1);
            let d = b.alloc_ssa_vec(RegFile::GPR, 2);
            event(b, "local_ptr", v, &d, true.into());
            d.iter().map(|x| (*x).into()).collect()
        }
        "cvt" => get(b, 1, count),
        "add" | "sub" if tp == "f32" => {
            let x = word!(1);
            let y = word!(2);
            vec![b.fadd(x, if head == "sub" { y.fneg() } else { y }).into()]
        }
        "add" | "sub" if n == 1 => {
            let x = word!(1);
            let y = word!(2);
            vec![b
                .iadd(x, if head == "sub" { y.ineg() } else { y }, 0.into())
                .into()]
        }
        "add" if n == 2 => {
            let x = pair!(1);
            let y = pair!(2);
            b.iadd64(x.into(), y.into(), 0.into())
                .iter()
                .map(|x| (*x).into())
                .collect()
        }
        "mul" | "mad" if count == 1 => {
            let x = word!(1);
            let y = word!(2);
            let m = b.imul(x, y);
            if head == "mad" {
                let z = word!(3);
                vec![b.iadd(m.into(), z, 0.into()).into()]
            } else {
                vec![m.into()]
            }
        }
        "mul" | "mad" => {
            let x = pair!(1);
            let y = pair!(2);
            let mut m = b.imul_2x32_64(x[0].into(), y[0].into(), false);
            if n == 2 {
                let h0 = b.imul(x[0].into(), y[1].into());
                let h1 = b.imul(x[1].into(), y[0].into());
                let hi = b.iadd(h0.into(), h1.into(), m[1].into());
                m = SSARef::from([m[0], hi]);
            }
            if head == "mad" {
                let z = pair!(3);
                m = b.iadd64(m.into(), z.into(), 0.into());
            }
            m.iter().map(|v| (*v).into()).collect()
        }
        "and" | "or" | "xor" => {
            let x = get(b, 1, n);
            let y = get(b, 2, n);
            let logic = match head {
                "and" => LogicOp2::And,
                "or" => LogicOp2::Or,
                _ => LogicOp2::Xor,
            };
            x.into_iter()
                .zip(y)
                .map(|(x, y)| b.lop2(logic, x, y).into())
                .collect()
        }
        "not" => {
            let x = word!(1);
            vec![b.lop2(LogicOp2::Xor, x, true.into()).into()]
        }
        "neg" | "abs" => {
            let x = word!(1);
            let (op, mask) = if head == "abs" {
                (LogicOp2::And, 0x7fffffffu32)
            } else {
                (LogicOp2::Xor, 0x80000000u32)
            };
            vec![b.lop2(op, x, mask.into()).into()]
        }
        "rcp" | "rsqrt" | "sqrt" | "lg2" | "ex2" => {
            let x = word!(1);
            let f = match head {
                "rcp" => MuFuOp::Rcp,
                "rsqrt" => MuFuOp::Rsq,
                "sqrt" => MuFuOp::Sqrt,
                "lg2" => MuFuOp::Log2,
                _ => MuFuOp::Exp2,
            };
            vec![b.mufu(f, x).into()]
        }
        "div" if op == "div.rn.f32" && a[1] == "i1065353216" => {
            let x = word!(2);
            vec![reciprocal_rn(b, x).into()]
        }
        "shl" | "shr" => {
            let y = word!(2);
            if n == 1 {
                let x = word!(1);
                vec![if head == "shl" {
                    b.shl(x, y)
                } else {
                    b.shr(x, y, false)
                }
                .into()]
            } else {
                let x = pair!(1);
                let v = if head == "shl" {
                    b.shl64(x.into(), y)
                } else {
                    b.shr64(x.into(), y, false)
                };
                v.iter().map(|v| (*v).into()).collect()
            }
        }
        "selp" => {
            let x = word!(1);
            let y = word!(2);
            let c = word!(3);
            vec![b.sel(c, x, y).into()]
        }
        "setp" => {
            let cmp = op.split('.').nth(1).unwrap();
            let p = if tp == "f32" {
                let x = word!(1);
                let y = word!(2);
                let c = match cmp {
                    "eq" => FloatCmpOp::OrdEq,
                    "ne" => FloatCmpOp::OrdNe,
                    "lt" => FloatCmpOp::OrdLt,
                    "le" => FloatCmpOp::OrdLe,
                    "gt" => FloatCmpOp::OrdGt,
                    "ge" => FloatCmpOp::OrdGe,
                    _ => panic!("bad compare"),
                };
                b.fsetp(c, x, y)
            } else {
                let t = if tp.starts_with('s') {
                    IntCmpType::I32
                } else {
                    IntCmpType::U32
                };
                let c = match cmp {
                    "eq" => IntCmpOp::Eq,
                    "ne" => IntCmpOp::Ne,
                    "lt" => IntCmpOp::Lt,
                    "le" => IntCmpOp::Le,
                    "gt" => IntCmpOp::Gt,
                    "ge" => IntCmpOp::Ge,
                    _ => panic!("bad compare"),
                };
                if n == 1 {
                    let x = word!(1);
                    let y = word!(2);
                    b.isetp(t, c, x, y)
                } else {
                    let x = pair!(1);
                    let y = pair!(2);
                    b.isetp64(t, c, x.into(), y.into())[0]
                }
            };
            vec![p.into()]
        }
        "vote" | "activemask" => {
            let ballot = head == "activemask" || op.contains("ballot");
            let cond = if head == "activemask" {
                true.into()
            } else {
                word!(1)
            };
            let v = b.alloc_ssa(if ballot { RegFile::GPR } else { RegFile::Pred });
            b.push_op(OpVote {
                op: VoteOp::Any,
                ballot: if ballot { v.into() } else { Dst::None },
                vote: if !ballot { v.into() } else { Dst::None },
                pred: cond,
            });
            vec![v.into()]
        }
        _ => panic!("unsupported arithmetic {op}"),
    };
    assign(b, &dst, &result, &s.guard, regs);
}

// Round 1/x using the integer significand and exact remainder. This also
// handles subnormals, where MUFU.RCP alone does not implement div.rn.f32.
fn reciprocal_rn(b: &mut SSAInstrBuilder, x: Src) -> SSAValue {
    let sign = b.lop2(LogicOp2::And, x.clone(), 0x80000000u32.into());
    let abs = b.lop2(LogicOp2::And, x, 0x7fffffffu32.into());
    let exp = b.shr(abs.into(), 23.into(), false);
    let frac = b.lop2(LogicOp2::And, abs.into(), 0x7fffffu32.into());
    let norm = b.isetp(IntCmpType::U32, IntCmpOp::Ne, exp.into(), 0.into());
    let clz = b.alloc_ssa(RegFile::GPR);
    b.push_op(OpFlo {
        dst: clz.into(),
        src: frac.into(),
        signed: false,
        return_shift_amount: true,
    });
    let shift = b.iadd(clz.into(), (-8i32 as u32).into(), 0.into());
    let sub_m = b.shl(frac.into(), shift.into());
    let sub_e = b.iadd(1.into(), Src::from(shift).ineg(), 0.into());
    let m = b.lop2(LogicOp2::Or, frac.into(), 0x800000u32.into());
    let m = b.sel(norm.into(), m.into(), sub_m.into());
    let e = b.sel(norm.into(), exp.into(), sub_e.into());
    let mut q: Src = 0.into();
    let mut r: Src = 0x800000u32.into();
    for _ in 0..25 {
        let ge = b.isetp(IntCmpType::U32, IntCmpOp::Ge, r.clone(), m.into());
        let sub = b.iadd(r.clone(), Src::from(m).ineg(), 0.into());
        let rem = b.sel(ge.into(), sub.into(), r);
        r = b.shl(rem.into(), 1.into()).into();
        let bit = b.sel(ge.into(), 1.into(), 0.into());
        q = b.iadd(q.clone(), q, bit.into()).into();
    }
    let sub = b.isetp(IntCmpType::I32, IntCmpOp::Gt, e.into(), 252.into());
    let d = b.iadd(e.into(), (-252i32 as u32).into(), 0.into());
    let d = b.sel(sub.into(), d.into(), 0.into());
    let floor = b.shr(q.clone(), d.into(), false);
    let restored = b.shl(floor.into(), d.into());
    let lost = b.iadd(q, Src::from(restored).ineg(), 0.into());
    // d is 0, 1 or 2 for finite representable results. For subnormal
    // outputs compare the discarded q bits, using r only to break a tie.
    let unit = b.shl(1.into(), d.into());
    let twice = b.shl(lost.into(), 1.into());
    let equal = b.isetp(IntCmpType::U32, IntCmpOp::Eq, twice.into(), unit.into());
    let greater = b.isetp(IntCmpType::U32, IntCmpOp::Gt, twice.into(), unit.into());
    let odd = b.lop2(LogicOp2::And, floor.into(), 1.into());
    let odd = b.isetp(IntCmpType::U32, IntCmpOp::Ne, odd.into(), 0.into());
    let nz = b.isetp(IntCmpType::U32, IntCmpOp::Ne, r.clone(), 0.into());
    let sticky = b.lop2(LogicOp2::Or, nz.into(), odd.into());
    let tie = b.lop2(LogicOp2::And, equal.into(), sticky.into());
    let up_sub = b.lop2(LogicOp2::Or, greater.into(), tie.into());
    let gt = b.isetp(IntCmpType::U32, IntCmpOp::Gt, r.clone(), m.into());
    let eq = b.isetp(IntCmpType::U32, IntCmpOp::Eq, r, m.into());
    let tie = b.lop2(LogicOp2::And, eq.into(), odd.into());
    let up = b.lop2(LogicOp2::Or, gt.into(), tie.into());
    let inc0 = b.sel(up.into(), 1.into(), 0.into());
    let inc1 = b.sel(up_sub.into(), 1.into(), 0.into());
    let inc = b.sel(sub.into(), inc1.into(), inc0.into());
    let bias = b.iadd(252.into(), Src::from(e).ineg(), 0.into());
    let bias = b.shl(bias.into(), 23.into());
    let bias = b.sel(sub.into(), 0.into(), bias.into());
    let mag = b.iadd(bias.into(), floor.into(), inc.into());
    let over = b.isetp(
        IntCmpType::I32,
        IntCmpOp::Lt,
        e.into(),
        (-1i32 as u32).into(),
    );
    let max = b.isetp(
        IntCmpType::U32,
        IntCmpOp::Ge,
        mag.into(),
        0x7f800000u32.into(),
    );
    let over = b.lop2(LogicOp2::Or, over.into(), max.into());
    let mag = b.sel(over.into(), 0x7f800000u32.into(), mag.into());
    let zero = b.isetp(IntCmpType::U32, IntCmpOp::Eq, abs.into(), 0.into());
    let mag = b.sel(zero.into(), 0x7f800000u32.into(), mag.into());
    let inf = b.isetp(
        IntCmpType::U32,
        IntCmpOp::Eq,
        abs.into(),
        0x7f800000u32.into(),
    );
    let mag = b.sel(inf.into(), 0.into(), mag.into());
    let nan = b.isetp(
        IntCmpType::U32,
        IntCmpOp::Gt,
        abs.into(),
        0x7f800000u32.into(),
    );
    let quiet = b.lop2(LogicOp2::Or, abs.into(), 0x00400000u32.into());
    let mag = b.sel(nan.into(), quiet.into(), mag.into());
    b.lop2(LogicOp2::Or, mag.into(), sign.into())
}

fn physical<'a>(regs: impl Iterator<Item = &'a RegRef>) -> String {
    let mut v = Vec::new();
    for r in regs {
        for i in r.idx_range() {
            let s = format!("{}{}", r.file().fmt_prefix(), i);
            if !v.contains(&s) {
                v.push(s)
            }
        }
    }
    if v.is_empty() {
        "-".into()
    } else {
        v.join(",")
    }
}
fn compile(f: Input, out: &mut String, plan_frames: bool) {
    let sm = ShaderModel70::new(RT_SM);
    let mut alloc = SSAValueAllocator::new();
    let regs: Vec<_> = f
        .types
        .chars()
        .map(|t| {
            alloc.alloc_vec(
                match t {
                    'p' => RegFile::Pred,
                    'q' => RegFile::UPred,
                    'u' => RegFile::UGPR,
                    'b' => RegFile::Bar,
                    'w' | 'd' => RegFile::GPR,
                    _ => panic!("bad register type"),
                },
                if t == 'd' { 2 } else { 1 },
            )
        })
        .collect();
    let mut objects = crate::vsim_native_object::LinkObjects::new(f.ports.clone());
    let n = f.sites.len();
    let mut la = LabelAllocator::new();
    let mut labels: Vec<Label> = (0..=n).map(|_| la.alloc()).collect();
    let mut edges: Vec<[Option<usize>; 2]> = vec![[None, None]; n + 1];
    edges[0][0] = Some(1);
    for (i, s) in f.sites.iter().enumerate() {
        let op = s.op.split('.').next().unwrap();
        if matches!(op, "bra" | "object_bra" | "resume") {
            edges[i + 1][1] = Some(label(s.args.last().unwrap()) + 1);
        }
        if i + 1 < n
            && (s.guard != "-" || !matches!(op, "bra" | "object_bra" | "resume" | "ret" | "exit" | "trap"))
        {
            edges[i + 1][0] = Some(i + 2);
        }
    }
    // Split critical edges before SSA repair. Keep the copy blocks as real
    // control-flow nodes in the exported graph, including on taken edges.
    let mut pred_count = vec![0; n + 1];
    for e in &edges {
        for d in e.iter().flatten() {
            pred_count[*d] += 1;
        }
    }
    for i in 1..=n {
        if edges[i].iter().all(Option::is_some) {
            for arm in 0..2 {
                let dst = edges[i][arm].unwrap();
                if pred_count[dst] > 1 {
                    edges[i][arm] = Some(edges.len());
                    edges.push([Some(dst), None]);
                    labels.push(la.alloc());
                }
            }
        }
    }
    let mut cfg = CFGBuilder::<_, _, FxBuildHasher>::new();
    let mut frames = plan_frames.then(|| CallFrames::new(&regs, edges.len()));
    for (i, e) in edges.iter().enumerate() {
        let mut b = SSAInstrBuilder::new(&sm, &mut alloc);
        if i == 0 {
            for (idx, r) in regs.iter().enumerate() {
                if let Some(arg) = f.args.iter().position(|v| *v == idx) {
                    event(&mut b, &format!("call_arg.{arg}"), vec![], r, true.into());
                } else {
                    for v in r.iter() {
                        b.push_op(OpUndef { dst: (*v).into() });
                    }
                }
            }
        } else if i <= n {
            let s = &f.sites[i - 1];
            let key = || {
                (
                    s.args[0].parse().unwrap(),
                    s.args[1].parse().unwrap(),
                    s.args[2].parse().unwrap(),
                )
            };
            if matches!(s.op.as_str(), "bra" | "object_bra" | "resume") {
                if s.op == "resume" {
                    // Mesa compiled this resume part as a separate shader.
                    // Its physical ports have no incoming values. Apply the
                    // same kills to frame planning and SSA repair, on this
                    // edge only (never on a loop back-edge inside the part).
                    // ABI registers and the continuation frame are shared.
                    assert_eq!(s.guard, "-");
                    let part: usize = s.args[0].parse().unwrap();
                    let mut ports: Vec<_> = f.ports.iter()
                        .filter_map(|((p, _), idx)| (*p == part).then_some(*idx))
                        .collect();
                    ports.sort_unstable();
                    for idx in ports {
                        for v in regs[idx].iter() {
                            b.push_op(OpUndef { dst: (*v).into() });
                        }
                    }
                }
                let mut branch = b.predicate(pred(&s.guard, &regs));
                let ins = branch.push_op(OpBra {
                    target: labels[e[1].unwrap()],
                });
                if s.op == "object_bra" {
                    assert!(matches!(
                        crate::vsim_native_object::get(key()),
                        Op::Bra(_) | Op::Exit(_)
                    ));
                    ins.vsim_site = Some(s.id);
                }
            } else if s.op == "object" {
                objects.import(
                    &mut b,
                    &regs,
                    s.id,
                    key(),
                    s.args[3].parse().unwrap(),
                    &mut la,
                );
            } else if s.op == "skip" {
                // The functional exporter may use several PTX scalar operations for one native op.
            } else {
                lower(&mut b, &regs, s, &labels[1..=n]);
            }
        }
        let mut instrs = b.into_vec();
        if let Some(frames) = &mut frames {
            frames.observe(i, &instrs);
        }
        if i > 0 && i <= n {
            for inst in &mut instrs {
                inst.vsim_effect = matches!(inst.op, Op::Ld(_) | Op::Vote(_));
            }
        }
        cfg.add_node(
            i,
            BasicBlock {
                label: labels[i],
                uniform: false,
                instrs,
            },
        );
        for dst in e.iter().flatten() {
            cfg.add_edge(i, *dst);
        }
    }
    if let Some(frames) = frames {
        frames.emit(&f, &edges, out);
        return;
    }
    let mut func = Function {
        ssa_alloc: alloc,
        phi_alloc: PhiAllocator::new(),
        blocks: cfg.as_cfg(),
    };
    func.repair_ssa();
    let info = ShaderInfo {
        max_warps_per_sm: 0,
        num_gprs: 0,
        num_control_barriers: 0,
        num_instrs: 0,
        num_static_cycles: 0,
        num_spills_to_mem: 0,
        num_fills_from_mem: 0,
        num_spills_to_reg: 0,
        num_fills_from_reg: 0,
        slm_size: 0,
        max_crs_depth: 0,
        uses_global_mem: true,
        writes_global_mem: true,
        uses_fp64: false,
        stage: ShaderStageInfo::Compute(ComputeShaderInfo {
            local_size: [32, 1, 1],
            smem_size: 0,
        }),
        io: ShaderIoInfo::None,
    };
    let mut sh = Shader {
        sm: &sm,
        info,
        functions: vec![func],
    };
    crate::api::vsim_run_link_passes(&mut sh, true, Some(&mut objects));
    writeln!(
        out,
        "R {} {} {}",
        f.name,
        sh.info.num_gprs,
        sm.hw_reserved_gprs()
    )
    .unwrap();
    assert_eq!(
        sh.info.num_spills_to_mem, 0,
        "unbound allocator spill in {}",
        f.name
    );
    let by_label: HashMap<_, _> = labels
        .iter()
        .copied()
        .enumerate()
        .map(|(i, l)| (l, i))
        .collect();
    for block in &sh.functions[0].blocks {
        let idx = by_label[&block.label];
        let site = if idx > 0 && idx <= n {
            f.sites[idx - 1].id as isize
        } else {
            -1
        };
        let [fall, taken] = edges[idx].map(|x| x.map_or(-1, |v| v as isize));
        writeln!(out, "G {} {idx} {site} {fall} {taken}", f.name).unwrap();
        for i in &block.instrs {
            let opcode = format!("{}", Fmt(|fmt| i.op.fmt_op(fmt)))
                .split_whitespace()
                .next()
                .unwrap()
                .to_owned();
            if let Some(origin) = i.vsim_site {
                writeln!(out, "O {origin} {opcode}").unwrap();
            }
            let src = physical(
                i.pred
                    .pred_ref
                    .as_reg()
                    .into_iter()
                    .chain(i.srcs().iter().filter_map(|s| s.src_ref.as_reg())),
            );
            let dst = physical(i.dsts().iter().filter_map(|d| d.as_reg()));
            let address = match &i.op {
                Op::Ld(op) => Some((&op.addr, op.offset)),
                Op::Atom(op) => Some((&op.addr, op.addr_offset)),
                Op::St(op) => Some((&op.addr, op.offset)),
                _ => None,
            };
            // SM120 materializes launch constants as explicit word loads.
            // Keep the physical CB0 byte address, even for the low word
            // preceding the scalar binding of a 64-bit PTX parameter.
            let (base, offset) = if let Op::Ldc(op) = &i.op {
                let SrcRef::CBuf(cb) = &op.cb.src_ref else {
                    panic!("expected a bound constant buffer");
                };
                assert!(matches!(cb.buf, CBuf::Binding(0)) && op.offset.is_zero());
                assert_eq!(opcode, "ldc.b32");
                ("cb0", i32::from(cb.offset))
            } else if let Some((a, off)) = address {
                let base = if a.is_zero() {
                    "zero"
                } else {
                    assert!(a.src_ref.as_reg().is_some(), "unexpected memory base");
                    "reg"
                };
                (base, off)
            } else {
                ("-", 0)
            };
            let d = &i.deps;
            writeln!(
                out,
                "I {opcode} {} {} {} {} {} {src} {dst} {base} {offset}\t{i}",
                d.delay,
                d.rd_bar().map_or(-1, i16::from),
                d.wr_bar().map_or(-1, i16::from),
                d.wt_bar_mask,
                u8::from(d.yld)
            )
            .unwrap();
        }
    }
}

fn run(input: &str, output: &str) -> Result<(), Box<dyn std::error::Error>> {
    let header = format!("NVK-RT 2 sm={RT_SM}\n");
    let mut out = header.clone();
    let mut f = Input::default();
    let mut frames = false;
    for line in fs::read_to_string(input)?.lines() {
        let mut w = line.split_whitespace();
        match w.next() {
            Some("CALL_FRAMES") if out == header && f.name.is_empty() => {
                frames = true;
                out = format!("NAK-CALL-FRAMES 2 sm={RT_SM}\n");
            }
            Some("NAME") if frames => f
                .names
                .push((w.next().unwrap().into(), w.next().unwrap().into())),
            Some("LOCAL") if frames => f
                .locals
                .push((w.next().unwrap().into(), w.next().unwrap().parse()?)),
            Some("F") => {
                assert!(f.name.is_empty());
                f.name = w.next().unwrap().into();
            }
            Some("REG") => f.types = w.next().unwrap_or("").into(),
            Some("PORT") => {
                let key = (w.next().unwrap().parse()?, w.next().unwrap().to_owned());
                assert!(f.ports.insert(key, var(w.next().unwrap())).is_none());
            }
            Some("IN") => f.args.push(var(w.next().unwrap())),
            Some("OP") => {
                assert_eq!(w.next().unwrap().parse::<usize>()?, f.sites.len());
                f.sites.push(Site {
                    id: w.next().unwrap().parse()?,
                    op: w.next().unwrap().into(),
                    guard: w.next().unwrap().into(),
                    args: w.map(str::to_owned).collect(),
                });
            }
            Some("END") => {
                compile(std::mem::take(&mut f), &mut out, frames);
            }
            _ => return Err(format!("bad record {line}").into()),
        }
    }
    assert!(f.name.is_empty());
    fs::write(output, out)?;
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn nak_vsim_compile(input: *const c_char, output: *const c_char) -> i32 {
    let input = CStr::from_ptr(input).to_str().unwrap().to_owned();
    let output = CStr::from_ptr(output).to_str().unwrap().to_owned();
    // Mesa's DFS walks the unoptimized graph before redundant sites vanish.
    let work = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || run(&input, &output).map_err(|e| e.to_string()))
        .unwrap();
    match work.join() {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            eprintln!("{e}");
            1
        }
        Err(_) => 1,
    }
}
