// Pipeline-local copies of the selected operations. The ABI linker receives
// register and control relocations, never another shader selection request.
use super::ir::*;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
type Key = (usize, usize, usize);
type Cache = HashMap<Key, Op>;
fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

macro_rules! clone_ops {
    ($op:expr; $($name:ident),+) => { match $op {
        $(Op::$name(v) => Some(Op::$name(v.clone())),)+
        _ => None,
    }};
}
fn copy_op(op: &Op) -> Option<Op> {
    clone_ops!(op; FAdd, FMul, FFma, FMnMx, FSet, FSetP, MuFu, IAdd3,
              IAdd3X, IMad, IMad64, ISetP, Lea, LeaX, Lop3, PLop3, Shf, I2F, F2I,
              Vote, R2UR, Mov,
              Prmt, Sel, Ld, St, Atom, BClear, BSSy, BSync, Nop, Bra, Exit)
}

pub fn retain(shader: &Shader<'_>) -> bool {
    let Ok(stage) = std::env::var("VSIM_NVK_SESSION_STAGE") else {
        return true;
    };
    let part = std::env::var("VSIM_NVK_EXPORT").unwrap();
    let owner = stage.parse().unwrap();
    let part = part.strip_prefix("part-").unwrap().parse().unwrap();
    let mut objects = cache().lock().unwrap();
    for (pc, ins) in shader
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instrs.iter())
        .enumerate()
    {
        if !matches!(ins.op, Op::SimEvent(_)) {
            let Some(op) = copy_op(&ins.op) else {
                eprintln!("NVK_SIM_UNSUPPORTED stage={owner} part={part} pc={pc} \
                           reason=unsupported_nak_object instruction={}", ins.op);
                return false;
            };
            assert!(objects.insert((owner, part, pc), op).is_none());
        }
    }
    true
}

pub fn get(key: Key) -> Op {
    copy_op(&cache().lock().unwrap()[&key]).expect("previously retained NAK operation")
}

pub struct LinkObjects {
    pub ports: HashMap<(usize, String), usize>,
    objects: HashMap<usize, Op>,
    targets: HashMap<(usize, usize, Label), Label>,
}

impl LinkObjects {
    pub fn new(ports: HashMap<(usize, String), usize>) -> Self {
        Self {
            ports,
            objects: HashMap::new(),
            targets: HashMap::new(),
        }
    }
    pub fn import(
        &mut self,
        b: &mut SSAInstrBuilder,
        regs: &[SSARef],
        id: usize,
        key: Key,
        frame: i32,
        labels: &mut LabelAllocator,
    ) {
        let mut op = get(key);
        let values = |r: &RegRef| -> SSARef {
            let words: Vec<_> = r
                .idx_range()
                .map(|idx| {
                    let name = format!("{}{idx}", r.file().fmt_prefix());
                    let value = regs[self.ports[&(key.1, name)]][0];
                    assert_eq!(value.file(), r.file());
                    value
                })
                .collect();
            SSARef::new(&words)
        };
        let target = |l: &mut Label| {
            *l = *self
                .targets
                .entry((key.0, key.1, *l))
                .or_insert_with(|| labels.alloc());
        };
        match &mut op {
            Op::Ld(v) if v.access.space == MemSpace::Local => v.offset += frame,
            Op::St(v) if v.access.space == MemSpace::Local => v.offset += frame,
            Op::BSSy(v) => {
                let mut t = target;
                t(&mut v.target);
            }
            Op::Nop(v) => {
                if let Some(l) = &mut v.label {
                    let mut t = target;
                    t(l);
                }
            }
            Op::Bra(_) | Op::Exit(_) => panic!("missing shader control relocation"),
            _ => assert_eq!(frame, 0),
        }
        let inputs = op
            .srcs_as_slice()
            .iter()
            .filter_map(|s| s.src_ref.as_reg())
            .map(|r| Src::from(values(r)))
            .collect();
        let outputs = op
            .dsts_as_slice()
            .iter()
            .filter_map(|d| d.as_reg())
            .map(|r| Dst::from(values(r)))
            .collect();
        // Keep native identity through ABI SSA optimization. Restore this exact
        // operation before allocation so tuple constraints and scheduling use
        // its actual operand types, latencies and register-file restrictions.
        let name = if matches!(op, Op::R2UR(_)) { "object_r2ur" } else { "object" };
        let ins = b.push_op(OpSimEvent {
            kind: SimEventKind::RtAbi(name.into()),
            inputs,
            outputs,
        });
        ins.vsim_site = Some(id);
        assert!(self.objects.insert(id, op).is_none());
    }
    pub fn materialize(&mut self, shader: &mut Shader<'_>) {
        for fun in &mut shader.functions {
            for block in &mut fun.blocks {
                for i in &mut block.instrs {
                    let Some(id) = i.vsim_site else {
                        continue;
                    };
                    let Op::SimEvent(v) = &i.op else {
                        continue;
                    };
                    let mut op = self.objects.remove(&id).expect("missing NVK object");
                    let mut inputs = v.inputs.iter();
                    let mut outputs = v.outputs.iter();
                    for s in op.srcs_as_mut_slice() {
                        if s.src_ref.as_reg().is_some() {
                            let x = inputs.next().unwrap();
                            assert!(x.src_mod.is_none() && x.src_swizzle.is_none());
                            s.src_ref = x.src_ref.clone();
                        }
                    }
                    for d in op.dsts_as_mut_slice() {
                        if d.as_reg().is_some() {
                            *d = outputs.next().unwrap().clone();
                        }
                    }
                    assert!(inputs.next().is_none() && outputs.next().is_none());
                    i.op = op;
                    i.vsim_effect = true;
                }
            }
        }
        // Unreachable source blocks may disappear during CFG construction.
    }
}
