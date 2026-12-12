// Lower the machine call ABI on the linked NAK CFG before SSA repair. The
// retained shader objects and ABI glue use the same virtual register ports.
// Values allocated inside a single site never cross an external CALL.
use std::collections::{BTreeSet, HashSet, VecDeque};

#[derive(Default)]
struct Access {
    reads: HashSet<SSAValue>,
    kills: HashSet<SSAValue>,
}

struct CallFrames {
    owner: HashMap<SSAValue, usize>,
    access: Vec<Access>,
}

impl CallFrames {
    fn new(regs: &[SSARef], blocks: usize) -> Self {
        Self {
            owner: regs
                .iter()
                .enumerate()
                .flat_map(|(index, reg)| reg.iter().map(move |word| (*word, index)))
                .collect(),
            access: (0..blocks).map(|_| Access::default()).collect(),
        }
    }

    fn observe(&mut self, block: usize, instructions: &[Box<Instr>]) {
        let a = &mut self.access[block];
        for ins in instructions {
            ins.for_each_ssa_use(|word| {
                if self.owner.contains_key(word) && !a.kills.contains(word) {
                    a.reads.insert(*word);
                }
            });
            if ins.pred.is_true() {
                ins.for_each_ssa_def(|word| {
                    if self.owner.contains_key(word) {
                        a.kills.insert(*word);
                    }
                });
            }
        }
    }

    fn emit(&self, f: &Input, edges: &[[Option<usize>; 2]], out: &mut String) {
        assert_eq!(f.names.len(), f.types.len());
        let mut predecessors = vec![Vec::new(); edges.len()];
        for (i, successors) in edges.iter().enumerate() {
            for dst in successors.iter().flatten() {
                predecessors[*dst].push(i);
            }
        }
        let mut live = vec![HashSet::new(); edges.len()];
        let mut work: VecDeque<_> = (0..edges.len()).rev().collect();
        let mut queued = vec![true; edges.len()];
        while let Some(i) = work.pop_front() {
            queued[i] = false;
            let a = &self.access[i];
            let mut next = a.reads.clone();
            for dst in edges[i].iter().flatten() {
                next.extend(live[*dst].difference(&a.kills).copied());
            }
            if next != live[i] {
                live[i] = next;
                for &pred in &predecessors[i] {
                    if !queued[pred] {
                        work.push_back(pred);
                        queued[pred] = true;
                    }
                }
            }
        }
        writeln!(out, "F {}", f.name).unwrap();
        let mut area = 0;
        let mut predicate_temp = false;
        for (pc, site) in f.sites.iter().enumerate() {
            if site.op != "call.uni" {
                continue;
            }
            // NIR puts a direct unconditional CALL inside each chosen target block.
            assert_eq!(site.guard, "-", "unlowered conditional CALL");
            let saved: BTreeSet<_> = edges[pc + 1]
                .iter()
                .flatten()
                .flat_map(|succ| live[*succ].iter())
                .map(|v| self.owner[v])
                .collect();
            let mut offset: usize = 0;
            for r in saved {
                let (reg, ty) = &f.names[r];
                let pred = ty == "pred";
                let bytes = if pred {
                    4
                } else {
                    ty[1..].parse::<usize>().unwrap() / 8
                };
                offset = offset.next_multiple_of(bytes);
                let addr = format!("[__rt_call_save_area+{offset}]");
                if pred {
                    predicate_temp = true;
                    writeln!(out, "B {pc} selp.u32 %__rt_call_save_pred, 1, 0, {reg};").unwrap();
                    writeln!(out, "B {pc} st.local.u32 {addr}, %__rt_call_save_pred;").unwrap();
                    writeln!(out, "A {pc} ld.local.u32 %__rt_call_save_pred, {addr};").unwrap();
                    writeln!(out, "A {pc} setp.ne.u32 {reg}, %__rt_call_save_pred, 0;").unwrap();
                } else {
                    writeln!(out, "B {pc} st.local.{ty} {addr}, {reg};").unwrap();
                    writeln!(out, "A {pc} ld.local.{ty} {reg}, {addr};").unwrap();
                }
                offset += bytes;
            }
            area = area.max(offset.next_multiple_of(8));
        }
        let mut locals = f.locals.clone();
        if area > 0 {
            writeln!(out, "D .local .align 8 .b8 __rt_call_save_area[{area}];").unwrap();
            locals.insert(0, ("__rt_call_save_area".into(), area));
        }
        if predicate_temp {
            writeln!(out, "D .reg .u32 %__rt_call_save_pred;").unwrap();
        }
        // CUDA-Sim Local symbols use full object alignment for a small power
        // of two, and 128 otherwise. CALL advances by the full activation.
        let mut total: usize = 0;
        for (name, bytes) in locals {
            assert!(bytes > 0);
            let align = if bytes < 128 && bytes.is_power_of_two() {
                bytes
            } else {
                128
            };
            total = total.next_multiple_of(align);
            writeln!(out, "H {name} {total} {bytes}").unwrap();
            total += bytes;
        }
        writeln!(out, "J {total}").unwrap();
    }
}
