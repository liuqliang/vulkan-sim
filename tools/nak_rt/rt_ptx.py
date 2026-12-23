"""CUDA-Sim shader body and source ranges from allocated SM120 NAK.

Each generated function takes a pointer to its invocation's Local parameter
block. RT service symbols are resolved by the pipeline ABI linker. Nothing
here guesses a dynamic value from a shader name, opcode count or reference run.
"""
import json
from pathlib import Path
import re

RT_SM = 120
PTX_HEADER = ['.version 8.7', f'.target sm_{RT_SM}', '.address_size 64']


def verify_target(root, meta):
    if meta.get('sm') != str(RT_SM):
        raise ValueError(f'expected SM{RT_SM} stage metadata in {root}')
    for i in range(int(meta['parts'])):
        part = root / f'part-{i}'
        if (part / 'sm').read_text().strip() != str(RT_SM):
            raise ValueError(f'expected SM{RT_SM} NAK instructions in {part}')


WORD = re.compile(r'u?r\d+')
PRED = re.compile(r'u?p\d+')
SPAN = re.compile(r'(u?r)(\d+)\.\.(\d+)')
MEM = re.compile(r'\[(rZ|(?:u?r)\d+(?:\.\.\d+)?)([+-]0x[0-9a-f]+)?\]')


def atomic_ptx(op):
    match = re.fullmatch(r'atom\.(add|min|max|and|or|xor|exch|cmpexch)\.([ui]32)'
                         r'\.global\.a64\.strong\.gpu', op)
    if not match:
        raise ValueError(f'unsupported SSBO atomic operation or scope {op}')
    kind, typ = match.groups()
    if typ == 'i32':
        typ = 's32'
    if kind == 'cmpexch':
        kind = 'cas'
    if kind not in ('add', 'min', 'max'):
        typ = 'b32'
    return f'atom.global.{kind}.{typ}'


def words(operand):
    m = SPAN.fullmatch(operand)
    if not m:
        return [operand]
    return [m[1] + str(i) for i in range(int(m[2]), int(m[3]))]


def instruction_lines(directory):
    sites = iter((directory / 'sites').read_text().splitlines())
    for line in (directory / 'scheduled.nak').read_text().splitlines():
        line = line.partition('//')[0].strip()
        if not line or line.startswith('}'):
            continue
        if line.startswith('block'):
            label = re.fullmatch(r'block(?:\.u)? \d+ (L\d+) \[[\d, ]*\] -> \{', line)
            if not label: raise ValueError(f'bad NAK block {line}')
            yield label[1], None
            continue
        predicate = ''
        if line.startswith('@'):
            predicate, line = line.split(None, 1)
        dst, sep, rest = line.partition(' = ')
        tok = (rest if sep else dst).split()
        yield None, (next(sites), predicate, dst.split() if sep else [], tok[0], tok[1:])
    if next(sites, None) is not None: raise ValueError('orphan NAK source site')


class Part:
    def __init__(self, symbol):
        self.symbol = symbol
        self.regs = {}
        self.ops = []
        self.rows = []
        self.imports = {}
        self.labels = {}
        self.temporary = 0

    def var(self, name, kind='b32'):
        if self.regs.setdefault(name, kind) != kind: raise ValueError(f'type conflict for {name}')
        return '%' + name

    def temp(self, kind='b32'):
        self.temporary += 1
        return self.var(f't{self.temporary}', kind)

    def put(self, op, *args):
        self.ops.append(op + (' ' + ', '.join(args) if args else '') + ';')

    def value(self, x):
        if x == 'rZ': return '0'
        if x == 'pT' or x == 'pF':
            reg = self.var('always' if x == 'pT' else 'never', 'pred')
            return reg
        if WORD.fullmatch(x): return self.var(x)
        if PRED.fullmatch(x): return self.var(x, 'pred')
        if re.fullmatch(r'0x[0-9a-f]+|\d+', x): return x
        raise ValueError(f'unsupported register or literal {x}')

    def fp(self, x):
        neg = x.startswith('-')
        if neg: x = x[1:]
        absolute = x.startswith('|') and x.endswith('|')
        if absolute: x = x[1:-1]
        val = self.value(x)
        if val.startswith('0x') or val == '0':
            bits = int(val, 0)
            if absolute: bits &= 0x7fffffff
            if neg: bits ^= 0x80000000
            return f'0f{bits:08x}'
        for mod, enabled in [('abs', absolute), ('neg', neg)]:
            if enabled:
                tmp = self.temp()
                self.put(mod + '.f32', tmp, val)
                val = tmp
        return val

    def condition(self, x):
        if x.startswith('!'):
            tmp = self.temp('pred')
            self.put('not.pred', tmp, self.value(x[1:]))
            return tmp
        return self.value(x)

    def pack(self, low, high):
        wide = self.temp('b64')
        self.put('mov.b64', wide, '{' + low + ', ' + high + '}')
        return wide

    def alu(self, op, dst, args):
        head, *flags = op.split('.')
        if head == 'imad64':
            lo,hi = [self.value(r) for r in words(dst[0])]
            add = words(args[2])
            pair = self.temp('b64')
            self.put('mul.wide.'+('s32' if 's32' in flags else 'u32'),pair,*map(self.value,args[:2]))
            if add != ['rZ']:
                base = self.pack(*map(self.value,add))
                self.put('add.u64',pair,pair,base)
            self.put('cvt.u32.u64',lo,pair)
            self.put('shr.u64',pair,pair,'32')
            self.put('cvt.u32.u64',hi,pair)
            return
        ds = [self.value(d) if d != 'null' else None for d in dst]
        d = ds[0] if ds else None
        if head in ('fadd','ffma','fmul') and flags in ([], ['ftz']):
            name = {'fadd':'add', 'ffma':'fma', 'fmul':'mul'}[head]
            self.put(name + '.rn' + ('.ftz' if flags else '') + '.f32', d, *map(self.fp, args))
        elif op in ('fmul.dnz', 'ffma.dnz'):
            # NIR fmulz/ffmaz: a zero multiplicand suppresses even a NaN
            # or Inf in the other operand. DNZ implies FTZ in NAK.
            a, b, *addend = map(self.fp, args)
            za, zb = self.temp('pred'), self.temp('pred')
            self.put('setp.eq.ftz.f32', za, a, '0f00000000')
            self.put('setp.eq.ftz.f32', zb, b, '0f00000000')
            self.put('or.pred', za, za, zb)
            x, y = self.temp(), self.temp()
            self.put('selp.f32', x, '0f00000000', a, za)
            self.put('selp.f32', y, '0f00000000', b, za)
            self.put(('fma' if addend else 'mul') + '.rn.ftz.f32', d, x, y, *addend)
        elif head == 'fmnmx' and flags in ([], ['ftz']) and args[-1] in ('pT', 'pF'):
            self.put(('min' if args[-1] == 'pT' else 'max') + ('.ftz' if flags else '') + '.f32',
                     d, *map(self.fp, args[:2]))
        elif head == 'isetp' and len(flags) == 3 and flags[-1] == 'ex':
            # SM120 ISETP.EX compares the high words, consuming the low
            # predicate only on a tie. The destination may alias that input.
            cond, kind, _ = flags
            if len(args) != 3 or cond not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne'):
                raise ValueError(f'unsupported extended comparison {op} {args}')
            typ = {'i32': 's32', 'u32': 'u32'}[kind]
            a, b = map(self.value, args[:2])
            low = self.condition(args[2])
            high = self.temp('pred')
            strict = {'le': 'lt', 'ge': 'gt'}.get(cond, cond)
            self.put(f'setp.{strict}.{typ}', high, a, b)
            if cond in ('eq', 'ne'):
                self.put('and.pred' if cond == 'eq' else 'or.pred', d, high, low)
            else:
                tie = self.temp('pred')
                self.put('setp.eq.u32', tie, a, b)
                self.put('and.pred', tie, tie, low)
                self.put('or.pred', d, high, tie)
        elif head in ('fset','fsetp','isetp'):
            cond = flags[0]
            if cond not in ('eq','ne','neu','lt','le','ge','gt') or len(args) != 2:
                raise ValueError(f'unsupported comparison {op} {args}')
            if head == 'isetp':
                typ = {'i32':'s32','u32':'u32'}[flags[1]]
                operands = [self.value(x) for x in args]
            else:
                if flags[1:] not in ([], ['ftz']): raise ValueError(op)
                typ = ('ftz.' if 'ftz' in flags else '') + 'f32'
                operands = [self.fp(x) for x in args]
            self.put(('set.' + cond + '.f32.' if head == 'fset' else 'setp.' + cond + '.') + typ,
                     d, *operands)
        elif op == 'sel':
            self.put('selp.b32', d, self.value(args[1]), self.value(args[2]), self.condition(args[0]))
        elif op in ('mov', 'r2ur'):
            self.put('mov.b32', d, self.value(args[0]))
        elif op == 'vote.any' and len(dst) == 1 and PRED.fullmatch(dst[0]):
            mask = self.temp()
            pred = self.condition(args[0])
            self.put('activemask.b32', mask)
            self.put('vote.sync.any.pred', d, pred, mask)
        elif op in ('i2f.f32.u32.re', 'i2f.f32.i32.re'):
            self.put('cvt.rn.f32.' + ('s32' if flags[1] == 'i32' else 'u32'), d, self.value(args[0]))
        elif op == 'f2i.i32.f32.rz.ftz':
            self.put('cvt.rzi.ftz.s32.f32', d, self.fp(args[0]))
        elif op in ('mufu.rcp','mufu.rsq','mufu.sqrt','mufu.exp2','mufu.log2'):
            name = {'rsq':'rsqrt', 'exp2':'ex2', 'log2':'lg2'}.get(flags[0], flags[0])
            self.put(name + '.approx.ftz.f32', d, self.fp(args[0]))
        elif op == 'imad':
            self.put('mad.lo.u32', d, *map(self.value, args))
        elif head in ('lea', 'iadd3'):
            src = []
            for x in args:
                if op == 'iadd3' and len(ds) == 1 and x.startswith('-'):
                    tmp = self.temp()
                    self.put('sub.u32', tmp, '0', self.value(x[1:]))
                    src.append(tmp)
                else:
                    src.append(self.value(x))
            if head == 'lea':
                shifted = self.temp()
                if 'hi' in flags:
                    pair = self.pack(src[0], src[3])
                    self.put('shr.u64', pair, pair, str(32-int(args[1])))
                    self.put('cvt.u32.u64', shifted, pair)
                else:
                    self.put('shl.b32', shifted, src[0], src[1])
                terms = [shifted, src[2]]
                carry = src[4:5] if 'x' in flags else []
            else:
                terms, carry = src[:3], src[3:]
            if len(ds) == 1:
                val = terms[0]
                for term in terms[1:]:
                    tmp = self.temp()
                    self.put('add.u32', tmp, val, term)
                    val = tmp
                for c in carry:
                    inc = self.temp()
                    self.put('selp.u32', inc, '1', '0', c)
                    self.put('add.u32', val, val, inc)
                self.put('mov.b32', d, val)
            else:
                acc = self.temp('b64')
                self.put('cvt.u64.u32', acc, terms[0])
                for term in terms[1:]:
                    v = self.temp('b64')
                    self.put('cvt.u64.u32', v, term)
                    self.put('add.u64', acc, acc, v)
                for c in carry:
                    v = self.temp('b64')
                    self.put('selp.u64', v, '1', '0', c)
                    self.put('add.u64', acc, acc, v)
                high = self.temp('b64')
                self.put('shr.u64', high, acc, '32')
                for i, out in enumerate(ds[1:]):
                    if out: self.put('setp.ge.u64', out, high, str(i+1))
                self.put('cvt.u32.u64', d, acc)
        elif head == 'prmt' and re.fullmatch(r'\[(?:rZ|0x[0-9a-f]+)\]', args[1]):
            self.put('prmt.b32', d, self.value(args[0]), self.value(args[2]), self.value(args[1][1:-1]))
        elif head == 'lop3' and op in ('lop3.LUT[0xc0]', 'lop3.LUT[0x96]', 'lop3.LUT[0xea]'):
            a,b,c = map(self.value,args)
            if '0xc0' in op: self.put('and.b32', d, a,b)
            else:
                t = self.temp()
                self.put('xor.b32' if '0x96' in op else 'and.b32', t,a,b)
                self.put('xor.b32' if '0x96' in op else 'or.b32', d,t,c)
        elif op == 'lop3.LUT[0x3c]':
            self.put('xor.b32', d, self.value(args[0]), self.value(args[1]))
        elif op == 'lop3.LUT[0xfe]':
            a, b, c = map(self.value, args)
            tmp = self.temp()
            self.put('or.b32', tmp, a, b)
            self.put('or.b32', d, tmp, c)
        elif op in ('lop3.LUT[0xfc]', 'lop3.LUT[0xec]'):
            a,b,c=map(self.value,args)
            if '0xfc' in op:self.put('or.b32',d,a,b)
            else:
                tmp=self.temp()
                self.put('and.b32',tmp,a,c)
                self.put('or.b32',d,tmp,b)
        elif op=='shf.l.w.i32' and args[1]=='rZ':
            sh=self.temp();self.put('and.b32',sh,self.value(args[2]),'31')
            self.put('shl.b32',d,self.value(args[0]),sh)
        elif op in ('shf.r.w.u64', 'shf.r.w.u64.hi'):
            pair=self.pack(*map(self.value,args[:2]))
            shift=self.temp()
            self.put('and.b32',shift,self.value(args[2]),'63')
            self.put('shr.u64',pair,pair,shift)
            if op.endswith('.hi'):
                self.put('shr.u64', pair, pair, '32')
            self.put('cvt.u32.u64',d,pair)
        elif op == 'plop3' and dst[1] == 'null' and args[4]=='LUT[0x0]':
            a,b,c = [self.condition(x) for x in args[:3]]
            if args[3] == 'LUT[0xaa]': self.put('mov.pred', d,c)
            elif args[3] == 'LUT[0xcc]': self.put('mov.pred', d,b)
            elif args[3] == 'LUT[0xf3]':
                tmp = self.temp('pred')
                self.put('not.pred', tmp,b)
                self.put('or.pred', d,a,tmp)
            elif args[3] == 'LUT[0xc0]': self.put('and.pred', d,a,b)
            elif args[3] == 'LUT[0x80]':
                tmp = self.temp('pred')
                self.put('and.pred', tmp,a,b)
                self.put('and.pred', d,tmp,c)
            elif args[3]=='LUT[0xfc]': self.put('or.pred',d,a,b)
            elif args[3] in ('LUT[0xe0]','LUT[0xfe]','LUT[0x20]'):
                tmp=self.temp('pred')
                if args[3]=='LUT[0x20]':
                    self.put('not.pred',tmp,b)
                    self.put('and.pred',tmp,a,tmp)
                    self.put('and.pred',d,tmp,c)
                else:
                    self.put('or.pred',tmp,b,c)
                    self.put('and.pred' if args[3]=='LUT[0xe0]' else 'or.pred',d,a,tmp)
            else: raise ValueError(f'unsupported predicate LUT {args[3]}')
        elif op == 'shf.r.w.u32.hi' and args[0] == 'rZ':
            shift = self.temp()
            self.put('and.b32', shift, self.value(args[2]), '31')
            self.put('shr.u32', d, self.value(args[1]), shift)
        else:
            raise ValueError(f'unsupported NAK operation {op} {args}')

    def memory(self, op, dst, args):
        m = MEM.fullmatch(args[0])
        if not m: raise ValueError(f'unsupported memory address {args[0]}')
        base, disp = m.groups()
        local = '.local.' in op
        if local:
            # All resume parts of one invocation share the caller-owned Local frame.
            addr = self.var('local_frame', 'b64')
            if base != 'rZ':
                off = self.temp('b64')
                self.put('cvt.u64.u32', off, self.value(base))
                self.put('add.u64', off, off, addr)
                addr = off
        else:
            addr = self.pack(*[self.value(w) for w in words(base)])
        address = '[' + addr + (disp or '') + ']'
        if op.startswith('atom.'):
            opcode = atomic_ptx(op)
            if len(dst) != 1 or len(args) != (3 if '.cas.' in opcode else 2):
                raise ValueError(f'invalid atomic operands {op} {args}')
            result = self.temp() if dst[0] == 'null' else self.value(dst[0])
            self.put(opcode, result, address, *map(self.value, args[1:]))
            return
        n = int(op.rsplit('b',1)[1])//32
        regs = words(dst[0] if dst else args[1])
        if n not in (1,2,4) or len(regs)!=n: raise ValueError(f'bad memory width in {op}')
        regs = list(map(self.value, regs))
        value = regs[0] if n==1 else '{'+', '.join(regs)+'}'
        space = '' if local else '.global'
        opcode = ('ld' if dst else 'st') + space + (f'.v{n}' if n>1 else '') + '.b32'
        self.put(opcode, *( [value,address] if dst else [address,value] ))

    def abi(self, op, dst, args):
        # The suffix carries compiler-typed constant indices (binding, call index,
        # frame size, etc.). One Local block pointer is passed to each SM routine.
        # Negative ABI indices (e.g. an indirect call) must be valid PTX names.
        symbol = '__vsim_' + op.removeprefix('sim.').replace('.-', '_neg').replace('.', '_')
        sig = (len(dst), len(args))
        if self.imports.setdefault(symbol, sig) != sig: raise ValueError(f'ABI signature differs at {op}')
        reg = self.var('abi_args','b64')
        self.put('cvta.local.u64', reg, 'abi_call')
        self.put('st.b64', '['+reg+']', '%invocation')
        for i, arg in enumerate(args):
            self.put('st.b32', f'[{reg}+{8+4*i}]', self.value(arg))
        self.put('st.param.b64','[service_arg]',reg)
        self.put('call.uni', symbol, '(service_arg)')
        for i, name in enumerate(dst):
            self.put('ld.b32', self.value(name),f'[{reg}+{8+4*i}]')

    def emit(self, directory):
        for label, ni in instruction_lines(directory):
            if label:
                self.labels.setdefault(len(self.ops), []).append(label)
                continue
            origin, guard, dst, op, args = ni
            start = len(self.ops)
            if op in ('bra','exit'):
                prefix = ''
                if guard:
                    negate = guard.startswith('@!')
                    prefix = '@' + ('!' if negate else '') + self.value(guard[2 if negate else 1:]) + ' '
                if op == 'bra': self.put(prefix+'bra', args[0])
                else: self.put(prefix+'ret')
            elif guard:
                raise ValueError(f'unhandled predicated NAK instruction {op}')
            elif op in ('bclear','bssy','bsync','nop'):
                # PTX branches reconverge in CUDA-Sim. Keep every physical
                # barrier/setup instruction in the timing stream.
                pass
            elif op.startswith('sim.'): self.abi(op,dst,args)
            elif op.startswith(('ld.','st.','atom.')): self.memory(op,dst,args)
            else: self.alu(op,dst,args)
            self.rows.append(dict(pc=16*len(self.rows), origin=origin, op=op,
                                  first=start, count=len(self.ops)-start))
        declares = ['.extern .func '+n+'(.param .b64 p);' for n in self.imports]
        declares += [f'.visible .func {self.symbol}(.param .b64 state, .param .b64 local) {{',
                     '.reg .b64 %invocation;','ld.param.b64 %invocation, [state];']
        if self.imports:
            extent = max(max(v) for v in self.imports.values())*4+8
            declares += [f'.local .align 8 .b8 abi_call[{extent}];', '.param .b64 service_arg;']
        declares += [f'.reg .{kind} %{reg};' for reg,kind in self.regs.items()]
        if 'always' in self.regs: declares.append('setp.eq.u32 %always, 0, 0;')
        if 'never' in self.regs: declares.append('setp.ne.u32 %never, 0, 0;')
        if 'local_frame' in self.regs: declares.append('ld.param.b64 %local_frame, [local];')
        body = []
        for i, op in enumerate(self.ops):
            body.extend(label+':' for label in self.labels.get(i, ()))
            body.append(op)
        return '\n'.join([*PTX_HEADER,*declares,*body,'}',''])

def export_stage(root, shader_id):
    meta = dict(s.split() for s in (root/'stage').read_text().splitlines())
    verify_target(root, meta)
    for i in range(int(meta['parts'])):
        path = root/f'part-{i}'
        part = Part(f'vsim_stage_{shader_id}_part_{i}')
        try:
            ptx = part.emit(path)
        except ValueError as exc:
            raise ValueError(f'NVK_SIM_COMPILE_ERROR stage={shader_id} part={i} '
                             f'phase=ptx_export reason={exc}') from exc
        (path/'shader.ptx').write_text(ptx)
        (path/'bindings.json').write_text(json.dumps(dict(imports=part.imports, sites=part.rows), indent=2)+'\n')

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=Path)
    parser.add_argument('shader_id',type=int)
    args=parser.parse_args()
    export_stage(args.stage,args.shader_id)
