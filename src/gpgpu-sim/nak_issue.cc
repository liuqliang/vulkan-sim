#include "nak_issue.h"
#include "../cuda-sim/vsim_rt_target.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../../libcuda/gpgpu_context.h"
#include "../cuda-sim/cuda-sim.h"
#include "../cuda-sim/memory.h"
#include "../cuda-sim/opcodes.h"
#include "../cuda-sim/ptx_ir.h"
#include "../cuda-sim/ptx_sim.h"
#include "../cuda-sim/rtcore_simulator_profile.h"

namespace {
[[noreturn]] void fail(const std::string &reason) {
  std::fprintf(stderr, "NAK_ISSUE_ERROR %s\n", reason.c_str());
  std::fflush(stderr);
  std::abort();
}

// A dedicated stream preserves complete records across SM workers and avoids
// mixing the machine-readable issue journal with application stdout.
FILE *nak_trace_stream() {
  static FILE *const stream=[] {
    const char *path=std::getenv("VULKAN_SIM_NAK_TRACE_FILE");
    if (!path || !*path) return stderr;
    FILE *file=std::fopen(path,"w");
    if (!file) fail(std::string("cannot open NAK trace ")+path);
    std::setvbuf(file,nullptr,_IOLBF,0);
    return file;
  }();
  return stream;
}

std::string canonical(std::string source) {
  const auto comment = source.find("//");
  if (comment != std::string::npos) source.resize(comment);
  source.erase(std::remove_if(source.begin(), source.end(), [](unsigned char c) {
    return std::isspace(c) || c == ';';
  }), source.end());
  return source;
}

enum class effect { pure, read, write, exit };

effect classify(const ptx_instruction &p) {
  switch (p.get_opcode()) {
    case LD_OP: case ST_OP: {
      const bool load = p.get_opcode() == LD_OP;
      if (load && (p.get_space() == param_space_kernel ||
                   canonical(p.get_source()).find("ld.param.") == 0)) return effect::pure;
      const auto &address = load ? p.src1() : p.dst();
      if (p.get_space() == global_space && !p.get_vector() && p.memory_access_size() == 4 &&
          address.is_memory_operand() && address.get_double_operand_type() == 0 &&
          address.get_addr_space() == undefined_space && !address.get_operand_lohi())
        return load ? effect::read : effect::write;
      break;
    }
    case RET_OP: case EXIT_OP:
      if (!p.has_pred()) return effect::exit;
      break;
    case MOV_OP: case CVTA_OP: case AND_OP: case OR_OP: case XOR_OP:
    case ADD_OP: case MUL_OP: case SHR_OP: case SHL_OP: case SETP_OP:
    case SELP_OP: case SUB_OP: case MAD_OP: case FMA_OP: case CVT_OP:
      if (!p.has_memory_read() && !p.has_memory_write() &&
          canonical(p.get_source()).find("clock") == std::string::npos &&
          canonical(p.get_source()).find("globaltimer") == std::string::npos)
        return effect::pure;
      break;
  }
  fail("unsupported functional instruction at PTX pc=" + std::to_string(p.pc) + " " + p.get_source());
}

unsigned reg_id(const std::string &s) {
  const size_t digits = s.find_first_of("0123456789");
  if (digits == std::string::npos || s.size() - digits > 3 ||
      s.find_first_not_of("0123456789", digits) != std::string::npos)
    fail("invalid physical register " + s);
  const auto bank = s.substr(0, digits);
  const unsigned n = std::stoul(s.substr(digits));
  if (bank == "r" && n < 255) return n + 1;  // scoreboard zero denotes no operand
  if (bank == "p" && n < 7) return 257 + n;
  if (bank == "b" && n < 16) return 265 + n;
  // SM120 NAK allocates 80 uniform register IDs. Keep the uniform
  // predicate namespace disjoint even for ur63 through ur79.
  if (bank == "ur" && n < 80) return 281 + n;
  if (bank == "up" && n < 7) return 361 + n;
  fail("unsupported physical register " + s);
}

void regs(const std::string &list, unsigned *ids, int *arch, unsigned limit, unsigned &count) {
  count = 0;
  if (list == "-") return;
  if (list.back() == ',') fail("empty physical operand");
  std::istringstream fields(list);
  std::string token;
  while (std::getline(fields, token, ',')) {
    if (count >= limit || count >= MAX_REG_OPERANDS) fail("too many physical operands");
    unsigned id = reg_id(token);
    if (std::find(ids, ids + count, id) != ids + count) fail("duplicate physical operand");
    ids[count] = id;
    arch[count++] = token[0] == 'r' ? static_cast<int>(id - 1) : -1;
  }
}

enum class action { advance, load, store, branch, exit, root_load };

// Exported backwards slices are pure and have no persistent register state.
// Only launch inputs, integer address arithmetic and control may reach here.
enum class calc { imm, tid, arglo, arghi, bit_and, shr, shl, add3, mad, lt,
                  eq, prmt, lealo, leacarry, leahi, invp, pair, add64 };
struct term { calc op; unsigned arity, value; };
using expression = std::vector<term>;

expression read_expression(std::istream &input) {
  static const std::map<std::string, term> operators = {
    {"tid.x",{calc::tid,0,0}}, {"and",{calc::bit_and,2,0}}, {"shr",{calc::shr,2,0}},
    {"shl",{calc::shl,2,0}}, {"add3",{calc::add3,3,0}}, {"mad",{calc::mad,3,0}},
    {"lt",{calc::lt,2,0}}, {"eq",{calc::eq,2,0}}, {"prmt",{calc::prmt,3,0}},
    {"lealo",{calc::lealo,3,0}}, {"leacarry",{calc::leacarry,3,0}},
    {"leahi",{calc::leahi,5,0}}, {"invp",{calc::invp,1,0}},
    {"pair",{calc::pair,2,0}}, {"add64",{calc::add64,2,0}}};
  expression result;
  unsigned depth = 0;
  for (std::string token; input >> token;) {
    term t;
    const auto it = operators.find(token);
    if (it != operators.end()) t = it->second;
    else if (token.compare(0, 3, "arg") == 0) {
      const auto dot = token.find('.');
      if (dot == std::string::npos || dot == 3 || dot > 7 ||
          token.find_first_not_of("0123456789", 3) != dot ||
          (token.substr(dot) != ".lo" && token.substr(dot) != ".hi")) fail("invalid argument word");
      t = {token.substr(dot) == ".lo" ? calc::arglo : calc::arghi, 0,
           static_cast<unsigned>(std::stoul(token.substr(3, dot - 3)))};
    } else {
      if (token.size() > 10 || token.find_first_not_of("0123456789") != std::string::npos)
        fail("invalid expression token " + token);
      const auto number = std::stoull(token);
      if (number > UINT32_MAX) fail("immediate exceeds one native word");
      t = {calc::imm, 0, static_cast<unsigned>(number)};
    }
    if (depth < t.arity || result.size() == 512) fail("invalid native value expression");
    depth = depth - t.arity + 1;
    if (depth > 32) fail("native value expression stack exceeds limit");
    result.push_back(t);
  }
  if (depth != 1) fail("incomplete native value expression");
  return result;
}

uint32_t prmt(uint32_t a, uint32_t selector, uint32_t b) {
  const uint64_t words = (uint64_t(b) << 32) | a;
  uint32_t out = 0;
  for (unsigned byte = 0; byte < 4; ++byte) {
    const unsigned sel = (selector >> (4 * byte)) & 15;
    unsigned v = (words >> ((sel & 7) * 8)) & 255;
    if (sel & 8) v = v & 128 ? 255 : 0;
    out |= v << (8 * byte);
  }
  return out;
}

uint64_t evaluate(const expression &e, ptx_thread_info &lane) {
  uint64_t stack[32];
  unsigned top = 0;
  for (auto t : e) {
    top -= t.arity;
    auto *a = stack + top;
    uint64_t v = 0;
    switch (t.op) {
      case calc::imm: v = t.value; break;
      case calc::tid: v = lane.get_tid().x; break;
      case calc::arglo: case calc::arghi: {
        const auto *sym = lane.get_kernel().entry()->get_arg(t.value);
        uint32_t word;
        lane.get_param_memory()->read(sym->get_address() + (t.op == calc::arghi ? 4 : 0),
                                      sizeof(word), &word);
        v = word;
        break;
      }
      case calc::bit_and: v = uint32_t(a[0] & a[1]); break;
      case calc::shr: v = uint32_t(a[0]) >> (a[1] & 31); break;
      case calc::shl: v = uint32_t(a[0]) << (a[1] & 31); break;
      case calc::add3: v = uint32_t(a[0] + a[1] + a[2]); break;
      case calc::mad: v = uint32_t(a[0] * a[1] + a[2]); break;
      case calc::lt: v = uint32_t(a[0]) < uint32_t(a[1]); break;
      case calc::eq: v = uint32_t(a[0]) == uint32_t(a[1]); break;
      case calc::prmt: v = prmt(a[0], a[1], a[2]); break;
      case calc::lealo: case calc::leacarry: {
        const uint64_t sum = uint32_t(a[0] << (a[1] & 31)) + uint64_t(uint32_t(a[2]));
        v = t.op == calc::lealo ? uint32_t(sum) : sum >> 32;
        break;
      }
      case calc::leahi: {
        const uint64_t pair = (a[3] << 32) | uint32_t(a[0]);
        v = uint32_t(((pair << (a[1] & 31)) >> 32) + a[2] + a[4]);
        break;
      }
      case calc::invp: v = !a[0]; break;
      case calc::pair: v = (a[1] << 32) | uint32_t(a[0]); break;
      case calc::add64: v = a[0] + a[1]; break;
    }
    stack[top++] = v;
  }
  return stack[0];
}

struct native_instruction : warp_inst_t {
  explicit native_instruction(const core_config *cfg) : warp_inst_t(cfg) {
    m_decoded = true;
    isize = 16;
    std::fill_n(in, MAX_INPUT_VALUES, 0u);
    std::fill_n(out, MAX_OUTPUT_VALUES, 0u);
    pred = ar1 = ar2 = 0;
    data_size = 0;
    memory_op = no_memory_op;
    op = INTP_OP;
    oprnd_type = INT_OP;
    sp_op = INT__OP;
  }
  std::string opcode;
  std::string address_base;
  int displacement = 0;
  int root_offset = -1;
  void bind_constant_word() {
    kind = action::root_load;
    op = LOAD_OP;
    memory_op = memory_load;
    space = param_space_kernel;
    cache_op = CACHE_ALL;
    data_size = 4;
  }
  address_type read_group = 0;
  bool independent_of_ack = false;
  expression native_value;
  action kind = action::advance;
  int delay=0, rd=-1, wr=-1, wait=0, yield_hint=0, source=-1, target=-1, join=-1, follow=-1;
};

bool alu(const std::string &op) {
  static const std::set<std::string> ops = {
    "s2r", "shf.r.w.u32.hi", "shf.l.w.i32", "iadd3", "imad", "prmt",
    "isetp.lt.u32", "isetp.eq.i32", "plop3", "lop3.LUT[0xc0]", "lea", "lea.x.hi",
    "mov", "bclear", "bssy", "bsync", "nop"};
  return ops.count(op);
}

#include "nak_rt_program.inc"

// The SIMT stack uses program-relative PCs. Instruction-cache tags must
// distinguish resident bundles and retain the same address when rebinding A.
address_type program_fetch_bias(const std::string &program, size_t instructions) {
  static std::mutex mutex;
  static std::map<std::string, address_type> offsets;
  static address_type next = 0;
  std::lock_guard<std::mutex> lock(mutex);
  auto inserted = offsets.emplace(program, next);
  if (inserted.second) {
    // Include the sequential fetch just past the last instruction.
    next += ((instructions + 1) * 16 + 255) & ~address_type(255);
  }
  return inserted.first->second;
}

struct warp_state {
  unsigned kernel_id = 0;
  unsigned long long next_issue = 0;
  // These UIDs mirror issued requests, without adding LSU capacity or
  // changing register availability. Only consecutive proved reads may join.
  std::vector<unsigned> pending;
  address_type read_group = 0, next_read_pc = 0;
  active_mask_t read_mask;

  bool independent(const native_instruction &n, const active_mask_t *mask) const {
    return read_group && n.read_group == read_group && n.pc == next_read_pc &&
           mask && read_mask == *mask;
  }
  void track(unsigned uid, const native_instruction &n, const active_mask_t &mask) {
    pending.push_back(uid);
    read_group = n.read_group;
    next_read_pc = n.pc + n.isize;
    read_mask = mask;
  }
  // Slots are shared. A producer can reserve both kinds on a single slot.
  std::array<unsigned, 6> readers{}, barriers{};

  void reserve(const native_instruction &n, unsigned uid) {
    if (n.rd >= 0) readers[n.rd] = uid;
    if (n.wr >= 0) barriers[n.wr] = uid;
  }

  bool busy(unsigned slot) const { return readers[slot] || barriers[slot]; }

  void check_idle() const {
    if (!pending.empty()) fail("outstanding NAK memory effect at warp reuse");
    for (unsigned i = 0; i < barriers.size(); ++i)
      if (busy(i)) fail("pending NAK barrier at warp reuse");
  }
};
}  // namespace

struct nak_issue_frontend::state {
  state(const core_config *c, unsigned n) : cfg(c), warps(n) {}
  const core_config *cfg;
  address_type fetch_bias = 0;
  std::string name;
  function_info *entry = nullptr;
  std::vector<native_instruction> code;
  std::vector<std::string> signatures;
  std::vector<const ptx_instruction *> functional;
  std::vector<effect> effects;
  std::vector<warp_state> warps;
  bool trace = false;
  std::unique_ptr<rt_native_program> rt;

  void read(const std::string &path) {
    std::ifstream file(path);
    std::string line, tag, extra;
    if (!std::getline(file, line)) fail("missing program " + path);
    std::istringstream header(line);
    if (!(header >> tag >> name) || tag != "NAK-SM75-v1" || header >> extra)
      fail("invalid SM75 program header");
    unsigned int_latency, int_interval, mad_latency, mad_interval;
    if (std::sscanf(cfg->gpgpu_ctx->func_sim->opcode_latency_int, "%u,%*u,%*u,%u",
                    &int_latency, &mad_latency) != 2 ||
        std::sscanf(cfg->gpgpu_ctx->func_sim->opcode_initiation_int, "%u,%*u,%*u,%u",
                    &int_interval, &mad_interval) != 2 ||
        !int_latency || !int_interval || !mad_latency || !mad_interval)
      fail("invalid integer pipeline configuration");
    while (std::getline(file, line)) {
      if (line.size() > 4096) fail("oversize program record");
      if (line.compare(0, 2, "P ") == 0) {
        if (!code.empty() || signatures.size() >= 65536) fail("invalid PTX table");
        signatures.push_back(canonical(line.substr(2)));
        continue;
      }
      std::istringstream row(line);
      if (line.compare(0, 2, "K ") == 0) {
        unsigned index;
        int offset;
        if (!(row >> tag >> index >> offset) || row >> extra || index >= code.size() ||
            code[index].kind != action::root_load || code[index].root_offset >= 0 ||
            offset < 0 || offset > 65532 || offset % 4)
          fail("invalid root constant load");
        code[index].root_offset = offset;
        continue;
      }
      if (line.compare(0, 2, "X ") == 0) {
        unsigned index;
        std::string role;
        if (!(row >> tag >> index >> role) || index >= code.size()) fail("invalid expression site");
        auto &n = code[index];
        const bool guard = n.kind == action::branch && n.source == -2 && role == "guard";
        const bool addr = (n.kind == action::load || n.kind == action::store) && role == "addr";
        if ((!guard && !addr) || !n.native_value.empty()) fail("unexpected native value binding");
        n.native_value = read_expression(row);
        continue;
      }
      std::string src, dst;
      native_instruction ins(cfg);
      if (!(row >> tag >> ins.opcode >> ins.delay >> ins.rd >> ins.wr >> ins.wait >> ins.yield_hint
                >> ins.source >> ins.target >> ins.join >> src >> dst) ||
          tag != "I" || row >> extra || code.size() >= 65536 ||
          ins.delay < 0 || ins.delay > 15 || ins.rd < -1 || ins.rd > 5 ||
          ins.wr < -1 || ins.wr > 5 || ins.wait < 0 || ins.wait >= 64 ||
          (ins.yield_hint != 0 && ins.yield_hint != 1) ||
          ins.source < -2 || ins.source >= static_cast<int>(signatures.size()))
        fail("invalid instruction record " + line);
      ins.pc = base + code.size() * 16;
      regs(src, ins.in, ins.arch_reg.src, MAX_INPUT_VALUES, ins.incount);
      regs(dst, ins.out, ins.arch_reg.dst, MAX_OUTPUT_VALUES, ins.outcount);
      ins.num_regs = ins.num_operands = ins.incount;
      if (ins.opcode == "bra") {
        ins.kind = action::branch;
        ins.op = BRANCH_OP;
      } else if (ins.opcode == "exit") {
        ins.kind = action::exit;
        ins.op = BRANCH_OP;
      } else if (ins.opcode == "ld.global.a64.strong.gpu.b32" ||
                 ins.opcode == "st.global.a64.strong.gpu.b32") {
        const bool load = ins.opcode[0] == 'l';
        ins.kind = load ? action::load : action::store;
        ins.op = load ? LOAD_OP : STORE_OP;
        ins.memory_op = load ? memory_load : memory_store;
        ins.space = global_space;
        ins.data_size = 4;
        ins.cache_op = load ? CACHE_ALL : CACHE_WRITE_BACK;
      } else if (ins.opcode == "ldc.b32") {
        ins.bind_constant_word();
      } else if (ins.opcode == "ffma" || ins.opcode == "ffma.ftz" ||
                 ins.opcode == "fmul" || ins.opcode == "fmul.ftz" ||
                 ins.opcode == "fadd" || ins.opcode == "fadd.ftz") {
        rt_native_program::set_alu(cfg->gpgpu_ctx->func_sim, ins);
      } else if (alu(ins.opcode)) {
        ins.latency = ins.opcode == "imad" ? mad_latency : int_latency;
        ins.initiation_interval = ins.opcode == "imad" ? mad_interval : int_interval;
      } else {
        fail("unsupported native opcode " + ins.opcode);
      }
      code.push_back(ins);
    }
    if (!file.eof() || code.empty() || code.back().kind != action::exit)
      fail("incomplete native program");
    for (unsigned i = 0; i < code.size(); ++i) {
      auto &n = code[i];
      if (n.kind != action::branch) {
        if (n.target != -1 || n.join != -1) fail("unexpected control edge");
        continue;
      }
      if (n.target <= static_cast<int>(i) || n.target >= static_cast<int>(code.size()))
        fail("invalid forward branch target");
      if (n.source != -1) {
        if (n.join < n.target || n.join >= static_cast<int>(code.size())) fail("invalid branch join");
        if (n.source == -2 && n.native_value.empty()) fail("missing native branch predicate");
        n.reconvergence_pc = base + 16 * n.join;
      } else if (n.join != -1) fail("unexpected join on unconditional branch");
    }
  }

  const native_instruction &at(address_type pc) const {
    if (pc < base || (pc - base) % 16 || (pc - base) / 16 >= code.size())
      fail("invalid native PC " + std::to_string(pc));
    return code[(pc - base) / 16];
  }

  // Advance only the active lane, up to (excluding) its next semantic site.
  // A skipped external operation is legal only after checking its PTX guard.
  void seek(ptx_thread_info &thread, unsigned lane, const warp_inst_t &issued,
            unsigned long long cycle, const ptx_instruction &site) const {
    while (thread.get_pc() != site.pc) {
      const auto pc = thread.get_pc();
      if (thread.is_done() || pc > site.pc) fail("out-of-order functional binding");
      const ptx_instruction *p = entry->get_instruction(pc);
      if (!p) fail("functional PC outside bound entry");
      if (classify(*p) != effect::pure && thread.predicate_allows(p))
        fail("crossed an active effect at PTX pc=" + std::to_string(pc));
      warp_inst_t step = *p;
      step.issue(issued.get_active_mask(), issued.warp_id(), cycle,
                 issued.dynamic_warp_id(), issued.get_schd_id(), issued.get_uid());
      thread.ptx_exec_inst(step, lane);
      if (thread.get_pc() != pc + p->isize) fail("unsupported PTX control transfer");
    }
  }
};

bool nak_issue_frontend::enabled() {
  static const bool result = [] {
    const char *setting = std::getenv("VULKAN_SIM_NAK_MODE");
    if (!setting || !std::strcmp(setting, "off")) return false;
    if (!std::strcmp(setting, "timing")) return true;
    fail("unknown VULKAN_SIM_NAK_MODE");
  }();
  return result;
}

nak_issue_frontend::nak_issue_frontend(const core_config *cfg, unsigned warps)
    : data(new state(cfg, warps)) {}
nak_issue_frontend::~nak_issue_frontend() = default;

bool nak_issue_frontend::is_rt_entry(function_info *entry) {
  return registered_modules.find(entry) != registered_modules.end();
}

void nak_issue_frontend::register_stage(function_info *entry, symbol_table *symbols, const std::string &path) {
  const auto slash=path.find_last_of('/');
  registered_modules[entry]={slash==std::string::npos?".":path.substr(0,slash),path.substr(slash+1),symbols};
}

unsigned nak_issue_frontend::functional_pc(unsigned pc) const {
  if (!data->rt || pc<base || pc>=base+data->code.size()*16) return pc;
  const auto &n=data->at(pc);
  const auto it=data->rt->origins.find(pc);
  if (n.nak_source) return n.nak_source->pc;
  return it==data->rt->origins.end() ? unsigned(-1) : it->second;
}
unsigned nak_issue_frontend::timing_pc(unsigned pc) const {
  return data->rt ? data->rt->translate(pc) : pc;
}
address_type nak_issue_frontend::entry_pc() const {
  return data->rt ? rt_native_program::pc(data->rt->start) : base;
}

address_type nak_issue_frontend::fetch_address(address_type pc) const {
  return data->fetch_bias + pc;
}

void nak_issue_frontend::bind(function_info *entry, bool core_idle) {
  if (data->entry == entry) return;
  if (data->entry) {
    if (!core_idle) fail("cannot replace NAK program with resident CTAs");
    for (const auto &warp : data->warps) warp.check_idle();
    if (data->rt) {
      for (const auto &warp : data->rt->frames)
        for (const auto &lane : warp)
          if (!lane.empty()) fail("switch with live NAK call frames");
    }
    data.reset(new state(data->cfg, data->warps.size()));
  }
  auto module=registered_modules.find(entry);
  if (module!=registered_modules.end()) {
    data->rt.reset(new rt_native_program(data->warps.size()));
    data->rt->read(data->cfg,entry,module->second,data->code);
    data->fetch_bias = program_fetch_bias(module->second.directory, data->code.size());
    data->entry=entry;
    const char *trace=std::getenv("VULKAN_SIM_NAK_TRACE");
    data->trace=trace && !std::strcmp(trace,"1");
    std::fprintf(stderr,"NAK_RT_PROGRAM kernel=%s functions=%zu instructions=%zu sites=%zu fetch_base=%llx\n",
                 entry->get_name().c_str(),data->rt->entries.size(),data->code.size(),data->rt->sites.size(),
                 fetch_address(base));
    return;
  }
  const char *file = std::getenv("VULKAN_SIM_NAK_PROGRAM");
  if (!file || !*file) fail("missing VULKAN_SIM_NAK_PROGRAM for " + entry->get_name());
  data->read(file);
  if (data->name != entry->get_name())
    fail("missing native entry " + entry->get_name() + " in program for " + data->name);
  if (!rtcore::simulator_profile::shared_l1_bank_ingress_enabled())
    fail("native timing requires the deferred global memory path");
  for (auto *p : entry->instructions()) {
    if (p->is_label()) continue;
    const auto i = data->functional.size();
    if (i >= data->signatures.size() || data->signatures[i] != canonical(p->get_source()))
      fail("PTX binding differs at ordinal " + std::to_string(i) + " received " + p->get_source());
    data->functional.push_back(p);
    data->effects.push_back(classify(*p));
  }
  if (data->functional.size() != data->signatures.size()) fail("PTX length differs");
  std::set<int> claimed;
  for (const auto &n : data->code) {
    for (const auto t : n.native_value) {
      if ((t.op == calc::arglo || t.op == calc::arghi) &&
          (t.value >= entry->num_args() || entry->get_arg(t.value)->get_size_in_bytes() != 8))
        fail("native cbuf word has no bound 64-bit kernel argument");
    }
    if (n.kind == action::branch) {
      if (n.source >= 0 && !data->functional[n.source]->has_pred()) fail("unpredicated branch source");
      continue;
    }
    if (n.kind == action::root_load) {
      if (n.source != -1 || n.root_offset < 0 || entry->num_args() != 1 ||
          unsigned(n.root_offset + 4) > entry->get_arg(0)->get_size_in_bytes())
        fail("constant load outside NVK root argument");
      continue;
    }
    if (n.kind == action::advance) {
      if (n.source != -1) fail("unexpected functional source on native ALU");
      continue;
    }
    const effect want = n.kind == action::load ? effect::read :
                        n.kind == action::store ? effect::write : effect::exit;
    if (n.source < 0 || data->effects[n.source] != want || !claimed.insert(n.source).second)
      fail("incompatible or duplicate effect binding at native pc=" + std::to_string(n.pc - base));
  }
  for (unsigned i = 0; i < data->effects.size(); ++i)
    if (data->effects[i] != effect::pure && !claimed.count(i)) fail("unbound PTX effect");
  data->fetch_bias = program_fetch_bias(file, data->code.size());
  data->entry = entry;
  const char *trace = std::getenv("VULKAN_SIM_NAK_TRACE");
  data->trace = trace && !std::strcmp(trace, "1");
  std::fprintf(stderr, "NAK_PROGRAM kernel=%s instructions=%zu ptx=%zu\n",
               data->name.c_str(), data->code.size(), data->functional.size());
}

void nak_issue_frontend::launch(unsigned wid, unsigned kernel_id) {
  auto &warp = data->warps.at(wid);
  warp.check_idle();
  warp = {};
  warp.kernel_id = kernel_id;
}

const warp_inst_t *nak_issue_frontend::fetch(address_type pc) const {
  if (pc == base + data->code.size() * 16) return nullptr; // sequential prefetch after EXIT
  return &data->at(pc);
}

bool nak_issue_frontend::ready(unsigned wid, address_type pc, unsigned long long cycle,
                               bool stores_done, const active_mask_t *mask) const {
  const auto &n = data->at(pc);
  const auto &warp = data->warps.at(wid);
  if (cycle < warp.next_issue) return false;
  if (n.source >= 0) {
    // Only a register-only RT binding may pass an outstanding store ACK.
    // Keep the store in the pipeline until its ordinary completion, and
    // keep all data, slot, ordering and scoreboard checks in force.
    if (!stores_done && !n.independent_of_ack) return false;
    if (!warp.pending.empty() && !warp.independent(n, mask)) return false;
  }
  for (int i = 0; i < 6; ++i)
    if (warp.busy(i) && ((n.wait & (1 << i)) || n.rd == i || n.wr == i)) return false;
  return true;
}

void nak_issue_frontend::execute(warp_inst_t &inst, ptx_thread_info **threads, simt_stack &stack,
                                 unsigned sid, unsigned long long cycle) {
  const auto &n = data->at(inst.pc);
  if (data->rt) {
    const auto active = inst.get_active_mask();
    data->rt->execute(n,inst,threads,stack,cycle,data->trace,sid,data->warps.at(inst.warp_id()).kernel_id);
    auto &warp=data->warps.at(inst.warp_id());
    if (inst.is_load() || inst.is_store() || inst.op == RT_CORE_OP)
      warp.track(inst.get_uid(), n, active);
    else
      warp.next_read_pc = 0;
    warp.next_issue=cycle+n.delay;
    warp.reserve(n, inst.get_uid());
    return;
  }
  const auto mask = inst.get_active_mask();
  simt_mask_t done;
  addr_vector_t next(32, n.pc + n.isize);
  const auto *site = n.source >= 0 ? data->functional[n.source] : nullptr;
  // Validate all participating lanes before executing a visible memory effect.
  for (unsigned lane = 0; lane < 32; ++lane) {
    if (!mask.test(lane)) continue;
    if (!site) {
      if (n.kind == action::root_load)
        inst.set_addr(lane, data->entry->get_arg(0)->get_address() + n.root_offset);
      if (n.kind == action::branch &&
          (n.source == -1 || evaluate(n.native_value, *threads[lane])))
        next[lane] = base + 16 * n.target;
      continue;
    }
    auto &thread = *threads[lane];
    data->seek(thread, lane, inst, cycle, *site);
    const bool allowed = thread.predicate_allows(site);
    if (n.kind == action::branch) {
      if (!allowed) next[lane] = base + 16 * n.target;
      continue;
    }
    if (!allowed) fail("native memory/exit active for a predicated-off PTX lane");
    if (!n.native_value.empty()) {
      const auto &operand = n.kind == action::load ? site->src1() : site->dst();
      const auto address = thread.get_operand_value(operand, site->dst(), site->get_type(),
                                                    &thread, 0).u64;
      if (evaluate(n.native_value, thread) != address)
        fail("native address disagrees with PTX at offset " + std::to_string(n.pc - base) +
             " lane " + std::to_string(lane));
    }
  }
  if (site && n.kind != action::branch) {
    // The functional side attaches the address, data and cache-accept effect
    // to the real issued request. Use the original PTX PC only for execution.
    inst.pc = site->pc;
    for (unsigned lane = 0; lane < 32; ++lane) {
      if (!mask.test(lane)) continue;
      threads[lane]->ptx_exec_inst(inst, lane);
      if (n.kind == action::exit) {
        if (!threads[lane]->is_done()) fail("PTX exit did not finish lane");
        done.set(lane);
      }
    }
    inst.pc = n.pc;
  }
  stack.update(done, next, n.reconvergence_pc, inst.op, inst.isize, n.pc, false);
  auto &warp = data->warps.at(inst.warp_id());
  if (n.kind == action::load || n.kind == action::store) warp.track(inst.get_uid(), n, mask);
  warp.next_issue = cycle + n.delay;
  warp.reserve(n, inst.get_uid());
  if (data->trace)
    std::fprintf(nak_trace_stream(), "NAK_ISSUE sm=%u warp=%u uid=%u pc=%04llx op=%s mask=%08lx cycle=%llu shadow=%u yield=%d kernel=%u\n",
                 sid, inst.dynamic_warp_id(), inst.get_uid(), n.pc - base, n.opcode.c_str(),
                 mask.to_ulong(), cycle, unsigned(!n.native_value.empty()), n.yield_hint, warp.kernel_id);
}

// The collector passes this point only after every source is available.
// A write dependency on the same slot continues to own it until retirement.
void nak_issue_frontend::collected(const warp_inst_t &inst, unsigned long long cycle) {
  auto &warp = data->warps.at(inst.warp_id());
  static const bool audit = std::getenv("VULKAN_SIM_NAK_DEPENDENCY_TRACE") != nullptr;
  for (unsigned slot = 0; slot < warp.readers.size(); ++slot) {
    if (!warp.readers[slot] || warp.readers[slot] != inst.get_uid()) continue;
    warp.readers[slot] = 0;
    if (audit)
      std::printf("NAK_COLLECT uid=%u cycle=%llu slot=%u kernel=%u\n",
                   inst.get_uid(), cycle, slot, warp.kernel_id);
  }
}

void nak_issue_frontend::complete(const warp_inst_t &inst, unsigned long long cycle) {
  auto &warp = data->warps.at(inst.warp_id());
  if (data->trace)
    std::fprintf(nak_trace_stream(), "NAK_COMPLETE uid=%u pc=%04llx cycle=%llu kernel=%u\n",
                 inst.get_uid(), inst.pc - base, cycle, warp.kernel_id);
  auto pending = std::find(warp.pending.begin(), warp.pending.end(), inst.get_uid());
  if (pending != warp.pending.end()) warp.pending.erase(pending);
  // Instructions bypassing the collector retain the conservative boundary.
  for (auto &uid : warp.readers)
    if (uid == inst.get_uid()) uid = 0;
  for (auto &uid : warp.barriers)
    if (uid == inst.get_uid()) uid = 0;
}
