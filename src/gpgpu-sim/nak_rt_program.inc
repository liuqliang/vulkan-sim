// Included beside native_instruction. These tables are immutable after binding.
struct registered_module {
  std::string directory, file;
  symbol_table *symbols;
};
std::map<function_info *, registered_module> registered_modules;

struct rt_site {
  const ptx_instruction *ptx;
  std::string role;
  std::string object;
  int first = -1, target = -1;
  std::string callee;
  bool pure_prefix = false;
  bool scalar() const { return role == "alu" || role == "param_load"; }
};

struct rt_native_program {
  std::vector<rt_site> sites;
  std::map<address_type, int> by_pc;
  std::map<std::string, int> entries;
  struct call_frame {
    unsigned return_ptx, return_native, caller_base, callee_base;
    uint64_t argument;
  };
  explicit rt_native_program(unsigned warps) : frames(warps) {}
  std::vector<std::array<std::vector<call_frame>, 32>> frames;
  int start;
  std::map<unsigned, unsigned> origins;

  static std::string clean(const char *raw) {
    std::string text(raw);
    // The lexer keeps the closing function brace in single-line epilogues.
    const auto end = text.find(';');
    if (end != std::string::npos) text.resize(end);
    return canonical(text);
  }

  static bool register_only(const ptx_instruction &p, const std::string &text) {
    if (p.has_memory_read() || p.has_memory_write() || p.rt_publication_model() ||
        text.find("clock") != std::string::npos ||
        text.find("globaltimer") != std::string::npos) return false;
    switch (p.get_opcode()) {
      case MOV_OP: case CVTA_OP: case AND_OP: case OR_OP: case XOR_OP:
      case ADD_OP: case MUL_OP: case SHR_OP: case SHL_OP: case SETP_OP:
      case SELP_OP: case SUB_OP: case MAD_OP: case FMA_OP: case CVT_OP:
      case NEG_OP: case ABS_OP: case NOT_OP: case MIN_OP: case MAX_OP:
      case RCP_OP: case RSQRT_OP: case SQRT_OP: case LG2_OP: case EX2_OP:
      case DIV_OP: case PRMT_OP: case SET_OP:
        return true;
      default:
        return false;
    }
  }

  // Prove a straight-line run of disjoint loads at bind time. Seek() may
  // evaluate PTX operations with no independent NAK issue slot. Check those
  // as well as the actual architectural register operands.
  static bool touches(const operand_info &arg, const std::set<const symbol *> &dst) {
    if (arg.is_vector()) {
      for (unsigned i = 0; i < arg.get_vect_nelem(); ++i)
        if (dst.count(arg.vec_symbol(i))) return true;
      return false;
    }
    if (arg.is_reg() || arg.is_memory_operand()) return dst.count(arg.get_symbol());
    return !arg.is_literal();
  }

  static bool plain_read(const native_instruction &n) {
    const auto *p = n.nak_source;
    if (!p || p->get_opcode() != LD_OP || p->has_pred() || n.wr < 0 ||
        !n.outcount || n.outcount * 4 != p->memory_access_size()) return false;
    if (n.address_base == "zero" && !n.incount && p->get_space() == local_space)
      return n.opcode == "ld.local.weak.b32";
    return n.address_base == "reg" && n.incount == 2 && p->get_space() == global_space &&
           rtcore::simulator_profile::shared_l1_bank_ingress_enabled() &&
           (n.opcode == "ld.global.a64.strong.gpu.b32" ||
            n.opcode == "ld.global.a64.strong.gpu.b64");
  }

  bool extends_reads(const std::vector<native_instruction> &code,
                     unsigned start, unsigned pos) const {
    const auto &n = code[pos];
    const auto &last = code[pos - 1];
    if (last.follow != int(pos) || n.source <= last.source) return false;
    std::set<const symbol *> destinations;
    for (unsigned i = start; i < pos; ++i) {
      const auto &old = code[i];
      if (old.address_base != n.address_base || old.incount != n.incount ||
          !std::equal(n.in, n.in + n.incount, old.in)) return false;
      const int64_t a = old.displacement, b = n.displacement;
      if (a < b + n.nak_source->memory_access_size() &&
          b < a + old.nak_source->memory_access_size()) return false;
      for (unsigned j = 0; j < old.outcount; ++j) {
        unsigned r = old.out[j];
        if (std::find(n.in, n.in + n.incount, r) != n.in + n.incount ||
            std::find(n.out, n.out + n.outcount, r) != n.out + n.outcount)
          return false;
      }
      const auto &dst = old.nak_source->dst();
      if (dst.is_vector()) {
        for (unsigned j = 0; j < dst.get_vect_nelem(); ++j)
          destinations.insert(dst.vec_symbol(j));
      } else if (dst.is_reg()) {
        destinations.insert(dst.get_symbol());
      } else return false;
    }
    for (int i = last.source + 1; i <= n.source; ++i) {
      const auto *p = sites[i].ptx;
      const auto *prev = sites[i - 1].ptx;
      if (p->pc != prev->pc + prev->isize || p->has_pred() ||
          (i != n.source && sites[i].role != "alu")) return false;
      for (unsigned j = 0; j < p->get_num_operands(); ++j)
        if (touches(p->operand_lookup(j), destinations)) return false;
    }
    return true;
  }

  void classify_reads(std::vector<native_instruction> &code) const {
    unsigned start = 0;
    for (unsigned i = 0; i < code.size(); ++i) {
      auto &n = code[i];
      if (!plain_read(n)) {
        start = i + 1;
        continue;
      }
      if (i > start && !extends_reads(code, start, i)) start = i;
      n.read_group = code[start].pc;
    }
  }

  static void set_alu(const cuda_sim *sim, native_instruction &n) {
    const std::string head = n.opcode.substr(0, n.opcode.find('.'));
    static const std::set<std::string> integer = {
        "mov", "r2ur", "prmt", "lea", "bclear", "bmov", "bssy", "bsync", "s2r", "iadd3",  "sel", "lop3", "plop3", "shf",
        "isetp", "imad", "imad64", "flo", "vote", "nop",   "sim"};
    static const std::set<std::string> fp = {"ffma", "fmul", "fadd", "fmnmx", "fsetp", "fset",
                                             "i2f", "f2i"};
    const char *lat = sim->opcode_latency_int,
               *interval = sim->opcode_initiation_int;
    int slot = 0;
    if (fp.count(head)) {
      n.op = SP_OP;
      n.oprnd_type = FP_OP;
      n.sp_op = head == "fmul" ? FP_MUL_OP : FP__OP;
      lat = sim->opcode_latency_fp;
      interval = sim->opcode_initiation_fp;
      slot = head == "ffma" ? 3 : head == "fmul" ? 2 : head == "fmnmx" ? 1 : 0;
    } else if (head == "mufu") {
      n.op = SFU_OP;
      n.oprnd_type = FP_OP;
      n.sp_op = FP__OP;
      lat = sim->opcode_latency_sfu;
      interval = sim->opcode_initiation_sfu;
    } else if (head == "bssy" || head == "bsync") {
      n.op = BRANCH_OP;
    } else if (head == "imad" || head == "imad64") {
      slot = 3;
      n.sp_op = INT_MUL_OP;
    } else if (!integer.count(head)) {
      fail("unsupported SM120 execution unit for " + n.opcode);
    }
    for (int i = 0; i < slot; ++i) {
      lat = std::strchr(lat, ',');
      interval = std::strchr(interval, ',');
      if (!lat || !interval) fail("invalid latency configuration");
      ++lat;
      ++interval;
    }
    if (std::sscanf(lat, "%u", &n.latency) != 1 || !n.latency ||
        std::sscanf(interval, "%u", &n.initiation_interval) != 1 ||
        !n.initiation_interval)
      fail("invalid SM120 execution latency");
  }

  static bool matches(const std::string &role, const std::string &op) {
    if (role == "local_load") return op.find("ld.local.") == 0;
    if (role == "local_store") return op.find("st.local.") == 0;
    if (role == "global_load") return op.find("ld.global.") == 0;
    if (role == "global_atomic") return op.find("atom.") == 0;
    if (role == "global_store") return op.find("st.global.") == 0;
    if (role == "generic_load") return op == "sim.ld.generic";
    if (role == "generic_store") return op == "sim.st.generic";
    if (role == "activemask" && op == "bssy") return true;
    if (role == "vote" || role == "activemask") return op.find("vote.") == 0;
    if (role == "membar") return op.find("membar.") == 0;
    if (role == "bra" || role == "exit") return op == role;
    return op == "sim." + role;
  }

  void read(const core_config *cfg, function_info *entry,
            const registered_module &root,
            std::vector<native_instruction> &code) {
    const auto path = root.directory + ".native/pipeline.nak";
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file, line) || line != VSIM_RT_BUNDLE)
      fail("missing or incompatible SM120 RT NAK bundle " + path);
    std::map<std::string, symbol_table *> tables;
    for (const auto &mod : registered_modules)
      if (mod.second.directory == root.directory)
        tables[mod.second.file] = mod.second.symbols;
    std::set<std::string> seen_files, functions;
    std::vector<const ptx_instruction *> fn;
    unsigned ordinal = 0;
    symbol_table *table = nullptr;
    function_info *current_function = nullptr;
    std::set<int> anchors, annotations, issued_objects;
    std::map<int,std::string> object_opcodes;
    std::set<std::string> expected_roles = {"alu",
                                            "param_load",
                                            "call",
                                            "bra",
                                            "ret",
                                            "exit",
                                            "trap",
                                            "membar",
                                            "vote",
                                            "activemask",
                                            "generic_load",
                                            "generic_store",
                                            "global_load",
                                            "global_atomic",
                                            "global_store",
                                            "local_load",
                                            "local_store",
                                            "rt_traverse",
                                            "rt_release",
                                            "txl",
                                            "image_deref_load",
                                            "image_deref_store"};
    while (std::getline(file, line)) {
      std::istringstream row(line);
      std::string tag, a, b, extra;
      int i, j;
      row >> tag;
      if (tag == "S") {
        if (!(row >> a >> b) || !tables.count(a) ||
            !seen_files.insert(a).second || b.size() != 64 ||
            b.find_first_not_of("0123456789abcdef") != std::string::npos)
          fail("unregistered or invalid NAK stage " + line);
        table = tables.at(a);
        if (row >> extra) {
          if (extra.find_first_not_of("0123456789") != std::string::npos ||
              extra.size() > 3 || std::stoul(extra) < 4 || std::stoul(extra) > 255)
            fail("invalid linked NAK register count " + line);
        }
      } else if (tag == "F") {
        if (!(row >> a >> i) || !table || ordinal != fn.size() ||
            !functions.insert(a).second)
          fail("invalid function " + line);
        const auto *sym = table->lookup(a.c_str());
        if (!sym || !sym->get_pc()) fail("missing registered function " + a);
        auto *func = current_function = sym->get_pc();
        func->ensure_pdom();
        fn.clear();
        ordinal = 0;
        for (auto *p : func->instructions())
          if (!p->is_label()) fn.push_back(p);
        if (i < 0 || fn.size() != unsigned(i))
          fail("function size disagrees for " + a);
      } else if (tag == "P") {
        if (!(row >> i >> a >> b) || i < 0 || unsigned(i) != sites.size() ||
            ordinal >= fn.size() || !expected_roles.count(a))
          fail("invalid source site " + line);
        auto *p = fn[ordinal++];
        if (b != clean(p->get_source()))
          fail("source changed at " + line + " received " + p->get_source());
        rt_site s;
        s.ptx = p;
        s.role = a;
        // A binding may advance several folded PTX scalars in seek().
        // Cut the proof at every effect, including a CALL or control edge.
        s.pure_prefix = a == "alu" && register_only(*p, b) &&
                        (ordinal == 1 || !sites.back().scalar() ||
                         sites.back().pure_prefix);
        if (!by_pc.emplace(p->pc, i).second)
          fail("two sites share a functional PC");
        sites.push_back(s);
      } else if (tag == "J") {
        if (!current_function || !(row >> i) || i < 0 ||
            unsigned(i) != current_function->local_mem_framesize())
          fail("NAK Local frame size differs in " + line);
      } else if (tag == "H") {
        if (!current_function || !(row >> a >> i >> j) || i < 0 || j <= 0)
          fail("invalid Local frame object " + line);
        const auto *local = current_function->get_symtab()->lookup(a.c_str());
        if (!local || local->get_address() != unsigned(i) ||
            local->get_size_in_bytes() != unsigned(j))
          fail("NAK Local object differs from assembled CUDA frame: " + line);
      } else if (tag == "M") {
        if (!(row >> i >> a) || i < 0 || unsigned(i) >= sites.size() ||
            !annotations.insert(i).second ||
            !sites[i].ptx->rt_publication_model() ||
            clean(sites[i].ptx->rt_publication_model()->get_source()) != a)
          fail("invalid publication annotation " + line);
      } else if (tag == "E") {
        if (!(row >> a >> j) || !functions.count(a) ||
            !entries.emplace(a, j).second)
          fail("invalid entry " + line);
      } else if (tag == "A" || tag == "T" || tag == "C") {
        if (!(row >> i) || i < 0 || unsigned(i) >= sites.size())
          fail("invalid source edge " + line);
        auto &s = sites[i];
        if (tag == "C") {
          if (!(row >> s.callee) || s.role != "call" ||
              !functions.count(s.callee))
            fail("invalid call " + line);
        } else {
          if (!(row >> j) || j < 0) fail("invalid edge " + line);
          if (tag == "A")
            s.first = j;
          else {
            if (s.role != "bra" || unsigned(j) >= sites.size())
              fail("invalid branch " + line);
            s.target = j;
          }
        }
      } else if (tag == "V") {
        unsigned stage, part, ordinal;
        if (!(row >> i >> stage >> part >> ordinal >> a) || i < 0 ||
            unsigned(i) >= sites.size() || !sites[i].object.empty())
          fail("invalid NVK object binding " + line);
        sites[i].object = std::to_string(stage) + "/" + std::to_string(part) +
                          "/" + std::to_string(ordinal);
        object_opcodes.emplace(i, a);
      } else if (tag == "N") {
        native_instruction n(cfg);
        if (!(row >> i >> n.source >> n.follow >> n.target >> n.opcode >>
              n.delay >> n.rd >> n.wr >> n.wait >> n.yield_hint >> a >> b) ||
            i < 0 || unsigned(i) != code.size() || i >= 1000000 ||
            n.source < -1 || n.source >= int(sites.size()) || n.rd < -1 ||
            n.wr < -1 || n.rd >= 6 || n.wr >= 6 || n.delay < 0 ||
            n.delay > 15 || n.wait < 0 || n.wait >= 64 ||
            (n.yield_hint != 0 && n.yield_hint != 1))
          fail("invalid NAK issue record " + line);
        if (!(row >> n.address_base >> n.displacement) ||
            (n.address_base != "zero" && n.address_base != "reg" &&
             n.address_base != "cb0" && n.address_base != "-") ||
            (n.address_base == "cb0") != (n.opcode == "ldc.b32"))
          fail("invalid native address binding " + line);
        n.pc = nak_issue_frontend::base + 16 * i;
        regs(a, n.in, n.arch_reg.src, MAX_INPUT_VALUES, n.incount);
        regs(b, n.out, n.arch_reg.dst, MAX_OUTPUT_VALUES, n.outcount);
        n.num_regs = n.num_operands = n.incount;
        const auto *s = n.source < 0 ? nullptr : &sites[n.source];
        n.independent_of_ack = s && s->pure_prefix && n.opcode.find("sim.") != 0;
        if (s && !s->object.empty() &&
            (object_opcodes.at(n.source) != n.opcode || !issued_objects.insert(n.source).second))
          fail("NVK instruction differs from bound shader object " + line);
        if (n.address_base == "cb0") {
          const int off = n.displacement;
          const bool grid = off == 0x10 || off == 0x14;
          const bool param = off >= 0x100 && off < 0x110 && !(off & 3);
          if (n.incount || n.outcount != 1 || n.wr < 0 ||
              !(grid || param) || (grid && (!s || s->role != "alu")) ||
              (param && s && s->role != "param_load"))
            fail("invalid RT launch constant " + line);
          n.bind_constant_word();
          n.root_offset = off;
          n.independent_of_ack = false;
        } else if (s && !s->scalar()) {
          if (!matches(s->role, n.opcode) || !anchors.insert(n.source).second)
            fail("effect mismatch " + line);
          const auto *p = s->ptx;
          const bool memory =
              n.opcode.find("ld.") == 0 || n.opcode.find("st.") == 0 ||
              n.opcode.find("atom.") == 0;
          if ((s->role == "global_atomic") != (p->get_opcode() == ATOM_OP))
            fail("invalid atomic source " + line);
          if (memory != (n.address_base != "-"))
            fail("missing native address expression " + line);
          if (memory) {
            const auto &operand =
                p->get_opcode() == ST_OP ? p->dst() : p->src1();
            const auto *symbol = operand.get_symbol();
            const bool dynamic = symbol && symbol->type()->get_key().is_reg();
            const int64_t expected =
                operand.get_addr_offset() +
                (dynamic ? 0 : int64_t(symbol->get_address()));
            if ((n.address_base == "reg") != dynamic ||
                expected != n.displacement)
              fail(
                  "NAK address base or displacement differs from CUDA at "
                  "site " +
                  std::to_string(n.source));
          }
          n.nak_source = p;
          n.op = p->op;
          n.rt_subop = p->rt_subop;
          n.memory_op = p->memory_op;
          n.mem_op = p->mem_op;
          n.space = p->space;
          n.data_size = p->data_size;
          n.cache_op = p->cache_op;
          if (s->role == "vote" || s->role == "activemask")
            set_alu(cfg->gpgpu_ctx->func_sim, n);
        } else {
          if (n.opcode.find("sim.") == 0 && n.opcode != "sim.local_ptr" &&
              n.opcode != "sim.call_arg.0")
            fail("unbound service " + line);
          set_alu(cfg->gpgpu_ctx->func_sim, n);
        }
        code.push_back(n);
      } else
        fail("invalid NAK bundle record " + line);
      if (row >> extra) fail("extra NAK bundle field " + line);
    }
    if (issued_objects.size() != object_opcodes.size()) fail("missing linked shader objects");
    if (!file.eof() || ordinal != fn.size() ||
        seen_files.size() != tables.size() ||
        functions.size() != entries.size() || !entries.count(entry->get_name()))
      fail("incomplete RT NAK bundle");
    for (size_t i = 0; i < sites.size(); ++i) {
      auto &s = sites[i];
      if (s.first >= 0) origins.emplace(pc(s.first), s.ptx->pc);
      if (s.first >= int(code.size()) ||
          (s.first >= 0 && !s.scalar() && !anchors.count(i)) ||
          (bool(s.ptx->rt_publication_model()) != bool(annotations.count(i))))
        fail("unbound RT site " + std::to_string(i));
    }
    for (auto &n : code)
      if (n.follow < -1 || n.follow >= int(code.size()) || n.target < -1 ||
          n.target >= int(code.size()))
        fail("out-of-range native control edge");
    for (const auto &e : entries)
      if (e.second < 0 || e.second >= int(code.size()))
        fail("invalid entry " + e.first);
    classify_reads(code);
    start = entries.at(entry->get_name());
  }

  static address_type pc(int index) {
    if (index < 0) fail("missing native successor");
    return nak_issue_frontend::base + 16 * unsigned(index);
  }
  address_type translate(address_type ptx) const {
    auto i = by_pc.find(ptx);
    if (i == by_pc.end())
      fail("functional PC is outside linked shaders " + std::to_string(ptx));
    return pc(sites[i->second].first);
  }
  // Folded scalar operations have no native issue slot. Advance their CUDA
  // values only within the current function, stopping at every observable site.
  void seek(ptx_thread_info &lane, unsigned l, const warp_inst_t &issued,
            unsigned long long cycle, const rt_site &dest) const {
    while (lane.get_pc() != dest.ptx->pc) {
      const auto it = by_pc.find(lane.get_pc());
      if (lane.is_done() || it == by_pc.end() || !sites[it->second].scalar())
        fail("lost event before " + std::to_string(dest.ptx->pc) + " at PTX " +
             std::to_string(lane.get_pc()));
      auto *src = sites[it->second].ptx;
      warp_inst_t shadow = *src;
      shadow.issue(issued.get_active_mask(), issued.warp_id(), cycle,
                   issued.dynamic_warp_id(), issued.get_schd_id(),
                   issued.get_uid());
      lane.ptx_exec_inst(shadow, l);
      if (lane.get_pc() != src->pc + src->isize)
        fail("scalar CUDA binding changed control flow");
    }
  }
  void execute(const native_instruction &n, warp_inst_t &inst,
               ptx_thread_info **lanes, simt_stack &stack,
               unsigned long long cycle, bool trace, unsigned sid, unsigned kernel_id) {
    const auto mask = inst.get_active_mask();
    simt_mask_t done;
    addr_vector_t next(32, 0);
    auto join = address_type(-1);
    auto *s = n.source < 0 ? nullptr : &sites[n.source];
    // Each CUDA thread owns a copy of a uniform register. R2UR reads
    // the first active lane even if the other input lanes differ.
    const bool broadcast = s && !s->object.empty() && n.opcode == "r2ur";
    ptx_reg_t uniform_value;
    bool have_uniform_value = false;
    std::array<uint64_t, 32> memory_addresses{};
    if (n.kind == action::root_load) {
      // Each SM120 LDC goes through the constant path at its CB0 byte
      // offset. Only the bound scalar site below publishes a CUDA value.
      for (unsigned l = 0; l < 32; ++l)
        if (mask.test(l)) inst.set_addr(l, n.root_offset);
    } else if (n.address_base != "-") {
      const auto *p = s->ptx;
      const auto &operand = p->get_opcode() == ST_OP ? p->dst() : p->src1();
      const bool local = p->get_space() == local_space;
      for (unsigned l = 0; l < 32; ++l) {
        if (!mask.test(l)) continue;
        auto &t = *lanes[l];
        seek(t, l, inst, cycle, *s);
        if (!t.predicate_allows(p)) continue;
        uint64_t base =
            n.address_base == "zero" ? 0 : t.get_reg(operand.get_symbol()).u64;
        uint64_t address = base + int64_t(n.displacement);
        uint64_t expected =
            t.get_operand_value(operand, p->dst(), p->get_type(), &t, 0).u64;
        if (address != expected)
          fail("NAK effective address mismatch before memory issue at site " +
               std::to_string(n.source));
        memory_addresses[l] =
            address + (local ? t.get_local_mem_stack_pointer() : 0);
      }
    }
    for (unsigned l = 0; l < 32; ++l) {
      if (!mask.test(l)) continue;
      auto &t = *lanes[l];
      int successor = n.follow;
      auto &calls = frames.at(inst.warp_id())[l];
      if (n.opcode == "sim.call_arg.0") {
        if (calls.empty() ||
            t.get_reg(t.func_info()->get_arg(0)).u64 != calls.back().argument)
          fail("NAK callee parameter differs from CALL argument");
      }
      if (s) {
        seek(t, l, inst, cycle, *s);
        const auto *p = s->ptx;
        if (s->scalar()) {
          warp_inst_t shadow = *p;
          shadow.issue(mask, inst.warp_id(), cycle, inst.dynamic_warp_id(),
                       inst.get_schd_id(), inst.get_uid());
          t.ptx_exec_inst(shadow, l);
          if (broadcast) {
            if (p->get_opcode() != MOV_OP) fail("invalid R2UR value binding");
            const symbol *dst = p->dst().get_symbol();
            if (!have_uniform_value) {
              uniform_value = t.get_reg(dst);
              have_uniform_value = true;
            } else {
              t.set_reg(dst, uniform_value);
            }
          }
        } else {
          const bool enabled = t.predicate_allows(p);
          if (s->role == "vote" && p->get_num_operands() == 3 &&
              t.get_operand_value(p->operand_lookup(2), p->dst(), p->get_type(),
                                  &t, 1)
                      .u32 != mask.to_ulong())
            fail(
                "vote.sync requires a converged member mask in this SM120 "
                "frontend");
          if (s->role == "bra" && p->has_pred()) {
            auto r = p->reconvergence_pc;
            if (r == RECONVERGE_RETURN_PC) r = t.get_return_PC();
            if (r != address_type(-1) && r != 0) join = translate(r);
          }
          const auto caller_base = t.get_local_mem_stack_pointer();
          auto *caller = t.func_info();
          const uint64_t argument =
              s->role == "call" && enabled
                  ? t.get_reg(p->operand_lookup(1).get_symbol()).u64
                  : 0;
          inst.pc = p->pc;
          t.ptx_exec_inst(inst, l);
          inst.pc = n.pc;
          if (enabled && n.address_base != "-" &&
              inst.get_addr(l) != memory_addresses[l])
            fail(
                "functional memory request disagrees with NAK address at "
                "site " +
                std::to_string(n.source));
          if (s->role == "bra" && enabled) {
            if (s->target < 0 || t.get_pc() != sites[s->target].ptx->pc)
              fail("NAK branch target disagrees with CUDA");
            successor = n.target;
          } else if (s->role == "call" && enabled) {
            if (t.func_info()->get_name() != s->callee ||
                t.get_pc() != t.func_info()->get_start_PC())
              fail("wrong NAK call target");
            const auto frame_base = t.get_local_mem_stack_pointer();
            if (frame_base != caller_base + caller->local_mem_framesize() ||
                n.follow < 0)
              fail("NAK CALL frame base disagrees with CUDA");
            calls.push_back({unsigned(p->pc + p->isize), unsigned(n.follow),
                             caller_base, frame_base, argument});
            successor = entries.at(s->callee);
          } else if (s->role == "ret" && enabled && !t.is_done()) {
            if (calls.empty()) fail("NAK return stack underflow");
            const auto &frame = calls.back();
            if (caller_base != frame.callee_base ||
                t.get_local_mem_stack_pointer() != frame.caller_base ||
                t.get_pc() != frame.return_ptx)
              fail("NAK return PC or Local frame disagrees with CUDA");
            successor = frame.return_native;
            calls.pop_back();
          } else if (!t.is_done() && t.get_pc() != p->pc + p->isize)
            fail("unexpected CUDA control change");
        }
        if (t.is_done()) {
          if (!calls.empty()) fail("exit with live NAK frames");
          done.set(l);
          continue;
        }
      }
      next[l] = pc(successor);
    }
    stack.update(done, next, join, inst.op, n.isize, n.pc,
                 s && s->ptx->has_pred());
    if (trace)
      std::fprintf(nak_trace_stream(),
                   "NAK_ISSUE sm=%u warp=%u uid=%u pc=%04llx op=%s mask=%08lx "
                   "cycle=%llu site=%d role=%s effect_mask=%08lx object=%s kernel=%u\n",
                   sid, inst.dynamic_warp_id(), inst.get_uid(),
                   n.pc - nak_issue_frontend::base, n.opcode.c_str(),
                   mask.to_ulong(), cycle, n.source, s ? s->role.c_str() : "-",
                   inst.get_active_mask().to_ulong(), s && !s->object.empty() ? s->object.c_str() : "-", kernel_id);
  }
};
