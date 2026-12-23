// Link a frozen resident RT pipeline to NAK's post-allocation block stream.
// The compiler owns physical instructions. Source sites specify bindings,
// control flow and ABI side effects, never instruction order.
#include "include/vsim_rt_target.h"
#include <openssl/sha.h>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using Json = nlohmann::ordered_json;
using std::string;
using std::to_string;
namespace fs = std::filesystem;

void check(bool ok, const string &reason) {
  if (!ok) throw std::runtime_error(reason);
}

int number(const string &token) {
  int value = 0;
  auto end = token.data() + token.size();
  auto result = std::from_chars(token.data(), end, value);
  check(result.ec == std::errc() && result.ptr == end,
        "invalid integer " + token);
  return value;
}

string compact(string s) {
  s.erase(std::remove_if(s.begin(), s.end(),
                         [](unsigned char c) { return std::isspace(c); }),
          s.end());
  while (!s.empty() && s.back() == ';') s.pop_back();
  return s;
}

void write_file(const fs::path &path, const string &data) {
  std::ofstream file;
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.open(path, std::ios::binary);
  file << data;
  file.close();
}

string digest(const string &bytes) {
  unsigned char h[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(),
         h);
  std::ostringstream hex;
  for (auto b : h)
    hex << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
  return hex.str();
}

// Fill instruction slots from typed operands. Never copy the archived PTX
// blindly: its normalized text and digest bind every effect to CUDA-Sim.
string emit_ptx(Json &stage) {
  const auto &layout = stage.at("ptx_layout");
  size_t index = 0;
  string text;
  for (auto &fn : stage.at("functions")) {
    for (auto &op : fn.at("ops")) {
      string pred = op.at("pred"), line;
      if (!pred.empty()) line = "@" + pred + " ";
      line += op.at("op").get<string>();
      bool first = true;
      for (const string arg : op.at("args")) {
        line += first ? " " : ", ";
        line += arg;
        first = false;
      }
      line += ';';
      check(op.value("text", line) == line,
            "functional binding mismatch at site " + op.at("site").dump());
      op["text"] = line;
      text += layout.at(index++).get<string>() + line;
    }
  }
  check(index + 1 == layout.size(), "invalid PTX layout");
  text += layout.at(index).get<string>();
  check(text.rfind(".version 8.7\n.target sm_120\n.address_size 64\n", 0) == 0,
        "expected SM120 functional PTX");
  string hash = digest(text);
  check(stage.value("sha256", hash) == hash, "PTX hash mismatch");
  stage["sha256"] = hash;
  return text;
}

struct Instruction {
  string row, opcode, base;
  int displacement;
};

struct Block {
  string function;
  int node, site, fall, taken;
  int first = -1, imported = -1;
  std::vector<Instruction> code;
};

struct Function {
  const Json *source;
  string file;
  int gprs = 0, reserved = 0, extent = 0;
  std::set<string> calls;
  std::map<int, size_t> blocks;
};

string anchor(const Json &op) {
  static const std::map<string, string> names = {
      {"generic_load", "sim.ld.generic"},
      {"generic_store", "sim.st.generic"},
      {"call", "sim.call"},
      {"ret", "sim.ret"},
      {"trap", "sim.trap"},
      {"bra", "bra"},
      {"exit", "exit"},
      {"rt_traverse", "sim.rt_traverse"},
      {"rt_release", "sim.rt_release"},
      {"image_deref_load", "sim.image_deref_load"},
      {"image_deref_store", "sim.image_deref_store"},
      {"txl", "sim.txl"},
      {"vote", "vote."},
      {"activemask", "vote."},
      {"membar", "membar."},
      {"local_load", "ld.local."},
      {"local_store", "st.local."},
      {"global_load", "ld.global."},
      {"global_atomic", "atom."},
      {"global_store", "st.global."}};
  string role = op.at("role");
  if (role == "activemask" && op.contains("nvk_object")) return "bssy";
  auto found = names.find(role);
  return found == names.end() ? "" : found->second;
}

bool is_control(const string &role) {
  return role == "bra" || role == "ret" || role == "trap" || role == "exit";
}

// SM120 materializes a 64-bit launch parameter with two word loads.
// Verify both halves, including the instruction without a CUDA effect.
void check_constants(const Json &op, const Block &b) {
  static const std::map<string, std::vector<int>> words = {
      {"[__rt_launch_descriptor]", {0x100, 0x104}},
      {"[__vulkan_descriptor_table]", {0x108, 0x10c}},
      {"%nctaid.x", {0x10}}, {"%nctaid.y", {0x14}}};
  std::vector<int> offsets;
  for (const auto &ins : b.code)
    if (ins.base == "cb0") offsets.push_back(ins.displacement);
  if (offsets.empty() && op.at("role") != "param_load") return;
  const auto arg = op.at("args").at(1).get<string>();
  const auto expected = words.find(arg);
  check(expected != words.end() && offsets == expected->second &&
            op.at("op") == (offsets.size() == 2 ? "ld.param.u64" : "mov.u32"),
        "constant buffer displacement differs at site " + to_string(b.site));
}

void check_address(const Json &fn, const Json &op, const Instruction &ins) {
  bool load = ins.opcode.find("ld.") == 0 || ins.opcode.find("atom.") == 0;
  if (!load && ins.opcode.find("st.") != 0) return;
  string operand = compact(op.at("args").at(load ? 1 : 0));
  check(operand.size() >= 3 && operand.front() == '[' && operand.back() == ']',
        "invalid memory operand");
  operand = operand.substr(1, operand.size() - 2);
  size_t sep = operand.find_first_of("+-");
  string base = operand.substr(0, sep);
  long long delta = 0;
  if (sep != string::npos) {
    size_t len = 0;
    delta = std::stoll(operand.substr(sep), &len, 0);
    check(
        sep + len == operand.size() && delta >= INT32_MIN && delta <= INT32_MAX,
        "invalid memory offset");
  }
  const auto &offsets = fn.at("local_offsets");
  check(!base.empty() &&
            ins.base == (offsets.contains(base) ? "zero" : "reg") &&
            delta + offsets.value(base, 0) == ins.displacement,
        "native memory displacement differs at site " + op.at("site").dump());
}

class Linker {
  Json &ir;
  std::map<string, Function> functions;
  std::vector<string> order;
  std::vector<Block> blocks;
  std::map<int, Json> receipts;
  std::map<string, string> listings, modules;
  int pc = 0;

  const Json &operation(const Block &b) const {
    const Json &op = functions.at(b.function).source->at("ops").at(b.node - 1);
    check(op.at("site") == b.site, "block source mismatch in " + b.function);
    return op;
  }

  string origin(const Json &ref) const {
    check(ref.size() == 3, "invalid object reference");
    return ir.at("nvk_sources")
        .at(ref.at(0).dump())
        .at("parts")
        .at(ref.at(1).get<size_t>())
        .at("ops")
        .at(ref.at(2).get<size_t>());
  }

  void init() {
    check(ir.at("format") == "vsim-rtir-2", "expected typed RTIR");
    check(ir.at("target_sm") == VSIM_RT_SM, "expected SM120 RTIR");
    for (const auto &stage : ir.at("nvk_sources"))
      check(stage.at("sm") == VSIM_RT_SM, "mixed NAK shader targets");
    std::set<int> sites;
    for (auto &stage : ir.at("stages")) {
      string file = stage.at("file");
      check(fs::path(file).filename() == file &&
                fs::path(file).extension() == ".ptx" &&
                file != "pipeline.ptx" && !modules.count(file),
            "invalid PTX module name");
      modules[file] = emit_ptx(stage);
      for (auto &[name, fn] : stage.at("functions").items()) {
        check(!functions.count(name), "duplicate function " + name);
        order.push_back(name);
        auto &f = functions[name];
        f.source = &fn;
        f.file = file;
        for (auto &op : fn.at("ops")) {
          int site = op.at("site");
          check(site >= 0 && sites.insert(site).second,
                "invalid or duplicate site");
          if (!op.contains("nvk_image")) continue;
          static const std::map<string, string> service = {
              {"image_deref_load", "sim.vsim_image_load"},
              {"image_deref_store", "sim.vsim_image_store"},
              {"txl", "sim.vsim_texture_lod"}};
          string expected = service.at(op.at("role").get<string>());
          string got = origin(op.at("nvk_image"));
          check(got == expected || got.find(expected + ".") == 0,
                "invalid NVK image origin");
        }
      }
    }
    check(!functions.empty(), "empty RT pipeline");
  }

  void parse(const fs::path &physical) {
    std::ifstream input(physical);
    string line;
    check(std::getline(input, line) && line == "NVK-RT 2 sm=120",
          "expected SM120 NVK RT ABI v2");
    while (std::getline(input, line)) {
      size_t pos = line.find('\t');
      string row = line.substr(0, pos);
      std::istringstream fields(row);
      std::vector<string> v;
      for (string token; fields >> token;) v.push_back(token);
      check(!v.empty(), "empty physical record");
      if (v[0] == "R" && v.size() == 4) {
        auto &f = functions.at(v[1]);
        int used = number(v[2]), reserve = number(v[3]);
        check(!f.gprs && used > 0 && reserve >= 0 && used <= 255 - reserve,
              "invalid register allocation");
        f.gprs = used;
        f.reserved = reserve;
      } else if (v[0] == "G" && v.size() == 6) {
        auto &f = functions.at(v[1]);
        int node = number(v[2]);
        check(
            node >= 0 && f.gprs && f.blocks.emplace(node, blocks.size()).second,
            "invalid block " + row);
        blocks.push_back(
            {v[1], node, number(v[3]), number(v[4]), number(v[5]), -1, -1, {}});
        auto &b = blocks.back();
        if (b.site >= 0 && operation(b).at("role") == "call")
          f.calls.insert(operation(b).at("args").at(0).get<string>());
        listings[f.file] += v[1] + " L" + v[2] + "  ; site=" + v[3] +
                            " fall=" + v[4] + " taken=" + v[5] + "\n";
      } else if (v[0] == "O" && v.size() == 3 && !blocks.empty()) {
        auto &b = blocks.back();
        int id = number(v[1]);
        check(id >= 0 && id == b.site && !receipts.count(id),
              "invalid shader receipt");
        const Json &ref = operation(b).at("nvk_object");
        string opcode = origin(ref);
        check(v[2] == (opcode == "exit" ? "bra" : opcode),
              "imported opcode mismatch");
        receipts[id] = Json::array({id, ref.at(0), ref.at(1), ref.at(2), v[2]});
        b.imported = int(b.code.size());
      } else if (v[0] == "I" && v.size() == 11 && pos != string::npos &&
                 !blocks.empty()) {
        auto &b = blocks.back();
        auto &f = functions.at(b.function);
        size_t begin = line.find_first_not_of(" \t", pos);
        check(begin != string::npos, "missing assembly");
        listings[f.file] +=
            "    " +
            line.substr(begin, line.find_last_not_of(" \t") - begin + 1) + "\n";
        if (b.first < 0) b.first = pc;
        if (b.imported == int(b.code.size()))
          check(receipts.at(b.site).at(4) == v[1], "wrong receipt position");
        check((v[1] == "ldc.b32") == (v[9] == "cb0") &&
                  (v[9] != "cb0" || b.site >= 0),
              "invalid constant buffer binding");
        b.code.push_back({row.substr(2), v[1], v[9], number(v[10])});
        ++pc;
        std::istringstream regs(v[7] + "," + v[8]);
        for (string r; std::getline(regs, r, ',');) {
          if (r.size() < 2 || r.front() != 'r' || !std::isdigit(r[1])) continue;
          int reg = number(r.substr(1));
          check(reg >= 0 && reg < f.gprs,
                "physical register exceeds allocation");
          f.extent = std::max(f.extent, reg + 1);
        }
      } else
        throw std::runtime_error("bad physical NAK record " + row);
    }
    check(input.eof() && !receipts.empty(), "incomplete NAK input");
  }

  // Allocator copies can split edges. Validate source successors ignoring
  // these copies, but retain their PCs in the executable control graph.
  int walk(const Function &f, int node, bool to_pc) const {
    size_t steps = 0;
    while (node >= 0) {
      check(++steps <= f.blocks.size(), "cycle in allocator or empty edges");
      const auto &b = blocks.at(f.blocks.at(node));
      if (to_pc ? b.first >= 0 : b.site >= 0) return to_pc ? b.first : b.node;
      check(b.taken == -1, "unexpected conditional edge");
      node = b.fall;
    }
    return -1;
  }

  void verify(const Function &f) const {
    const auto &ops = f.source->at("ops");
    check(walk(f, 0, false) == 1, "invalid function entry");
    std::set<int> seen;
    std::vector<int> todo{1};
    while (!todo.empty()) {
      int node = todo.back();
      todo.pop_back();
      if (!seen.insert(node).second) continue;
      const auto &b = blocks.at(f.blocks.at(node));
      const auto &op = operation(b);
      string role = op.at("role");
      int fall = node < int(ops.size()) ? node + 1 : -1;
      if (op.at("pred") == "" && is_control(role)) fall = -1;
      int taken = -1;
      if (role == "bra")
        taken = 1 + f.source->at("labels")
                        .at(op.at("args").at(0).get<string>())
                        .get<int>();
      check(walk(f, b.fall, false) == fall && walk(f, b.taken, false) == taken,
            "control edge mismatch at site " + to_string(b.site));
      for (int next : {fall, taken})
        if (next >= 0) todo.push_back(next);
    }
    for (auto [node, index] : f.blocks)
      check(blocks[index].site < 0 || seen.count(node),
            "unreachable source block");
  }

  int budget(const string &entry, Json &resources, const string &file) const {
    int regs = 4;
    std::vector<string> todo{entry};
    std::set<string> visited;
    while (!todo.empty()) {
      string name = todo.back();
      todo.pop_back();
      if (!visited.insert(name).second) continue;
      const auto &f = functions.at(name);
      check(f.gprs > 0, "missing NAK allocation");
      regs = std::max(regs, f.gprs + f.reserved);
      todo.insert(todo.end(), f.calls.begin(), f.calls.end());
    }
    resources["stages"][file] = {
        {"entry", entry}, {"reachable", visited}, {"registers", regs}};
    return regs;
  }

  void declarations(std::ostream &out, Json &resources) const {
    resources["functions"] = Json::object();
    resources["stages"] = Json::object();
    for (const auto &stage : ir.at("stages")) {
      string file = stage.at("file"), entry;
      for (auto &[name, fn] : stage.at("functions").items()) {
        if (fn.at("kind") == "entry") {
          check(entry.empty(), "ambiguous entry in " + file);
          entry = name;
        }
      }
      out << "S " << file << " " << stage.at("sha256").get<string>() << " "
          << budget(entry, resources, file) << "\n";
      for (auto &[name, fn] : stage.at("functions").items()) {
        const auto &f = functions.at(name);
        resources["functions"][name] = {{"allocated_gprs", f.gprs},
                                        {"reserved_gprs", f.reserved},
                                        {"used_gpr_extent", f.extent}};
        out << "F " << name << " " << fn.at("ops").size() << "\nJ "
            << fn.at("frame_bytes") << "\n";
        for (auto &[symbol, offset] : fn.at("local_offsets").items())
          out << "H " << symbol << " " << offset << " "
              << fn.at("local").at(symbol).at(1) << "\n";
        std::map<int, string> annotations;
        for (auto &a : fn.at("annotations"))
          annotations.emplace(a.at("after").get<int>(), compact(a.at("text")));
        int i = 0;
        for (const auto &op : fn.at("ops")) {
          out << "P " << op.at("site") << " " << op.at("role").get<string>()
              << " " << compact(op.at("text")) << "\n";
          if (annotations.count(i))
            out << "M " << op.at("site") << " " << annotations.at(i) << "\n";
          ++i;
        }
      }
    }
  }

  void bind(const Block &b, std::ostream &sites, std::ostream &code) const {
    const auto &f = functions.at(b.function);
    string role, want;
    if (b.site >= 0) {
      const auto &op = operation(b);
      check(op.contains("nvk_object") == bool(receipts.count(b.site)) &&
                b.imported < int(b.code.size()),
            "lost shader instruction at " + to_string(b.site));
      role = op.at("role");
      want = anchor(op);
      check_constants(op, b);
      sites << "A " << b.site << " " << walk(f, b.node, true) << "\n";
      if (role == "bra") {
        auto label = op.at("args").at(0).get<string>();
        size_t dest = f.source->at("labels").at(label);
        sites << "T " << b.site << " "
              << f.source->at("ops").at(dest).at("site") << "\n";
      }
      if (role == "call")
        sites << "C " << b.site << " " << op.at("args").at(0).get<string>()
              << "\n";
    }
    int anchors = 0;
    for (int j = 0; j < int(b.code.size()); ++j) {
      const auto &ins = b.code[j];
      bool last = j + 1 == int(b.code.size());
      bool effect =
          !want.empty() && (want.back() == '.' ? ins.opcode.find(want) == 0
                                               : ins.opcode == want);
      if (effect) {
        ++anchors;
        check(b.imported < 0 || b.imported == j, "imported effect moved");
        // A predicated trap has a fall-through path. NAK may place phi
        // copies for that path after the trap in the same physical block.
        const bool trap_copies =
            role == "trap" && operation(b).at("pred") != "" && b.fall >= 0 &&
            b.taken < 0 && std::all_of(b.code.begin() + j + 1, b.code.end(),
                                      [](const Instruction &i) { return i.opcode == "mov"; });
        check(last || trap_copies || (!is_control(role) && role != "call"),
              "instruction after control transfer at " + to_string(b.site));
        check_address(*f.source, operation(b), ins);
      }
      int index = b.first + j;
      bool bind = b.imported >= 0 ? b.imported == j
                                  : (effect || (want.empty() && last));
      int next = last ? walk(f, b.fall, true) : index + 1;
      int target = effect && role == "bra" ? walk(f, b.taken, true) : -1;
      code << "N " << index << " " << (bind ? b.site : -1) << " " << next << " "
           << target << " " << ins.row << "\n";
    }
    check(want.empty() || anchors == 1,
          "ambiguous or missing " + role + " at " + to_string(b.site));
  }

 public:
  explicit Linker(Json &program) : ir(program) {}
  void run(const fs::path &physical, const fs::path &dir) {
    init();
    parse(physical);
    std::ostringstream bundle, code;
    bundle << VSIM_RT_BUNDLE << "\n";
    Json resources, links = Json::array();
    declarations(bundle, resources);
    for (const auto &[site, receipt] : receipts) {
      links.push_back(receipt);
      bundle << "V " << site << " " << receipt.at(1) << " " << receipt.at(2)
             << " " << receipt.at(3) << " " << receipt.at(4).get<string>()
             << "\n";
    }
    for (const string &name : order) {
      const auto &f = functions.at(name);
      verify(f);
      bundle << "E " << name << " " << walk(f, 0, true) << "\n";
    }
    for (const auto &block : blocks) bind(block, bundle, code);
    ir["nak_registers"] = std::move(resources);
    ir["nvk_link"] = std::move(links);
    // The caller owns a private staging directory. Publish only after
    // validating every module and all cross-function references.
    for (auto &[name, bytes] : modules) {
      write_file(dir / name, bytes);
      write_file(dir / fs::path(name).replace_extension(".nak"),
                 listings.at(name));
    }
    write_file(dir / "pipeline.rtir", ir.dump(-1, ' ', true) + "\n");
    write_file(dir / "pipeline.nak", bundle.str() + code.str());
    std::cerr << "NVK_SIM_LINK functions=" << functions.size()
              << " instructions=" << pc << "\n";
  }
};
}  // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 4,
          "usage: nvk-vsim-link lowering.rtir physical.nak staging-dir");
    std::ifstream stream(argv[1]);
    Json program = Json::parse(stream);
    Linker(program).run(argv[2], argv[3]);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "NVK_SIM_LINK_ERROR " << e.what() << "\n";
    return 1;
  }
}
