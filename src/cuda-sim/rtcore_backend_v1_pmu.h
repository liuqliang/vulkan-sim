#ifndef RTCORE_BACKEND_V1_PMU_H
#define RTCORE_BACKEND_V1_PMU_H

#include "rtcore_backend_v1_config.h"
#include <array>
#include <cstdint>
#include <limits>

namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// O/M only. Callers supply facts from REAL handshakes/holders. This module
// never calls a selector, endpoint, functional reader or resource allocator.
enum relation : uint8_t { Single, And, Or, Mixed, RelationCount };
enum family : uint8_t { Exec, Private, Memory, Transfer, Control, Boundary, Admission };
enum leaf : uint8_t {
  NumericService, NumericII, ProceduralDecodeService, LocalPostService,
  ComplexService, ExecPort,
  PrivateReadService, PrivateWriteService, PrivateRWPort, SharedService, SharedBankPort,
  MemInputPort, MemExportPort, CacheAcceptLimit, MemoryReturnService, ReturnPort, MemoryOpaque,
  ResultCapturePort, ComplexInputPort,
  ControlService, SuccessorInstall,
  BoundaryService, LaneInstallPort, WarpHandoffPort, SMAcceptWait,
  InitializationService, AdmissionPort, LeafCount
};
enum terminal : uint8_t { Service, Port, Opaque, TerminalCount };
enum unknown : uint8_t { HookMissing=1, UnknownProvider=2, Budget=4, DependencyCycle=8, Depth=16 };
inline const char *leaf_name(leaf value) {
  static const char *const names[]={
    "NUMERIC_SERVICE","NUMERIC_II","PROCEDURAL_DECODE_SERVICE","LOCAL_POST_SERVICE",
    "COMPLEX_SERVICE","EXEC_PORT","PRIVATE_READ_SERVICE","PRIVATE_WRITE_SERVICE",
    "PRIVATE_RW_PORT","SHARED_SERVICE","SHARED_BANK_PORT","MEM_INPUT_PORT",
    "MEM_EXPORT_PORT","CACHE_ACCEPT_LIMIT","MEMORY_RETURN_SERVICE","RETURN_PORT",
    "MEMORY_OPAQUE","RESULT_CAPTURE_PORT","COMPLEX_INPUT_PORT","CONTROL_SERVICE",
    "SUCCESSOR_INSTALL","BOUNDARY_SERVICE","LANE_INSTALL_PORT","WARP_HANDOFF_PORT",
    "SM_ACCEPT_WAIT","INITIALIZATION_SERVICE","ADMISSION_PORT"};
  static_assert(sizeof(names)/sizeof(names[0])==LeafCount,"leaf dictionary changed");
  return value<LeafCount ? names[value] : "INVALID";
}
inline family leaf_family(leaf l) {
  return l<=ExecPort ? Exec : l<=SharedBankPort ? Private :
         l<=MemoryOpaque ? Memory : l<=ComplexInputPort ? Transfer :
         l<=SuccessorInstall ? Control : l<=SMAcceptWait ? Boundary : Admission;
}
struct diagnosis {
  uint8_t families=0, missing=0, terminals=0;
  relation relationship=Single;
  uint64_t leaves=0;
  unsigned height=0;
  bool complete() const { return missing==0 && families!=0; }
};

// Bounded per-owner, per-cycle memoized dependency DAG. Resource IDs/keys and
// edges are software observations, not additional hardware tags/registers.
class graph {
 public:
  static constexpr unsigned max_nodes=4096, max_edges=16384, max_depth=32;
  using id=uint16_t;
  static constexpr id none=0xffff;
  explicit graph(unsigned nodes=max_nodes,unsigned edges=max_edges,unsigned depth=max_depth)
      : node_limit_(nodes<=max_nodes ? nodes : max_nodes),
        edge_limit_(edges<=max_edges ? edges : max_edges),
        depth_limit_(depth<=max_depth ? depth : max_depth) {}
  bool begin_cycle(uint64_t cycle) {
    if (started_ && cycle<=cycle_) return false;
    cycle_=cycle;count_=edge_count_=0;walk_calls_=0;truncated_=frozen_=false;started_=true;
    return true;
  }
  id holder(uint64_t key,relation release) {
    if (release!=And && release!=Or) return none;
    return insert(key,release,-1,Service,0);
  }
  id endpoint(uint64_t key,leaf reason,terminal kind) {
    if (reason>=LeafCount || kind>=TerminalCount) return none;
    return insert(key,Single,reason,kind,0);
  }
  id unobserved(uint64_t key,uint8_t why) {
    if (!why || (why & ~uint8_t{31})) return none;
    return insert(key,Single,-1,Service,why);
  }
  bool depends(id parent,id child) {
    if (!started_ || parent>=count_ || nodes_[parent].reason>=0 || nodes_[parent].missing ||
        nodes_[parent].release==Single) return false;
    // Duplicate references to the SAME holder do not create extra population.
    for (id e=nodes_[parent].first;e!=none;e=edges_[e].next)
      if (edges_[e].child==child) return true;
    if (frozen_) return false;
    if (edge_count_>=edge_limit_) {nodes_[parent].missing|=Budget;truncated_=true;return false;}
    edges_[edge_count_]={child,nodes_[parent].first};
    nodes_[parent].first=id(edge_count_++);return true;
  }
  diagnosis trace(id root) { frozen_=true;return walk(root,0); }
  unsigned diagnostic_target(unsigned ordinal) const {
    return unsigned((cycle_%TargetCount+ordinal%TargetCount)%TargetCount);
  }
  unsigned nodes() const {return count_;}
  unsigned edges() const {return edge_count_;}
  bool truncated() const {return truncated_;}
  uint64_t diagnostic_visits() const {return walk_calls_;}
  uint64_t cycle() const {return cycle_;}
 private:
  struct node {
    uint64_t key=0;
    relation release=Single;
    int reason=-1;
    terminal kind=Service;
    uint8_t missing=0,color=0;
    unsigned depth_failed=std::numeric_limits<unsigned>::max();
    id first=none;
    diagnosis memo{};
  };
  struct edge {id child=none,next=none;};
  std::array<node,max_nodes> nodes_{};
  std::array<edge,max_edges> edges_{};
  unsigned count_=0,edge_count_=0,node_limit_,edge_limit_,depth_limit_;
  uint64_t cycle_=0,walk_calls_=0;
  bool truncated_=false,frozen_=false,started_=false;
  id insert(uint64_t key,relation rel,int reason,terminal kind,uint8_t missing) {
    for (unsigned i=0;i<count_;++i) if (nodes_[i].key==key) {
      const auto &n=nodes_[i];
      // A conflicting provider definition is missing evidence, not a guessed
      // replacement. Callers keep functional/V failure outside this graph.
      return n.release==rel && n.reason==reason && n.kind==kind && n.missing==missing ? id(i) : none;
    }
    if (!started_ || frozen_) return none;
    if (count_>=node_limit_) {truncated_=true;return none;}
    node n;n.key=key;n.release=rel;n.reason=reason;n.kind=kind;n.missing=missing;
    nodes_[count_]=n;return id(count_++);
  }
  diagnosis walk(id current,unsigned depth) {
    ++walk_calls_;
    diagnosis result;
    if (current>=count_) {result.missing=truncated_ ? Budget : HookMissing;return result;}
    if (depth>depth_limit_) {result.missing=Depth|Budget;truncated_=true;return result;}
    auto &n=nodes_[current];
    if (n.color==1) {result.missing=DependencyCycle;return result;}
    // Reusing a memo at a deeper path must still respect the depth budget.
    if (n.color==2) {
      if (depth+n.memo.height<=depth_limit_) return n.memo;
      result.missing=n.memo.missing|Depth|Budget;truncated_=true;return result;
    }
    // A known depth failure remains a failure at an equal/deeper root. This
    // bounds repeated visits in a layered DAG whose leaves are beyond budget.
    // Shallower roots still recompute, so they may produce a complete answer.
    if (depth>=n.depth_failed) {result.missing=Depth|Budget;truncated_=true;return result;}
    n.color=1;
    result.missing=n.missing;
    if (n.reason>=0) {
      result.families=uint8_t(1u<<leaf_family(static_cast<leaf>(n.reason)));
      result.leaves=uint64_t{1}<<n.reason;
      result.terminals=uint8_t(1u<<n.kind);
    } else if (!n.missing && n.first==none) result.missing=HookMissing;
    unsigned children=0;
    bool opposite=false;
    relation child_relationship=Single;
    for (id e=n.first;e!=none;e=edges_[e].next) {
      const auto d=walk(edges_[e].child,depth+1);++children;
      result.families|=d.families;result.leaves|=d.leaves;
      result.missing|=d.missing;result.terminals|=d.terminals;
      if (d.height+1>result.height) result.height=d.height+1;
      if (d.relationship!=Single) {
        if (child_relationship!=Single && child_relationship!=d.relationship) opposite=true;
        child_relationship=d.relationship;
        if (d.relationship!=n.release) opposite=true;
      }
    }
    if (children>1) result.relationship=opposite ? Mixed : n.release;
    else if (children==1) result.relationship=child_relationship;
    // Intrinsic missing hooks/budget/cycles can memoize; a depth failure uses
    // a separate threshold and cannot poison a later shallower root.
    if (result.missing&Depth) {n.depth_failed=depth;n.color=0;}
    else {n.memo=result;n.color=2;}
    return result;
  }
};

enum classification : uint8_t {Filled,BackendBlocked,SupplyUnfilled,Unresolved,Fault,ClassCount};
enum acceptability : uint8_t {AcceptUnknown,AcceptPossible,AcceptBlocked};
enum proof : uint8_t {NoProof,ActualWinnerGate,UniversalNecessary};
struct slot_fact {
  bool accepted=false, trustworthy=true, winner=false, no_supply=false;
  acceptability acceptance=AcceptUnknown;
  proof gate_proof=NoProof;
  diagnosis cause{};
};
inline classification classify(const slot_fact &f) {
  if (!f.trustworthy) return Fault;
  if (f.accepted) return Filled;
  if (f.acceptance==AcceptBlocked &&
      (f.gate_proof==UniversalNecessary || (f.winner && f.gate_proof==ActualWinnerGate)))
    return BackendBlocked;
  if (f.acceptance==AcceptPossible && f.no_supply) return SupplyUnfilled;
  return Unresolved;
}

// Width is the EXISTING final Scheduler reservation width, not Complex input
// width, bank nominee population or the number of completed computations.
struct cycle_facts {
  static constexpr unsigned max_width=8;
  std::array<unsigned,TargetCount> width{{1,1,1,1,1}};
  std::array<std::array<slot_fact,max_width>,TargetCount> slots{};
  bool rt_work=false;
};
enum window : unsigned {Full,RTWork,WindowCount};
struct target_counters {
  uint64_t total=0,raw_accepted=0;
  std::array<uint64_t,ClassCount> classes{};
  uint64_t backend_no_supply=0,backend_known=0,backend_unknown=0;
  std::array<std::array<uint64_t,RelationCount>,128> joint{};
  std::array<std::array<uint64_t,RelationCount>,3> leaf_pairs{};
  std::array<uint64_t,32> unknown_masks{};
  std::array<uint64_t,LeafCount> leaf_occurrences{};
};
static_assert(sizeof(target_counters::joint)*TargetCount*WindowCount==40960,"joint O storage changed");
static_assert(sizeof(target_counters::leaf_pairs)*TargetCount*WindowCount==960,"leaf-pair O storage changed");

class counters {
 public:
  std::array<std::array<target_counters,TargetCount>,WindowCount> windows{};
  bool overflow=false,protocol_error=false;
  uint64_t full_cycles=0,work_cycles=0,first_cycle=0,last_cycle=0;
  std::array<unsigned,TargetCount> dispatch_width{};
  bool sample(uint64_t cycle,const cycle_facts &facts) {
    if (overflow || protocol_error) return false;
    if (started_ && (last_cycle==maximum() || cycle!=last_cycle+1)) {protocol_error=true;return false;}
    // A runtime width change needs an explicitly separate reported segment.
    // Never blend incompatible configurations into one unlabelled denominator.
    if (started_ && facts.width!=dispatch_width) {protocol_error=true;return false;}
    // Preflight the ENTIRE frame before mutating any window: overflow must
    // never silently wrap or leave a seemingly conserved partial frame.
    if (full_cycles==maximum() || (facts.rt_work && work_cycles==maximum())) {overflow=true;return false;}
    for (unsigned t=0;t<TargetCount;++t) {
      if (!facts.width[t] || facts.width[t]>cycle_facts::max_width) {protocol_error=true;return false;}
      for (unsigned w=0;w<WindowCount;++w) {
        if (w==RTWork && !facts.rt_work) continue;
        auto staged=windows[w][t];
        for (unsigned s=0;s<facts.width[t];++s)
          if (!update(staged,facts.slots[t][s])) {overflow=true;return false;}
      }
    }
    for (unsigned w=0;w<WindowCount;++w) {
      if (w==RTWork && !facts.rt_work) continue;
      for (unsigned t=0;t<TargetCount;++t)
        for (unsigned s=0;s<facts.width[t];++s) update(windows[w][t],facts.slots[t][s]);
    }
    if (!started_) first_cycle=cycle;
    started_=true;dispatch_width=facts.width;last_cycle=cycle;++full_cycles;if (facts.rt_work) ++work_cycles;
    return true;
  }
  bool conserved() const {
    if (overflow || protocol_error) return false;
    for (const auto &view:windows) for (const auto &t:view) {
      uint64_t sum=0,joint=0,unknown_count=0;
      for (auto v:t.classes) {if (v>maximum()-sum) return false;sum+=v;}
      if (sum!=t.total || t.backend_unknown>maximum()-t.backend_known ||
          t.classes[BackendBlocked]!=t.backend_known+t.backend_unknown) return false;
      for (unsigned m=0;m<128;++m) for (auto count:t.joint[m]) {
        if (!m && count) return false;
        if (count>maximum()-joint) return false;
        joint+=count;
      }
      for (auto count:t.unknown_masks) {if (count>maximum()-unknown_count) return false;unknown_count+=count;}
      if (joint!=t.backend_known || unknown_count!=t.backend_unknown || t.unknown_masks[0]) return false;
    }
    return true;
  }
 private:
  bool started_=false;
  static constexpr uint64_t maximum() {return std::numeric_limits<uint64_t>::max();}
  static bool increment(uint64_t &v) {if (v==maximum()) return false;++v;return true;}
  static bool update(target_counters &t,const slot_fact &f) {
    const auto kind=classify(f);
    if (!increment(t.total) || !increment(t.classes[kind]) ||
        (f.accepted && !increment(t.raw_accepted))) return false;
    if (kind!=BackendBlocked) return true;
    if (f.no_supply && !increment(t.backend_no_supply)) return false;
    const auto &d=f.cause;
    if (!d.complete() || d.relationship>=RelationCount || d.families>=128) {
      const unsigned why=d.missing && d.missing<32 ? unsigned(d.missing) : unsigned(UnknownProvider);
      return increment(t.backend_unknown) && increment(t.unknown_masks[why]);
    }
    if (!increment(t.backend_known) || !increment(t.joint[d.families][d.relationship])) return false;
    for (unsigned l=0;l<LeafCount;++l)
      if ((d.leaves&(uint64_t{1}<<l)) && !increment(t.leaf_occurrences[l])) return false;
    const leaf pair[3][2]={{NumericService,PrivateWriteService},{NumericService,MemoryReturnService},{MemExportPort,ReturnPort}};
    for (unsigned p=0;p<3;++p)
      if ((d.leaves&(uint64_t{1}<<pair[p][0])) && (d.leaves&(uint64_t{1}<<pair[p][1])) &&
          !increment(t.leaf_pairs[p][d.relationship])) return false;
    return true;
  }
};

}}}
#endif
