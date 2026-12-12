#ifndef RTCORE_BACKEND_V1_CONTROL_PREPARE_H
#define RTCORE_BACKEND_V1_CONTROL_PREPARE_H
#include <array>
#include <cassert>
#include <cstdint>
#include "rtcore_v05_request_control.h"
#include "rtcore_v05_private_state_139_codec.h"

namespace rtcore { namespace backend_v1 {
// Private companion: 29 functional control bits. Identity/epoch and the full
// C++ control objects are validation views, not per-row hardware registers.
inline uint32_t pack_cold_control(const v05::private_state_352::request_control_v1 &c) {
  uint32_t v=0; unsigned shift=0;
  auto add=[&](unsigned x,unsigned bits){assert(x<(1u<<bits));v|=x<<shift;shift+=bits;};
  add(c.stack_count,3);add(c.stack_top_ptr,3);add(c.entry_valid_mask,6);
  add(c.lost,1);add(c.active_domain,1);add(c.cross_as,1);
  add(c.current_target_from_bootstrap,1);add(c.current_target_physical_index,3);
  add(c.current_target_valid,1);add(c.union_arm,3);add(c.boundary_reason,3);
  add(c.pending_parent_resume_valid,1);add(c.parent_restore_valid,1);add(c.recovery_target_inflight,1);
  assert(shift==29);return v;
}
class control_prepare {
 public:
  enum mode { Raw, Return, Frontier, Resume };
  struct packet {
    // H: bounded destination register; full Entry is the C++ view of 80 bits.
    v05::short_stack::entry_v0 entry{};
    uint64_t address=0;
    unsigned row=0,target=0;
    bool entry_valid=false;
    // V/M: ownership/version and exact modeled arrival time, not HW counters.
    uint64_t epoch=0,due=0,reusable=0;
    mode work=Raw;
    uint8_t state=0; // 0 empty, 1 nominated, 2 response pending, 3 prepared
  };
  struct counters {
    uint64_t nominees=0,grants=0,returns=0,consumes=0,conflicts=0,write_priority=0;
    uint64_t occupied_cycles=0,waiting_cycles=0,prepared_cycles=0;
    uint64_t writes=0,metadata_writes=0,root_writes=0;
    uint64_t grants_by_mode[4]{};
  } count;
  // H: 8x5 bank nominees; existing separate Resume ingress has one holder.
  // The 41st holder models that existing ingress, not a new per-request table.
  std::array<packet,41> slots{};
  // H29 SRAM bits per row. Validity here is V ownership coverage.
  std::array<uint32_t,256> cold{};
  std::array<bool,256> installed{};
  std::array<uint8_t,256> replay{}; // H5 companion, encoded existing replay control.
  void install(unsigned row,uint32_t value,uint8_t replay_value=0) {
    assert(row<256);cold[row]=value;replay[row]=replay_value;installed[row]=true;++count.writes;
  }
  void retire(unsigned row) {
    for(const auto &p:slots)assert(!p.state || p.row!=row);
    installed[row]=false;
  }
  packet *nominate(unsigned row,unsigned target,uint64_t epoch,mode work,uint64_t cycle) {
    assert(row<256 && target>=1 && target<=5);
    const unsigned index=work==Resume ? 40 : (row%8)*5+target-1;
    auto &p=slots[index];
    if(p.state) { if(p.row!=row || p.epoch!=epoch || p.work!=work)return nullptr;return &p; }
    if(p.reusable && cycle<=p.reusable)return nullptr;
    p=packet{};p.row=row;p.target=target;p.epoch=epoch;p.work=work;p.state=1;
    if(work==Resume)p.due=cycle+1; // Private sees the registered Resume winner.
    ++count.nominees;return &p;
  }
  packet *find(unsigned row,mode work) {
    for(auto &p:slots)if(p.state && p.row==row && p.work==work)return &p;
    return nullptr;
  }
  void consume(packet &p,uint64_t cycle) {
    assert(p.state==3 && cycle>=p.due);p=packet{};p.reusable=cycle;++count.consumes;
  }
  void step(uint64_t cycle) {
    if(started_ && cycle==last_)return;
    assert(!started_ || cycle>last_);
    const uint64_t begin=started_ ? last_ : cycle;
    started_=true;last_=cycle;
    for(auto &p:slots)if(p.state) {
      const uint64_t span=cycle-begin;
      count.occupied_cycles+=span;
      const uint64_t wait=p.state==3 ? 0 : p.state==1 ? span :
          (cycle<p.due ? span : (p.due>begin ? p.due-begin : 0));
      count.waiting_cycles+=wait;count.prepared_cycles+=span-wait;
      if(p.state==2 && p.due<=cycle){p.state=3;++count.returns;}
    }
  }

  unsigned pending() const {unsigned n=0;for(const auto&p:slots)n+=bool(p.state);return n;}
 private:
  bool started_=false;uint64_t last_=0;
};
}}
#endif
