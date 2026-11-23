#ifndef RTCORE_WARP_MANAGER_H
#define RTCORE_WARP_MANAGER_H
#include <array>
#include <bitset>
#include <cstdint>
#include <stdexcept>
namespace rtcore { namespace backend_v1 {
// H-only state model. Caller samples outputs before tick, then commits one edge.
// No host identity or absolute cycle is stored in the modeled hardware state.
class warp_manager {
 public:
  using rows = std::bitset<256>;
  struct inputs {
    bool reset=false, begin=false, bind=false, write=false, ready=false;
    unsigned warp=0, bind_warp=0, lane=0, row=0, write_row=0;
    uint32_t active=0, data=0; bool terminal=false; rows complete;
    bool discard=false; unsigned discard_warp=0; uint32_t discard_lanes=0;
  };
  struct outputs {
    bool begin_ready=false, bind_ready=false, write_ready=false, valid=false;
    unsigned warp=0; uint32_t active=0, terminal=0;
    std::array<uint32_t,32> data{};
    rows bound, pending, release, retire, commit_accept;
    bool discard_ready=false;
  };
  struct slot {
    bool live=false; uint32_t bound=0, active=0, received=0, terminal=0;
    std::array<uint8_t,32> tags{};
    std::array<uint32_t,32> data{};
    rows requests;
  };
  std::array<slot,16> slots{};
  const rows &completed_rows() const { return completed_; } // O/V read-only view.
  outputs view(const inputs &i) const {
    outputs o;
    if(i.reset) return o;
    for(const auto &s:slots) for(unsigned l=0;l<32;++l) if(s.bound&(uint32_t(1)<<l)) {
      o.bound.set(s.tags[l]);
      if(s.live && (s.received&(uint32_t(1)<<l))) o.pending.set(s.tags[l]);
    }
    // H: accept completed return-producing rows independently of SM readiness.
    o.commit_accept=o.pending & i.complete;
    const rows completed=completed_ | o.commit_accept;
    o.retire=retiring_;
    if(i.discard_warp<16) {
      const auto &s=slots[i.discard_warp];
      o.discard_ready=!s.live && i.discard_lanes &&
        (s.bound&i.discard_lanes)==i.discard_lanes &&
        (s.requests&retiring_).none();
    }
    o.begin_ready=i.warp<16 && !slots[i.warp].live && i.active!=0 &&
      (slots[i.warp].requests & retiring_).none();
    o.bind_ready=i.bind_warp<16 && i.lane<32 && i.row<256 && slots[i.bind_warp].live &&
      (slots[i.bind_warp].active&(uint32_t(1)<<i.lane)) &&
      !(slots[i.bind_warp].bound&(uint32_t(1)<<i.lane)) && !o.bound[i.row];
    unsigned matches=0;
    for(const auto &s:slots) for(unsigned l=0;l<32;++l)
      if(s.live && ((s.bound&s.active)&(uint32_t(1)<<l)) && s.tags[l]==i.write_row &&
         !(s.received&(uint32_t(1)<<l))) ++matches;
    o.write_ready=matches==1;
    for(unsigned w=0;w<16;++w) {
      const auto &s=slots[w];
      bool qualified=s.live && (s.bound&s.active)==s.active &&
        (s.received&s.active)==s.active && (s.requests&~completed).none();
      if((locked_ && w==held_) || (!locked_ && qualified)) {o.valid=true;o.warp=w;break;}
    }
    if(o.valid) {
      const auto &s=slots[o.warp]; o.active=s.active; o.terminal=s.terminal&s.active;
      for(unsigned l=0;l<32;++l) if(s.active&(uint32_t(1)<<l)) o.data[l]=s.data[l];
      if(i.ready) o.release=s.requests;
    }
    return o;
  }
  void tick(const inputs &i) {
    if(i.reset) {*this=warp_manager{};return;}
    const outputs o=view(i);
    if(i.begin&&!o.begin_ready) throw std::logic_error("warp begin rejected");
    if(i.bind&&!o.bind_ready) throw std::logic_error("binding rejected");
    if(i.write&&!o.write_ready) throw std::logic_error("return CAM write rejected");
    if(locked_ && (slots[held_].requests&~(completed_|o.commit_accept)).any())throw std::logic_error("Warp lost completion state");
    if(i.discard&&!o.discard_ready)throw std::logic_error("release of active/unbound lanes");
    if(i.discard&&i.begin&&i.discard_warp==i.warp)throw std::logic_error("two commands for same warp");
    unsigned write_w=16,write_l=32;
    if(i.write)for(unsigned w=0;w<16;++w)for(unsigned l=0;l<32;++l) {
      const auto &s=slots[w];
      if(s.live && (s.bound&s.active&~s.received)&(uint32_t(1)<<l))
        if(s.tags[l]==i.write_row){write_w=w;write_l=l;}
    }
    rows next_retire;
    if(i.discard)for(unsigned l=0;l<32;++l)
      if(i.discard_lanes&(uint32_t(1)<<l))next_retire.set(slots[i.discard_warp].tags[l]);
    if(o.valid) {
      locked_=!i.ready; held_=o.warp;
      if(i.ready) {
        auto &s=slots[o.warp];
        for(unsigned l=0;l<32;++l) if(o.terminal&(uint32_t(1)<<l)) next_retire.set(s.tags[l]);
        s.live=false;s.received=0;
      }
    }
    for(auto &s:slots) for(unsigned l=0;l<32;++l)
      if((s.bound&(uint32_t(1)<<l)) && retiring_[s.tags[l]]) {s.bound&=~(uint32_t(1)<<l);s.tags[l]=0;}
    if(i.begin) {
      auto &s=slots[i.warp];s.live=true;s.active=i.active;s.received=0;s.terminal=0;s.requests.reset();
      for(unsigned l=0;l<32;++l) if((s.bound&s.active)&(uint32_t(1)<<l)) s.requests.set(s.tags[l]);
    }
    if(i.bind) {auto &s=slots[i.bind_warp];s.bound|=uint32_t(1)<<i.lane;s.tags[i.lane]=i.row;s.requests.set(i.row);}
    if(i.write) {
      auto &s=slots[write_w];unsigned l=write_l;
      s.data[l]=i.data;s.received|=uint32_t(1)<<l;
      if(i.terminal)s.terminal|=uint32_t(1)<<l;else s.terminal&=~(uint32_t(1)<<l);
    }
    completed_=(completed_|o.commit_accept)&~o.release;
    retiring_=next_retire;
  }
 private:
  rows completed_; // H256: completion state belongs to Warp, not RC.
  rows retiring_; bool locked_=false;unsigned held_=0;
};
}}
#endif
