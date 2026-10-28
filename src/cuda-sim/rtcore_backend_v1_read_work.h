#ifndef RTCORE_BACKEND_V1_READ_WORK_H
#define RTCORE_BACKEND_V1_READ_WORK_H
#include "rtcore_backend_v1_reads.h"
#include <array>
#include <algorithm>
#include <stdexcept>

namespace rtcore { namespace backend_v1 {
// Timing model of registered source nominations and eight bounded work rows.
// Descriptor copies below contain Simulator M/V fields. Hardware stores one
// base/route/shape per work, not four C++ descriptors or response data.
template<class Offer, unsigned Capacity=8, unsigned Sources=ReadSourceCount>
class read_work_frontend {
 public:
  struct work {
    std::array<Offer,4> parts{};
    unsigned count=0, pending=0;
    uint64_t visible=0; // M: register boundary, not a hardware timestamp.
  };
  void begin_cycle(uint64_t cycle,const Offer *offers,unsigned count) {
    if(started_ && cycle<=cycle_) throw std::logic_error("read work cycle order");
    cycle_=cycle;started_=true;
    // Allocate from old free rows. Neither new nominations nor same-cycle
    // releases may feed through this boundary.
    std::array<unsigned,Capacity> free{};unsigned nf=0,used=0;
    for(unsigned i=0;i<Capacity;++i)if(!rows_[i].pending)free[nf++]=i;
    const unsigned start=source_cursor_;
    for(unsigned n=0;n<Sources && used<4 && used<nf;++n) {
      const unsigned s=(start+n)%Sources;
      if(!nominees_[s].pending)continue;
      rows_[free[used++]]=nominees_[s];rows_[free[used-1]].visible=cycle+1;
      nominees_[s]=work{};source_cursor_=(s+1)%Sources;++accepted;
    }
    // One full work per source. Old input storage is held by its producer;
    // the model copies its functional snapshot to check stable ownership.
    for(unsigned s=0;s<Sources;++s)if(!nominees_[s].pending) {
      int selected=-1;unsigned distance=256;
      for(unsigned i=0;i<count;++i) {
        const auto &o=offers[i];
        if(!o.eligible || o.ready_cycle>cycle || o.destination.source!=s || held(s,o.destination.holder))continue;
        const unsigned d=(o.destination.holder+256-holder_cursor_[s])%256;
        if(d<distance){distance=d;selected=int(i);}
      }
      if(selected<0)continue;
      auto &w=nominees_[s];const unsigned holder=offers[selected].destination.holder;
      for(unsigned i=0;i<count;++i) {
        const auto &o=offers[i];
        if(!o.eligible || o.ready_cycle>cycle || o.destination.source!=s || o.destination.holder!=holder)continue;
        if(w.count==4)throw std::logic_error("read work exceeds four sectors");
        w.parts[w.count++]=o;
      }
      std::sort(w.parts.begin(),w.parts.begin()+w.count,[](const Offer &a,const Offer &b){return a.destination.ordinal<b.destination.ordinal;});
      for(unsigned p=1;p<w.count;++p)if(w.parts[p-1].destination.ordinal==w.parts[p].destination.ordinal)throw std::logic_error("duplicate read work part");
      w.pending=(1u<<w.count)-1;w.visible=cycle+1;
      holder_cursor_[s]=(holder+1)%256;++nominated;
    }
  }
  const Offer *peek() {
    for(unsigned n=0;n<Capacity;++n) {
      const unsigned i=(expand_cursor_+n)%Capacity;auto &w=rows_[i];
      if(w.pending && w.visible<=cycle_) {
        selected_row_=i;selected_part_=0;while(!(w.pending&(1u<<selected_part_)))++selected_part_;
        return &w.parts[selected_part_];
      }
    }
    return nullptr;
  }
  void consume() {
    auto &w=rows_[selected_row_];
    if(!(w.pending&(1u<<selected_part_)))throw std::logic_error("unoffered work part");
    w.pending&=~(1u<<selected_part_);++sectors;
    // Continue this work before moving to the next row within a batch.
    expand_cursor_=w.pending?selected_row_:(selected_row_+1)%Capacity;
    if(!w.pending)++released;
  }
  unsigned active() const {unsigned n=0;for(const auto&w:rows_)n+=bool(w.pending);for(const auto&w:nominees_)n+=bool(w.pending);return n;}
  uint64_t nominated=0,accepted=0,released=0,sectors=0; // O only.
 private:
  bool held(unsigned source,unsigned holder) const {
    for(const auto &w:rows_)if(w.pending && w.parts[0].destination.source==source && w.parts[0].destination.holder==holder)return true;
    return false;
  }
  std::array<work,Capacity> rows_{};
  std::array<work,Sources> nominees_{};
  std::array<unsigned,Sources> holder_cursor_{};
  unsigned source_cursor_=0,expand_cursor_=0,selected_row_=0,selected_part_=0;
  uint64_t cycle_=0;bool started_=false;
};
}}
#endif
