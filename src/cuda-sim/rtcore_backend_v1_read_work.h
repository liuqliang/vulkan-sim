#ifndef RTCORE_BACKEND_V1_READ_WORK_H
#define RTCORE_BACKEND_V1_READ_WORK_H
#include "rtcore_backend_v1_reads.h"
#include <array>
#include <algorithm>
#include <stdexcept>

namespace rtcore { namespace backend_v1 {
// Timing model of registered source nominations and eight-entry FIFO with a fixed cycle-start head window.
// Descriptor copies below contain Simulator M/V fields. Hardware stores one
// base/route/shape per work, not four C++ descriptors or response data.
template<class Offer, unsigned Capacity=8, unsigned Sources=ReadSourceCount, unsigned Window=3>
class read_work_frontend {
 public:
  static_assert(Capacity>=Window && (Window==2 || Window==3), "read work FIFO window");
  explicit read_work_frontend(bool physical_slots=false):physical_slots_(physical_slots) {}
  static constexpr unsigned window() {return Window;}
  unsigned queued() const {return queued_;}
  struct work {
    std::array<Offer,4> parts{};
    unsigned count=0, pending=0;
    uint64_t visible=0; // M: register boundary, not a hardware timestamp.
  };
  void begin_cycle(uint64_t cycle,const Offer *offers,unsigned count) {
    if(started_ && cycle<=cycle_) throw std::logic_error("read work cycle order");
    cycle_=cycle;started_=true;
    // Freeze the window before enqueue or dequeue. Newly enqueued work and
    // capacity freed by consume() cannot feed through the current cycle.
    window_head_=head_;window_count_=std::min(Window,queued_);cycle_taken_=0;
    const unsigned free=Capacity-queued_;unsigned used=0;
    const unsigned start=source_cursor_;
    // Central ingress accepts one whole transaction, not one sector.
    for(unsigned n=0;n<Sources && used<1 && used<free;++n) {
      const unsigned s=(start+n)%Sources;
      if(!nominees_[s].pending)continue;
      rows_[tail_]=nominees_[s];rows_[tail_].visible=cycle+1;
      tail_=(tail_+1)%Capacity;++queued_;++used;
      nominees_[s]=work{};source_cursor_=(s+1)%Sources;++accepted;
    }
    // One full work per source. Old input storage is held by its producer;
    // the model copies its functional snapshot to check stable ownership.
    for(unsigned s=0;s<Sources;++s)if(!nominees_[s].pending) {
      int selected=-1;unsigned distance=256;
      for(unsigned i=0;i<count;++i) {
        const auto &o=offers[i];
        if(!o.eligible || o.ready_cycle>cycle || o.destination.source!=s || held(s,o.destination.holder))continue;
        const unsigned position=physical_slots_?o.physical_slot:o.destination.holder;
        if(position>=256)throw std::logic_error("missing read source physical slot");
        const unsigned d=(position+256-position_cursor_[s])%256;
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
      position_cursor_[s]=((physical_slots_?offers[selected].physical_slot:holder)+1)%256;++nominated;
    }
  }
  const Offer *peek() {
    if(cycle_taken_==4)return nullptr;
    for(unsigned n=0;n<window_count_;++n) {
      const unsigned i=(window_head_+n)%Capacity;auto &w=rows_[i];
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
    ++cycle_taken_;
    // Only the completed head prefix releases FIFO storage. A completed
    // interior entry cannot be reused while an older entry remains pending.
    while(queued_ && !rows_[head_].pending) {
      rows_[head_]=work{};head_=(head_+1)%Capacity;--queued_;++released;
    }
  }
  unsigned active() const {unsigned n=queued_;for(const auto&w:nominees_)n+=bool(w.pending);return n;}
  uint64_t nominated=0,accepted=0,released=0,sectors=0; // O only.
 private:
  bool held(unsigned source,unsigned holder) const {
    for(const auto &w:rows_)if(w.pending && w.parts[0].destination.source==source && w.parts[0].destination.holder==holder)return true;
    return false;
  }
  std::array<work,Capacity> rows_{};
  std::array<work,Sources> nominees_{};
  std::array<unsigned,Sources> position_cursor_{};
  const bool physical_slots_; // M policy; hardware cursor is sized to the source Q.
  unsigned source_cursor_=0,head_=0,tail_=0,queued_=0;
  unsigned window_head_=0,window_count_=0,cycle_taken_=0,selected_row_=0,selected_part_=0;
  uint64_t cycle_=0;bool started_=false;
};
}}
#endif
