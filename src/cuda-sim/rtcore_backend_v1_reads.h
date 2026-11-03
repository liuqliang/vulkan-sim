#ifndef RTCORE_BACKEND_V1_READS_H
#define RTCORE_BACKEND_V1_READS_H
#include "rtcore_backend_v1_lifetime.h"
#include "rtcore_backend_v1_events.h"
#include <array>
#include <cstdint>
#include <cstdlib>

namespace rtcore { namespace backend_v1 {
// H: source/holder/ordinal route and external transaction matching. Cycle is M;
// invalid/duplicate detection is V. No generation is added to the protocol.
enum read_source { ReadNode, ReadTriangle, ReadProcedural, ReadInstance,
                   ReadComplex, ReadBoundary, ReadInitialize, ReadSourceCount };
struct read_destination {
  unsigned source = 0, holder = 0, ordinal = 0;
  bool operator==(const read_destination &r) const {
    return source == r.source && holder == r.holder && ordinal == r.ordinal;
  }
};

// Descriptor is copied on accept; the adapter must never supply a borrowed
// payload pointer. Returned bytes go directly to the pre-reserved destination.
// No additional 128 x sector data array is hidden inside this tag table.
template <typename Descriptor, unsigned MaxRecords = 128,
          unsigned MaxHolders = 128, unsigned MaxOffers = 256>
class read_frontend {
 public:
  struct offer {
    Descriptor descriptor{};
    read_destination destination{};
    uint64_t ready_cycle = 0;  // M: first cycle visible in the frozen input set
    bool eligible = false;
    unsigned physical_slot = 256; // M carrier of the source Q position; not a response tag.
  };
  struct record {
    Descriptor descriptor{};
    read_destination destination{};
    uint64_t accept_cycle = 0, export_cycle = 0;
    bool exported = false;
  };
  explicit read_frontend(unsigned limit = MaxRecords, bool ordered = false,
                         bool grouped_allocation = false)
      : slots_(limit) { ordered_=ordered; grouped_allocation_=grouped_allocation; }

  protocol_status begin_cycle(uint64_t cycle) {
    if (!slots_.valid_configuration() || (grouped_allocation_ && (!ordered_ || slots_.limit()>128)) || (started_ && cycle <= cycle_))
      return protocol_status::invalid;
    cycle_ = cycle; started_ = true; granted_ = 0; groups_used_ = 0;
    return protocol_status::ok;
  }

  // The caller presents the same cycle-start set on repeated calls. Live
  // records suppress already accepted coverage. Failed endpoint attempts are
  // filtered locally; neither RR cursor moves until a real accept occurs.
  // prepare(tag, descriptor, destination) must be atomic: false means no state
  // retained. The table owns the accepted descriptor even if export stalls.
  template <typename Prepare>
  protocol_status accept_next(const offer *offers, unsigned count,
                              Prepare prepare, unsigned *accepted_tag) {
    if (!started_ || count > MaxOffers || (count && !offers) || !accepted_tag)
      return protocol_status::invalid;
    for (unsigned i = 0; i < count; ++i) {
      if (!offers[i].eligible) continue;
      const auto &d = offers[i].destination;
      if (d.source >= ReadSourceCount || d.holder >= MaxHolders || d.ordinal >= 128)
        return protocol_status::invalid;
      for (unsigned j = 0; j < i; ++j)
        if (offers[j].eligible && offers[j].destination == d)
          return protocol_status::duplicate;
    }
    if (granted_ >= 4) return protocol_status::backpressure;
    // One registered batch. Never append to a partially consumed old batch.
    // Sequential API calls may refill only after the old batch fully drains.
    if (ordered_ && (queued_==4 || (queued_ && stage_[head_].accept_cycle<cycle_)))
      return protocol_status::backpressure;
    const int free = allocation_candidate();
    if (free < 0) return protocol_status::backpressure;
    std::array<bool, MaxOffers> refused{};
    for (unsigned attempts = 0; attempts < count; ++attempts) {
      int selected = -1;
      // Lexicographic RR distance is equivalent to nested source/holder scans,
      // but avoids rescanning every descriptor for every empty holder.
      unsigned best_source = ReadSourceCount, best_holder = MaxHolders;
      for (unsigned i = 0; i < count; ++i) {
        const auto &o = offers[i];
        if (!o.eligible || o.ready_cycle > cycle_ || refused[i] ||
            outstanding(o.destination)) continue;
        const unsigned source = (o.destination.source + ReadSourceCount - source_rr_) % ReadSourceCount;
        const unsigned holder = (o.destination.holder + MaxHolders -
                                 holder_rr_[o.destination.source]) % MaxHolders;
        if (selected < 0 || source < best_source ||
            (source == best_source && (holder < best_holder ||
             (holder == best_holder && o.destination.ordinal < offers[selected].destination.ordinal)))) {
          selected = static_cast<int>(i); best_source = source; best_holder = holder;
        }
      }
      if (selected < 0) return protocol_status::not_ready;
      const auto &o = offers[selected];
      if (!prepare(unsigned(free), o.descriptor, o.destination)) {
        // This holder's lowest ordinal could not be accepted. Do not leapfrog
        // it with another ordinal from that same holder during this attempt.
        for (unsigned i = 0; i < count; ++i)
          if (offers[i].destination.source == o.destination.source &&
              offers[i].destination.holder == o.destination.holder) refused[i] = true;
        continue;
      }
      const int allocated = slots_.allocate_at(unsigned(free), cycle_);
      if (allocated != free) return protocol_status::invalid;
      auto &r = records_[free];
      r = record{}; r.descriptor = o.descriptor;
      r.destination = o.destination; r.accept_cycle = cycle_;
      source_rr_ = (o.destination.source + 1) % ReadSourceCount;
      holder_rr_[o.destination.source] = (o.destination.holder + 1) % MaxHolders;
      if (events::mode()!=replay_events::off) {
        coverage_[o.destination.source][o.destination.holder][o.destination.ordinal/64] |= uint64_t{1}<<(o.destination.ordinal%64);
        pending_exports_[free/64] |= uint64_t{1}<<(free%64);
      }
      if(ordered_) enqueue(unsigned(free));
      if(grouped_allocation_) {
        const unsigned group=unsigned(free)%4;
        groups_used_ |= 1u<<group;
        group_cursor_=(group+1)%4;
      }
      ++read_live_;
      ++granted_; *accepted_tag = unsigned(free);
      return protocol_status::ok;
    }
    return protocol_status::not_ready;
  }

  const record *peek_export(unsigned tag, uint64_t cycle) const {
    if(ordered_) {
      for(unsigned i=0;i<queued_;++i) {
        const unsigned slot=(head_+i)%4;
        if(queue_[slot]==tag && cycle>stage_[slot].accept_cycle)return &stage_[slot];
      }
      return nullptr;
    }
    return slots_.live(tag) && !records_[tag].exported &&
                   cycle > records_[tag].accept_cycle ? &records_[tag] : nullptr;
  }
  protocol_status mark_exported(unsigned tag, uint64_t cycle) {
    if (!peek_export(tag, cycle)) return protocol_status::not_ready;
    if(ordered_) {
      if(!queued_ || queue_[head_]!=tag) return protocol_status::invalid;
      head_=(head_+1)%4;--queued_;
    }
    records_[tag].exported = true; records_[tag].export_cycle = cycle;
    if(events::mode()!=replay_events::off) pending_exports_[tag/64] &= ~(uint64_t{1}<<(tag%64));
    return protocol_status::ok;
  }
  // Export refusal leaves the accepted Memory record and destination reserved.
  // It must not turn into a second frontend accept or consume another tag.
  protocol_status retry_export(unsigned tag) {
    if (!slots_.live(tag) || !records_[tag].exported)
      return protocol_status::invalid;
    // Ordered physical LSU grants are irrevocable. Retry is a legacy-only
    // adapter operation; replaying an accepted packet could break order.
    if(ordered_) return protocol_status::invalid;
    records_[tag].exported = false;
    if(events::mode()!=replay_events::off) pending_exports_[tag/64] |= uint64_t{1}<<(tag%64);
    return protocol_status::ok;
  }
  const record *lookup(unsigned tag) const {
    return slots_.live(tag) ? &records_[tag] : nullptr;
  }
  unsigned capacity() const { return slots_.limit(); }
  template <typename Land>
  protocol_status complete(unsigned tag, uint64_t cycle, Land land) {
    if (!slots_.live(tag) || !records_[tag].exported ||
        cycle < records_[tag].export_cycle) return protocol_status::invalid;
    // land copies all valid response bytes to the reserved
    // holder and merges coverage. It cannot require a compute/post vacancy.
    if (!land(records_[tag].destination, records_[tag].descriptor))
      return protocol_status::not_ready;
    const auto status=slots_.release(tag, cycle);
    if(status==protocol_status::ok) --read_live_;
    if(status==protocol_status::ok && events::mode()!=replay_events::off) {
      const auto &d=records_[tag].destination;
      coverage_[d.source][d.holder][d.ordinal/64] &= ~(uint64_t{1}<<(d.ordinal%64));
    }
    return status;
  }
  // M only: derived membership, never a new hardware table or matching tag.
  bool outstanding(const read_destination &d) const {
    const bool in_range=d.source<ReadSourceCount && d.holder<MaxHolders && d.ordinal<128;
    const bool indexed=in_range && (coverage_[d.source][d.holder][d.ordinal/64] & (uint64_t{1}<<(d.ordinal%64)));
    if(events::mode()==replay_events::on) return indexed;
    bool reference=false;
    for(unsigned i=0;i<slots_.limit();++i)
      if(slots_.live(i) && records_[i].destination==d) {reference=true;break;}
    if(events::mode()==replay_events::shadow && reference!=indexed) replay_events::fail("read_coverage_shadow");
    return reference;
  }
  int next_export(unsigned cursor,uint64_t cycle) const {
    if(ordered_) {
      const int tag=ordered_head(cycle);
      return tag>=0 ? tag : -1;
    }
    if(cursor>=capacity()) return -1;
    int indexed=-1;
    if(events::mode()!=replay_events::off) {
      // Preserve original tag RR: [cursor,limit), then [0,cursor).
      for(unsigned pass=0;pass<2 && indexed<0;++pass) {
        const unsigned start=pass ? 0 : cursor, end=pass ? cursor : capacity();
        for(unsigned word=start/64;word<(end+63)/64 && indexed<0;++word) {
          uint64_t mask=pending_exports_[word];
          if(word==start/64) mask &= ~uint64_t{0}<<(start%64);
          if(word==end/64 && end%64) mask &= (uint64_t{1}<<(end%64))-1;
          while(mask) {
            const unsigned tag=word*64+replay_events::take_first(mask);
            if(peek_export(tag,cycle)) {indexed=int(tag);break;}
          }
        }
      }
      if(events::mode()==replay_events::on) return indexed;
    }
    int reference=-1;
    for(unsigned n=0;n<capacity();++n) {
      const unsigned tag=(cursor+n)%capacity();
      if(peek_export(tag,cycle)) {reference=int(tag);break;}
    }
    if(events::mode()==replay_events::shadow && indexed!=reference) replay_events::fail("read_export_shadow");
    return reference;
  }
  bool ordered() const { return ordered_; }
  unsigned active() const { return read_live_; }
  unsigned total_active() const { return slots_.count(); }
  unsigned queued() const { return queued_; }
  const record *lookup_any(unsigned tag) const { return slots_.live(tag)?&records_[tag]:nullptr; }
  int ordered_head(uint64_t cycle) const {
    if(!ordered_ || !queued_) return -1;
    const unsigned tag=queue_[head_];
    return peek_export(tag,cycle) ? int(tag) : -1;
  }
  unsigned granted() const { return granted_; }
  unsigned allocation_group_cursor() const { return group_cursor_; }
  bool grouped_allocation() const { return grouped_allocation_; }
  unsigned source_cursor() const { return source_rr_; }
  unsigned holder_cursor(unsigned source) const {
    return source < ReadSourceCount ? holder_rr_[source] : MaxHolders;
  }
 private:
  int allocation_candidate() const {
    if(!grouped_allocation_)return slots_.available(cycle_);
    for(unsigned n=0;n<4;++n) {
      const unsigned group=(group_cursor_+n)%4;
      if(groups_used_ & (1u<<group))continue;
      for(unsigned tag=group;tag<slots_.limit();tag+=4)
        if(slots_.available_at(tag,cycle_))return int(tag);
    }
    return -1;
  }
  // H: group_cursor is 2bit. groups_used is an M snapshot for sequential
  // accept_next calls implementing one combinational four-grant cycle.
  bool grouped_allocation_=false;
  unsigned group_cursor_=0,groups_used_=0;
  void enqueue(unsigned tag) {
    if(queued_>=4) std::abort();
    if(!queued_)head_=tail_=0;
    queue_[tail_]=tag;stage_[tail_]=records_[tag];tail_=(tail_+1)%4;++queued_;
  }
  // H: one four-sector issue stage, with descriptor+tag per lane. Writes
  // have an independent single-block carrier. C++ record cycle fields are M.
  // Historical ordered() name means read FIFO order, not cross-direction order.
  std::array<unsigned,4> queue_{};
  std::array<record,4> stage_{};
  unsigned head_=0,tail_=0,queued_=0,read_live_=0;
  bool ordered_=false;
  // Host-only indexes; authoritative ownership is still slots_/records_.
  std::array<std::array<std::array<uint64_t,2>,MaxHolders>,ReadSourceCount> coverage_{};
  std::array<uint64_t,(MaxRecords+63)/64> pending_exports_{};
  slot_pool<MaxRecords> slots_;
  // H per row is route18+mask32 and busy/exported only. Full descriptors
  // retained here are M/V snapshots for functional memory/checking, not issue.
  std::array<record, MaxRecords> records_{};
  std::array<unsigned, ReadSourceCount> holder_rr_{};
  uint64_t cycle_ = 0;
  unsigned source_rr_ = 0, granted_ = 0;
  bool started_ = false;
};
}} // namespace rtcore::backend_v1
#endif
