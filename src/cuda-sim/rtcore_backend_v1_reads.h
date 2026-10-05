#ifndef RTCORE_BACKEND_V1_READS_H
#define RTCORE_BACKEND_V1_READS_H
#include "rtcore_backend_v1_lifetime.h"
#include <array>
#include <cstdint>

namespace rtcore { namespace backend_v1 {
// H: source/holder/ordinal route and external transaction matching. Cycle is M;
// invalid/duplicate detection is V. No generation is added to the protocol.
enum read_source { ReadNode, ReadTriangle, ReadProcedural, ReadInstance,
                   ReadComplex, ReadBoundary, ReadInitialize, ReadShaderContinuation, ReadSourceCount };
struct read_destination {
  unsigned source = 0, holder = 0, ordinal = 0;
  bool operator==(const read_destination &r) const {
    return source == r.source && holder == r.holder && ordinal == r.ordinal;
  }
};

// Existing SM dispatch and pre-submit collectors own their landing before the
// request is queued. They share the RT tag table without sharing holder names.
// H: source3, holder8, ordinal7. No sequence/generation is added for matching.
inline bool control_read_route(bool dispatch, bool acquire, bool sbt,
                               unsigned warp, unsigned lane, unsigned chunk,
                               read_destination *out) {
  if (!out || unsigned(dispatch)+unsigned(acquire)+unsigned(sbt)!=1 ||
      warp>=128 || lane>=32 || chunk>=4) return false;
  if (acquire) *out={ReadInitialize,warp,lane*4+chunk};
  else *out={ReadShaderContinuation,warp*2+unsigned(sbt),sbt ? 0u : lane*4+chunk};
  return true;
}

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
  };
  struct record {
    Descriptor descriptor{};
    read_destination destination{};
    uint64_t accept_cycle = 0, export_cycle = 0;
    bool exported = false;
  };
  explicit read_frontend(unsigned limit = MaxRecords) : slots_(limit) {}

  protocol_status begin_cycle(uint64_t cycle) {
    if (!slots_.valid_configuration() || (started_ && cycle <= cycle_))
      return protocol_status::invalid;
    cycle_ = cycle; started_ = true; granted_ = 0;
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
    const int free = slots_.available(cycle_);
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
      const int allocated = slots_.allocate(cycle_);
      if (allocated != free) return protocol_status::invalid;
      auto &r = records_[free];
      r = record{}; r.descriptor = o.descriptor;
      r.destination = o.destination; r.accept_cycle = cycle_;
      source_rr_ = (o.destination.source + 1) % ReadSourceCount;
      holder_rr_[o.destination.source] = (o.destination.holder + 1) % MaxHolders;
      ++granted_; *accepted_tag = unsigned(free);
      return protocol_status::ok;
    }
    return protocol_status::not_ready;
  }

  const record *peek_export(unsigned tag, uint64_t cycle) const {
    return slots_.live(tag) && !records_[tag].exported &&
                   cycle > records_[tag].accept_cycle ? &records_[tag] : nullptr;
  }
  protocol_status mark_exported(unsigned tag, uint64_t cycle) {
    if (!peek_export(tag, cycle)) return protocol_status::not_ready;
    records_[tag].exported = true; records_[tag].export_cycle = cycle;
    return protocol_status::ok;
  }
  // Export refusal leaves the accepted Memory record and destination reserved.
  // It must not turn into a second frontend accept or consume another tag.
  protocol_status retry_export(unsigned tag) {
    if (!slots_.live(tag) || !records_[tag].exported)
      return protocol_status::invalid;
    records_[tag].exported = false;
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
    // land copies all valid response bytes (or fault status) to the reserved
    // holder and merges coverage. It cannot require a compute/post vacancy.
    if (!land(records_[tag].destination, records_[tag].descriptor))
      return protocol_status::not_ready;
    return slots_.release(tag, cycle);
  }
  bool outstanding(const read_destination &d) const {
    for (unsigned i = 0; i < slots_.limit(); ++i)
      if (slots_.live(i) && records_[i].destination == d) return true;
    return false;
  }
  unsigned active() const { return slots_.count(); }
  unsigned granted() const { return granted_; }
  unsigned source_cursor() const { return source_rr_; }
  unsigned holder_cursor(unsigned source) const {
    return source < ReadSourceCount ? holder_rr_[source] : MaxHolders;
  }
 private:
  slot_pool<MaxRecords> slots_;
  std::array<record, MaxRecords> records_{};
  std::array<unsigned, ReadSourceCount> holder_rr_{};
  uint64_t cycle_ = 0;
  unsigned source_rr_ = 0, granted_ = 0;
  bool started_ = false;
};
}} // namespace rtcore::backend_v1
#endif
