#ifndef RTCORE_BACKEND_V1_PORTS_H
#define RTCORE_BACKEND_V1_PORTS_H
#include "rtcore_backend_v1_lifetime.h"
#include <array>
#include <cstdint>
#include <limits>

namespace rtcore { namespace backend_v1 {
// One instance per physical Private/Memory/Complex port. Eligible/partial
// inputs must come from the same cycle-start snapshot for all instances.
// H: finite source/packet selectors and optional offer lock. Absolute cycle
// and packet fingerprint are M/V; the fingerprint is not a hardware tag.
template <unsigned Sources> class capture_port {
 public:
  struct candidate {
    bool valid = false, eligible = false, partial_payload = false;
    unsigned packet = 0;
    uint64_t fingerprint = 0;
  };
  struct selection {
    unsigned source = 0, packet = 0;
    bool valid = false, locked = false;
  };
  uint64_t observed_fires=0; // O, never a bandwidth or availability predicate.
  bool observed_invalid=false;
  explicit capture_port(unsigned width = 1) : width_(width) {}
  protocol_status begin_cycle(uint64_t cycle) {
    if (!width_ || width_ > 4 || (started_ && cycle <= cycle_))
      return protocol_status::invalid;
    started_ = true; cycle_ = cycle; used_ = 0;
    return protocol_status::ok;
  }
  protocol_status select(const std::array<candidate, Sources> &c,
                         selection *out) const {
    if (!started_ || !out) return protocol_status::invalid;
    *out = selection{};
    if (used_ == width_) return protocol_status::backpressure;
    if (locked_) {
      if (!c[source_].valid || c[source_].packet != packet_ ||
          c[source_].fingerprint != fingerprint_) return protocol_status::invalid;
      // The offered payload must remain visible under backpressure; eligibility
      // may fall after locking. It cannot let another packet steal the port.
      *out = {source_, packet_, true, true};
      return protocol_status::ok;
    }
    for (unsigned priority = 0; priority < 2; ++priority)
      for (unsigned i = 0; i < Sources; ++i) {
        const unsigned s = (rr_ + i) % Sources;
        if (c[s].valid && c[s].eligible && c[s].partial_payload == (priority == 0)) {
          *out = {s, c[s].packet, true, false}; return protocol_status::ok;
        }
      }
    return protocol_status::not_ready;
  }
  // Called only when ready/valid is actually exposed to a receiver, not for an
  // internal peek. Source payload remains in the source holder until capture.
  protocol_status offer(const selection &s, const candidate &c) {
    if (!started_ || used_ >= width_ || !s.valid || s.source >= Sources ||
        !c.valid || c.packet != s.packet || (!locked_ && !c.eligible))
      return protocol_status::invalid;
    if (locked_ && (source_ != s.source || packet_ != s.packet ||
                    fingerprint_ != c.fingerprint)) return protocol_status::invalid;
    locked_ = true; source_ = s.source; packet_ = s.packet;
    fingerprint_ = c.fingerprint;
    return protocol_status::ok;
  }
  protocol_status fire(const selection &s) {
    if (!started_ || !locked_ || used_ >= width_ || !s.valid ||
        s.source != source_ || s.packet != packet_) return protocol_status::invalid;
    locked_ = false; ++used_; rr_ = (source_ + 1) % Sources;
    if(observed_fires==std::numeric_limits<uint64_t>::max()) observed_invalid=true;
    else ++observed_fires;
    return protocol_status::ok;
  }
  bool locked() const { return locked_; }
  unsigned cursor() const { return rr_; }
  unsigned used() const { return used_; }
 private:
  unsigned width_, rr_ = 0, used_ = 0, source_ = 0, packet_ = 0;
  uint64_t cycle_ = 0, fingerprint_ = 0;
  bool started_ = false, locked_ = false;
};

// Immutable branch mapping is M (generated from codecs). Required/captured/
// completed coverage is H-equivalent progress, not C++ layout cost. One logical
// ordinal may require several physical fragments. The plan can be shared by
// all results of a branch; no payload is stored in this object.
class ordinal_coverage {
 public:
  using plan = std::array<fragments, 28>;
  protocol_status begin(const plan &p) {
    if (active_) return protocol_status::backpressure;
    plan_ = p; required_ = captured_ = completed_ = fragments{};
    for (const auto &f : p) required_.merge(f);
    active_ = true;
    return protocol_status::ok;
  }
  protocol_status capture(fragments f) {
    if (!active_ || f.empty() || !required_.contains(f)) return protocol_status::invalid;
    if (captured_.overlaps(f)) return protocol_status::duplicate;
    captured_.merge(f); return protocol_status::ok;
  }
  protocol_status complete(fragments f) {
    if (!active_ || f.empty() || !captured_.contains(f)) return protocol_status::invalid;
    if (completed_.overlaps(f)) return protocol_status::duplicate;
    completed_.merge(f); return protocol_status::ok;
  }
  uint32_t required_mask() const {
    uint32_t bits = 0;
    for (unsigned i = 0; i < 28; ++i) if (!plan_[i].empty()) bits |= uint32_t(1) << i;
    return bits;
  }
  uint32_t captured_mask() const { return covered(captured_); }
  uint32_t completed_mask() const { return covered(completed_); }
  protocol_status end() {
    if (!active_ || completed_mask() != required_mask()) return protocol_status::not_ready;
    active_ = false; return protocol_status::ok;
  }
 private:
  uint32_t covered(fragments f) const {
    uint32_t bits = 0;
    for (unsigned i = 0; i < 28; ++i)
      if (!plan_[i].empty() && f.contains(plan_[i])) bits |= uint32_t(1) << i;
    return bits;
  }
  plan plan_{};
  fragments required_{}, captured_{}, completed_{};
  bool active_ = false;
};
}} // namespace rtcore::backend_v1
#endif
