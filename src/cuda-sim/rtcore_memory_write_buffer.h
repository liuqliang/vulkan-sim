#ifndef RTCORE_MEMORY_WRITE_BUFFER_H
#define RTCORE_MEMORY_WRITE_BUFFER_H
#include <array>
#include <cassert>
#include <cstdint>

namespace rtcore {
// Snapshot is an M/V carrier. Four sector descriptors represent one 128B
// masked payload, not four independently charged hardware data slots.
template <typename Snapshot, unsigned Capacity = 16> class memory_write_buffer {
 public:
  static const unsigned capacity = Capacity;
  struct slot {
    bool valid = false;
    uint64_t captured_cycle = 0, released_cycle = 0, order = 0;
    bool used = false;
    unsigned count = 0, exported = 0, accepted = 0;
    std::array<Snapshot, 4> sectors;
    std::array<uint64_t, 4> exported_cycle{};
  };
  explicit memory_write_buffer(unsigned limit = Capacity, unsigned export_slots = 2)
      : limit_(limit), export_slots_(export_slots) {
    assert(export_slots_ && export_slots_ <= 16);
  }
  bool can_capture(uint64_t cycle) const {
    if (!limit_ || limit_ > Capacity || (input_used_ && input_cycle_ >= cycle)) return false;
    for (unsigned i = 0; i < limit_; ++i) {
      const auto &s = slots_[i];
      if (!s.valid && (!s.used || s.released_cycle < cycle)) return true;
    }
    return false;
  }
  // O-only read views of existing capture gates. No initialization/allocation.
  bool input_port_busy(uint64_t cycle) const { return input_used_ && input_cycle_ >= cycle; }
  bool capture_position_available(uint64_t cycle) const {
    if(!limit_ || limit_>Capacity) return false;
    for(unsigned i=0;i<limit_;++i) if(!slots_[i].valid && (!slots_[i].used || slots_[i].released_cycle<cycle)) return true;
    return false;
  }
  bool capture(const Snapshot *requests, unsigned count, uint64_t cycle, unsigned *captured_slot=nullptr) {
    assert(requests && count && count <= 4);
    if (input_used_ && input_cycle_ >= cycle) return false;
    if (!limit_ || limit_ > Capacity) return false;
    for (unsigned index = 0; index < limit_; ++index) {
      auto &s = slots_[index];
      if (s.valid || (s.used && s.released_cycle >= cycle)) continue;
      if(captured_slot) *captured_slot=index;
      s.valid = s.used = true;
      s.captured_cycle = cycle;
      s.order = next_order_++;
      s.count = count; s.exported = s.accepted = 0;
      for (unsigned i = 0; i < count; ++i) s.sectors[i] = requests[i];
      input_used_ = true; input_cycle_ = cycle;
      ++live_; ++captures;
      if (live_ > peak) peak = live_;
      return true;
    }
    ++full_refusals;
    return false;
  }
  const Snapshot *peek(uint64_t cycle) const {
    const slot *s = window_head(cycle);
    if (!s || s->captured_cycle >= cycle) return nullptr;
    return &s->sectors[next_sector(*s)];
  }
  // Observation only: includes a newly captured block not yet exportable.
  const Snapshot *pending_head() const {
    const slot *s = oldest_pending();
    return s ? &s->sectors[next_sector(*s)] : nullptr;
  }
  bool export_sector(uint64_t cycle, Snapshot *out) {
    const Snapshot *request = peek(cycle);
    if (!request) return false;
    *out = *request;
    slot *s = const_cast<slot *>(window_head(cycle));
    const unsigned index = next_sector(*s);
    s->exported |= 1u << index;
    s->exported_cycle[index] = cycle;
    ++exports;
    return true;
  }
  // One masked block offer/receipt. Position is a hardware sector index;
  // Snapshot and per-sector host bookkeeping are M/V, not extra payload slots.
  template <typename Position>
  unsigned export_block(uint64_t cycle, Snapshot *out, Position position,
                        unsigned grants = 15) {
    const slot *head = window_head(cycle);
    if (!head || head->captured_cycle >= cycle) return 0;
    slot &s = *const_cast<slot *>(head);
    assert(s.exported == 0 && s.accepted == 0);
    unsigned mask = 0;
    for (unsigned i=0;i<s.count;++i) {
      unsigned p=position(s.sectors[i]);
      assert(p<4 && !(mask & (1u<<p))); mask|=1u<<p;
    }
    if ((grants & mask)!=mask) return 0; // no partial side effects
    for (unsigned p=0;p<4;++p) out[p]=Snapshot{};
    for (unsigned i=0;i<s.count;++i) {
      out[position(s.sectors[i])]=s.sectors[i];s.exported_cycle[i]=cycle;
    }
    s.exported=(1u<<s.count)-1u;exports+=s.count;
    return mask;
  }
  template <typename Position, typename Equal>
  bool accept_block(const Snapshot *requests, unsigned mask, uint64_t cycle,
                    Position position, Equal equal) {
    for (auto &s:slots_) {
      if (!s.valid || s.accepted || s.exported!=(1u<<s.count)-1u) continue;
      unsigned expected=0;bool match=true;
      for(unsigned i=0;i<s.count;++i) {
        unsigned p=position(s.sectors[i]); assert(p<4);
        expected|=1u<<p;
        match &= cycle==s.exported_cycle[i] && equal(s.sectors[i],requests[p]);
      }
      if(!match || mask!=expected) continue;
      accepts+=s.count;s.accepted=s.exported;s.valid=false;
      s.released_cycle=cycle;--live_;++releases;return true;
    }
    return false;
  }
  template <typename Equal>
  bool accept_sector(const Snapshot &request, uint64_t cycle, Equal equal) {
    for (auto &s : slots_) {
      if (!s.valid) continue;
      for (unsigned i = 0; i < s.count; ++i) {
        if (!(s.exported & (1u << i)) || (s.accepted & (1u << i)) ||
            cycle < s.exported_cycle[i] || !equal(s.sectors[i], request)) continue;
        s.accepted |= 1u << i;
        ++accepts;
        if (s.accepted == (1u << s.count) - 1u) {
          s.valid = false; s.released_cycle = cycle;
          --live_; ++releases;
        }
        return true;
      }
    }
    return false;
  }
  // A rejected export returns to the same physical data slot. Recapturing its
  // snapshot in the input FIFO would create a second allocation and leak the
  // first one. Accepted sectors can never be retried or silently cancelled.
  template <typename Equal>
  bool retry_sector(const Snapshot &request, Equal equal) {
    for (auto &s : slots_) {
      if (!s.valid) continue;
      for (unsigned i = 0; i < s.count; ++i) {
        if (!(s.exported & (1u << i)) || (s.accepted & (1u << i)) ||
            !equal(s.sectors[i], request)) continue;
        s.exported &= ~(1u << i); ++retries; return true;
      }
    }
    return false;
  }
  unsigned pending() const {
    return pending_if([](const Snapshot &) { return true; });
  }
  template <typename Predicate> unsigned pending_if(Predicate predicate) const {
    unsigned n = 0;
    for (const auto &s : slots_) if (s.valid)
      for (unsigned i = 0; i < s.count; ++i)
        n += !(s.exported & (1u << i)) && predicate(s.sectors[i]);
    return n;
  }
  unsigned live() const { return live_; }
  unsigned limit() const { return limit_; }
  uint64_t captures = 0, exports = 0, accepts = 0, releases = 0;
  uint64_t retries = 0;
  uint64_t full_refusals = 0;
  unsigned peak = 0;
 private:
  // M-only cache of a cycle-start combinational selection, not additional
  // payload/register storage. Repeated peek/export/accept calls in one host
  // service cycle must not refill the hardware's fixed oldest-slot window.
  const slot *window_head(uint64_t cycle) const {
    if (!window_initialized_ || window_cycle_ != cycle) {
      window_initialized_ = true; window_cycle_ = cycle; window_.fill(false);
      for (unsigned n=0;n<export_slots_;++n) {
        unsigned best=Capacity;
        for (unsigned i=0;i<limit_;++i) {
          const auto &s=slots_[i];
          if (window_[i] || !s.valid || s.captured_cycle>=cycle ||
              s.exported==(1u<<s.count)-1u) continue;
          if (best==Capacity || s.order<slots_[best].order) best=i;
        }
        if (best==Capacity) break;
        window_[best]=true;
      }
    }
    const slot *best=nullptr;
    for (unsigned i=0;i<limit_;++i) {
      const auto &s=slots_[i];
      if (window_[i] && s.valid && s.exported!=(1u<<s.count)-1u &&
          (!best || s.order<best->order)) best=&s;
    }
    return best;
  }
  static unsigned next_sector(const slot &s) {
    for (unsigned i = 0; i < s.count; ++i) if (!(s.exported & (1u << i))) return i;
    return s.count;
  }
  slot *oldest_pending() {
    slot *best = nullptr;
    for (auto &s : slots_)
      if (s.valid && s.exported != (1u << s.count) - 1u &&
          (!best || s.order < best->order)) best = &s;
    return best;
  }
  const slot *oldest_pending() const {
    return const_cast<memory_write_buffer *>(this)->oldest_pending();
  }
  std::array<slot, capacity> slots_;
  unsigned live_ = 0;
  unsigned limit_, export_slots_;
  mutable bool window_initialized_ = false;
  mutable uint64_t window_cycle_ = 0;
  mutable std::array<bool, Capacity> window_{};
  uint64_t next_order_ = 0, input_cycle_ = 0;
  bool input_used_ = false;
};
}
#endif
