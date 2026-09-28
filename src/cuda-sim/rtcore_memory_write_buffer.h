#ifndef RTCORE_MEMORY_WRITE_BUFFER_H
#define RTCORE_MEMORY_WRITE_BUFFER_H
#include <array>
#include <cassert>
#include <cstdint>

namespace rtcore {
// Snapshot is an M/V carrier. Four sector descriptors represent one 128B
// masked payload, not four independently charged hardware data slots.
template <typename Snapshot> class memory_write_buffer {
 public:
  static const unsigned capacity = 16;
  struct slot {
    bool valid = false;
    uint64_t captured_cycle = 0, released_cycle = 0, order = 0;
    bool used = false;
    unsigned count = 0, exported = 0, accepted = 0;
    std::array<Snapshot, 4> sectors;
  };
  bool capture(const Snapshot *requests, unsigned count, uint64_t cycle) {
    assert(requests && count && count <= 4);
    if (input_used_ && input_cycle_ == cycle) return false;
    for (auto &s : slots_) {
      if (s.valid || (s.used && s.released_cycle >= cycle)) continue;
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
    const slot *s = oldest_pending();
    if (!s || s->captured_cycle >= cycle) return nullptr;
    return &s->sectors[s->exported];
  }
  // Observation only: includes a newly captured block not yet exportable.
  const Snapshot *pending_head() const {
    const slot *s = oldest_pending();
    return s ? &s->sectors[s->exported] : nullptr;
  }
  bool export_sector(uint64_t cycle, Snapshot *out) {
    const Snapshot *request = peek(cycle);
    if (!request) return false;
    *out = *request;
    slot *s = oldest_pending();
    ++s->exported;
    ++exports;
    return true;
  }
  template <typename Equal>
  bool accept_sector(const Snapshot &request, uint64_t cycle, Equal equal) {
    for (auto &s : slots_) {
      if (!s.valid) continue;
      for (unsigned i = 0; i < s.exported; ++i) {
        if ((s.accepted & (1u << i)) || !equal(s.sectors[i], request)) continue;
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
  unsigned pending() const {
    unsigned n = 0;
    for (const auto &s : slots_) if (s.valid) n += s.count - s.exported;
    return n;
  }
  unsigned live() const { return live_; }
  uint64_t captures = 0, exports = 0, accepts = 0, releases = 0;
  uint64_t full_refusals = 0;
  unsigned peak = 0;
 private:
  slot *oldest_pending() {
    slot *best = nullptr;
    for (auto &s : slots_)
      if (s.valid && s.exported < s.count && (!best || s.order < best->order)) best = &s;
    return best;
  }
  const slot *oldest_pending() const {
    return const_cast<memory_write_buffer *>(this)->oldest_pending();
  }
  std::array<slot, capacity> slots_;
  unsigned live_ = 0;
  uint64_t next_order_ = 0, input_cycle_ = 0;
  bool input_used_ = false;
};
}
#endif
