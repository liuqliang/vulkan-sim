#ifndef RTCORE_REPLAY_EVENTS_H
#define RTCORE_REPLAY_EVENTS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Simulator-derived scheduling state. No hardware request fields or credits.
namespace rtcore { namespace replay_events {
enum mode_kind { off, shadow, on };
inline void fail(const char *reason) {
  std::fprintf(stderr, "RTCORE_REPLAY_EVENTS_FAULT reason=%s\n", reason);
  std::abort();
}
inline mode_kind mode() {
  static const mode_kind value = []() {
    const char *s = std::getenv("VULKAN_SIM_RTCORE_REPLAY_EVENTS");
    if (!s || !*s || !std::strcmp(s, "off")) return off;
    if (!std::strcmp(s, "shadow")) return shadow;
    if (!std::strcmp(s, "on")) return on;
    fail("invalid_mode");
    return off;
  }();
  return value;
}

struct retry_dependency {
  uint64_t revision, due;
  uint8_t armed;
  void arm(uint64_t value, uint64_t cycle) { revision=value; due=cycle; armed=1; }
  void clear() { armed=0; }
  bool waiting(uint64_t value, uint64_t cycle) const {
    return armed && value==revision && cycle<due;
  }
};

template<unsigned Capacity> struct slot_set {
  uint64_t words[(Capacity+63)/64];
  void set(unsigned slot) { if(slot>=Capacity) fail("set_range"); words[slot/64] |= uint64_t{1}<<(slot%64); }
  void clear(unsigned slot) { if(slot>=Capacity) fail("clear_range"); words[slot/64] &= ~(uint64_t{1}<<(slot%64)); }
  bool contains(unsigned slot) const { return (words[slot/64]>>(slot%64))&1; }
  unsigned next(unsigned start) const {
    if(start>=Capacity) return Capacity;
    unsigned w=start/64;
    uint64_t mask=words[w] & (~uint64_t{0} << (start%64));
    while(true) {
      if(mask) {unsigned slot=w*64+__builtin_ctzll(mask); return slot<Capacity?slot:Capacity;}
      if(++w>=(Capacity+63)/64) return Capacity;
      mask=words[w];
    }
  }
};

// Trivially-copyable host calendar, embedded in staged model state so failed
// transactions cannot publish events. Zero initialization is the empty calendar.
// Insert/cancel cost O(log capacity); a tick with no due event costs O(1).
struct due_calendar {
  uint64_t live, ready, due[64];
  uint8_t heap[64], position[64], count;
  bool before(unsigned a, unsigned b) const {
    return due[a] < due[b] || (due[a] == due[b] && a < b);
  }
  void swap_at(unsigned a, unsigned b) {
    unsigned v = heap[a]; heap[a] = heap[b]; heap[b] = v;
    position[heap[a]] = a; position[heap[b]] = b;
  }
  void up(unsigned p) {
    while (p && before(heap[p], heap[(p-1)/2])) {
      swap_at(p, (p-1)/2); p = (p-1)/2;
    }
  }
  void down(unsigned p) {
    while (2*p+1 < count) {
      unsigned c = 2*p+1;
      if (c+1 < count && before(heap[c+1], heap[c])) ++c;
      if (!before(heap[c], heap[p])) break;
      swap_at(c,p); p=c;
    }
  }
  void unqueue(unsigned slot) {
    unsigned p = position[slot];
    if (p >= count || heap[p] != slot) fail("calendar_position");
    --count;
    if (p == count) return;
    heap[p] = heap[count]; position[heap[p]] = p;
    if (p && before(heap[p], heap[(p-1)/2])) up(p); else down(p);
  }
  void insert(unsigned slot, uint64_t cycle) {
    if (slot >= 64 || (live & (uint64_t{1} << slot))) fail("calendar_insert");
    live |= uint64_t{1} << slot; due[slot] = cycle;
    position[slot] = count; heap[count++] = slot; up(count-1);
  }
  void erase(unsigned slot) {
    if (slot >= 64 || !(live & (uint64_t{1} << slot))) fail("calendar_erase");
    uint64_t bit = uint64_t{1} << slot;
    if (!(ready & bit)) unqueue(slot);
    live &= ~bit; ready &= ~bit;
  }
  uint64_t advance(uint64_t cycle) {
    while (count && due[heap[0]] <= cycle) {
      unsigned slot = heap[0]; unqueue(slot); ready |= uint64_t{1} << slot;
    }
    return ready;
  }
};
inline uint64_t full_mask(unsigned n) {
  return n == 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1;
}
inline unsigned take_first(uint64_t &mask) {
  if (!mask) fail("empty_mask");
  unsigned slot = __builtin_ctzll(mask); mask &= mask-1; return slot;
}
template<class Predicate>
uint64_t selected_mask(bool enabled, uint64_t indexed, unsigned capacity,
                       Predicate predicate) {
  if (!enabled) return full_mask(capacity);
  if (mode() == shadow) {
    uint64_t reference = 0;
    for (unsigned i=0; i<capacity; ++i)
      if (predicate(i)) reference |= uint64_t{1} << i;
    if (reference != indexed) fail("calendar_shadow");
    return full_mask(capacity);
  }
  return indexed;
}

// Owner-exclusive, bounded mailbox. Residency and runnable membership differ:
// a result awaiting a target remains resident without being queued every tick.
// Dense pending slots permit O(number of events) draining; cancellation removes
// pending membership before slot reuse, so there are no stale queued handles.
template <typename Handle, std::size_t Capacity> class mailbox {
 public:
  uint64_t insertions = 0, notifications = 0, deliveries = 0, removals = 0;
  mailbox() : live_{}, queued_{}, positions_{}, pending_{}, count_(0), live_count_(0) {}
  void insert(unsigned slot, Handle handle) {
    check(slot);
    if (live_[slot]) fail("duplicate_resident");
    handles_[slot] = handle;
    live_[slot] = true;
    ++live_count_;
    ++insertions;
    wake(slot);
  }
  void wake(unsigned slot) {
    check(slot);
    if (!live_[slot]) fail("wake_nonresident");
    ++notifications;
    if (queued_[slot]) return;
    if (count_ == Capacity) fail("mailbox_overflow");
    positions_[slot] = count_;
    pending_[count_++] = slot;
    queued_[slot] = true;
  }
  bool lookup(unsigned slot, Handle *handle) const {
    check(slot);
    if (!live_[slot]) return false;
    *handle = handles_[slot];
    return true;
  }
  void remove(unsigned slot) {
    check(slot);
    if (!live_[slot]) fail("remove_nonresident");
    if (queued_[slot]) {
      const unsigned position = positions_[slot];
      const unsigned moved = pending_[--count_];
      pending_[position] = moved;
      positions_[moved] = position;
      queued_[slot] = false;
    }
    live_[slot] = false;
    handles_[slot] = Handle();
    --live_count_;
    ++removals;
  }
  template <typename Container> void drain(Container *events) {
    events->clear();
    deliveries += count_;
    for (unsigned i = 0; i < count_; ++i) {
      const unsigned slot = pending_[i];
      if (!live_[slot] || !queued_[slot]) fail("invalid_pending");
      events->push_back(handles_[slot]);
      queued_[slot] = false;
    }
    count_ = 0;
  }
  unsigned size() const { return live_count_; }
  unsigned pending() const { return count_; }
 private:
  static void check(unsigned slot) {
    static_assert(Capacity > 0 && Capacity <= 65535, "bounded slot index");
    if (slot >= Capacity) fail("slot_out_of_range");
  }
  std::array<Handle, Capacity> handles_;
  std::array<bool, Capacity> live_, queued_;
  std::array<uint16_t, Capacity> positions_, pending_;
  unsigned count_, live_count_;
};
}}  // namespace rtcore::replay_events
#endif
