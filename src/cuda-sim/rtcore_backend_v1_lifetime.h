#ifndef RTCORE_BACKEND_V1_LIFETIME_H
#define RTCORE_BACKEND_V1_LIFETIME_H
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace rtcore { namespace backend_v1 {
// H: fixed resources, valid, required consumers and coverage. M: absolute model
// cycles. V: status rejects inconsistent/repeated handshakes; no hardware epoch.
enum class protocol_status { ok, backpressure, invalid, duplicate, not_ready };

template <std::size_t Capacity> class slot_pool {
 public:
  explicit slot_pool(unsigned limit = Capacity) : limit_(limit) {}
  bool valid_configuration() const { return limit_ && limit_ <= Capacity; }
  int available(uint64_t cycle) const {
    if (!valid_configuration()) return -1;
    for (unsigned i = 0; i < limit_; ++i) {
      if (live_[i] || (used_[i] && released_[i] >= cycle)) continue;
      return static_cast<int>(i);
    }
    return -1;
  }
  bool available_at(unsigned i, uint64_t cycle) const {
    return valid_configuration() && i < limit_ && !live_[i] &&
           (!used_[i] || released_[i] < cycle);
  }
  unsigned available_count(uint64_t cycle) const {
    unsigned n=0;
    if(valid_configuration()) for(unsigned i=0;i<limit_;++i)
      n+=!live_[i] && (!used_[i] || released_[i]<cycle);
    return n;
  }
  int allocate(uint64_t cycle) {
    const int i = available(cycle);
    return i < 0 ? -1 : allocate_at(static_cast<unsigned>(i), cycle);
  }
  int allocate_at(unsigned i, uint64_t cycle) {
    if (!valid_configuration() || i >= limit_ || live_[i] ||
        (used_[i] && released_[i] >= cycle)) return -1;
    used_[i] = live_[i] = true; allocated_[i] = cycle; ++count_;
    return static_cast<int>(i);
  }
  protocol_status release(unsigned slot, uint64_t cycle) {
    if (slot >= limit_ || slot >= Capacity || !live_[slot] || cycle < allocated_[slot])
      return protocol_status::invalid;
    live_[slot] = false; released_[slot] = cycle; --count_;
    return protocol_status::ok;
  }
  bool live(unsigned slot) const { return slot < limit_ && slot < Capacity && live_[slot]; }
  unsigned count() const { return count_; }
  unsigned limit() const { return limit_; }
 private:
  unsigned limit_, count_ = 0;
  std::array<bool, Capacity> live_ = {}, used_ = {};
  std::array<uint64_t, Capacity> allocated_ = {}, released_ = {};
};

// Fragment IDs are generated from bounded packet maps, NOT data-bit indices.
// Two words permit all 28 logical ordinals split at a block boundary, plus
// control/Complex consumers without unbounded per-result vectors.
struct fragments {
  uint64_t low = 0, high = 0;
  bool empty() const { return !(low | high); }
  bool contains(const fragments &v) const {
    return (v.low & ~low) == 0 && (v.high & ~high) == 0;
  }
  bool overlaps(const fragments &v) const { return (low & v.low) || (high & v.high); }
  void merge(const fragments &v) { low |= v.low; high |= v.high; }
  static fragments bit(unsigned n) {
    fragments f;
    if (n < 64) f.low = uint64_t(1) << n;
    else if (n < 128) f.high = uint64_t(1) << (n - 64);
    return f;
  }
};

template <std::size_t Fields = 8, std::size_t Consumers = 4>
class field_lifetime {
 public:
  static_assert(Fields <= 64, "field group mask is bounded");
  using matrix = std::array<std::array<fragments, Consumers>, Fields>;
  struct capture { unsigned field, consumer; fragments parts; };
  protocol_status begin(const matrix &required, uint64_t result_cycle,
                        uint64_t payload_fields = ~uint64_t(0)) {
    if (live_) return protocol_status::backpressure;
    if (used_ && release_cycle_ >= result_cycle) return protocol_status::backpressure;
    required_ = required; captured_ = matrix{};
    live_ = used_ = true; control_saved_ = false; locks_ = 0;
    result_cycle_ = result_cycle;
    last_capture_cycle_ = result_cycle; payload_fields_ = payload_fields;
    return protocol_status::ok;
  }
  // Receipts from all independent ports are validated then merged atomically.
  // Callers retain payload through this function; rejection leaves every bit
  // unchanged. ACK is deliberately absent from this source-lifetime API.
  protocol_status capture_batch(const capture *events, unsigned count,
                                bool control_saved, unsigned remaining_locks,
                                uint64_t cycle) {
    if (!live_ || cycle <= result_cycle_ || cycle < last_capture_cycle_ ||
        (count && !events))
      return protocol_status::not_ready;
    matrix merged = captured_;
    for (unsigned i = 0; i < count; ++i) {
      const capture &e = events[i];
      if (e.field >= Fields || e.consumer >= Consumers || e.parts.empty() ||
          !required_[e.field][e.consumer].contains(e.parts))
        return protocol_status::invalid;
      if (merged[e.field][e.consumer].overlaps(e.parts))
        return protocol_status::duplicate;
      merged[e.field][e.consumer].merge(e.parts);
    }
    captured_ = merged;
    last_capture_cycle_ = cycle;
    control_saved_ = control_saved_ || control_saved;
    locks_ = remaining_locks;
    if (data_complete() && control_saved_ && !locks_) {
      live_ = false; release_cycle_ = cycle;
    }
    return protocol_status::ok;
  }
  // Control is saved at the real registration edge; it carries no payload
  // priority. A zero-data result can transfer control and end on that edge.
  protocol_status capture_control(uint64_t cycle) {
    if (!live_ || cycle < result_cycle_ || cycle < last_capture_cycle_) return protocol_status::not_ready;
    if (control_saved_) return protocol_status::duplicate;
    control_saved_ = true;
    if (data_complete() && !locks_) { live_ = false; release_cycle_ = cycle; }
    return protocol_status::ok;
  }
  bool field_live(unsigned field) const {
    if (!live_ || field >= Fields) return false;
    for (unsigned c = 0; c < Consumers; ++c)
      if (!captured_[field][c].contains(required_[field][c])) return true;
    return false;
  }
  bool data_complete() const {
    for (unsigned f = 0; f < Fields; ++f)
      for (unsigned c = 0; c < Consumers; ++c)
        if (!captured_[f][c].contains(required_[f][c])) return false;
    return true;
  }
  bool partial_payload() const {
    if (!live_) return false;
    bool any = false, remaining = false;
    for (unsigned f = 0; f < Fields; ++f) {
      if (!(payload_fields_ & (uint64_t(1) << f))) continue;
      for (unsigned c = 0; c < Consumers; ++c) {
        any |= !captured_[f][c].empty();
        remaining |= !captured_[f][c].contains(required_[f][c]);
      }
    }
    return any && remaining;
  }
  bool live() const { return live_; }
  uint64_t release_cycle() const { return release_cycle_; }
  const matrix &captured() const { return captured_; }
 private:
  matrix required_ = {}, captured_ = {};
  bool live_ = false, used_ = false, control_saved_ = false;
  unsigned locks_ = 0;
  uint64_t result_cycle_ = 0, release_cycle_ = 0;
  uint64_t last_capture_cycle_ = 0, payload_fields_ = 0;
};

// RC state has no producer payload. Rows remain bound across shader pause;
// end_operation clears obligations only, not the request's external binding.
class commit_progress {
 public:
  enum domain { Private, Context, Pds, DomainCount };
  using masks = std::array<uint16_t, DomainCount>;
  protocol_status begin(masks required, bool complex, uint64_t cycle) {
    if (active_ || (used_ && ended_cycle_ >= cycle)) return protocol_status::backpressure;
    if ((required[Private] & ~0xfffu) || (required[Context] & ~0xffu) ||
        (required[Pds] & ~0xffu)) return protocol_status::invalid;
    active_ = used_ = true; required_ = required;
    captured_ = completed_ = masks{}; complex_pending_ = complex;
    control_saved_ = false; last_change_ = cycle;
    return protocol_status::ok;
  }
  protocol_status captured(unsigned d, uint16_t bits, uint64_t cycle) {
    if (!active_ || cycle < last_change_ || d >= DomainCount || !bits ||
        (bits & ~required_[d])) return protocol_status::invalid;
    if (captured_[d] & bits) return protocol_status::duplicate;
    captured_[d] |= bits; last_change_ = cycle;
    return protocol_status::ok;
  }
  protocol_status ack(unsigned d, uint16_t bits, uint64_t cycle) {
    if (!active_ || cycle < last_change_ || d >= DomainCount || !bits ||
        (bits & ~captured_[d])) return protocol_status::invalid;
    if (completed_[d] & bits) return protocol_status::duplicate;
    completed_[d] |= bits; last_change_ = cycle;
    return protocol_status::ok;
  }
  protocol_status save_control(uint64_t cycle) {
    if (!active_ || cycle < last_change_) return protocol_status::invalid;
    control_saved_ = true; last_change_ = cycle; return protocol_status::ok;
  }
  protocol_status complex_complete(uint64_t cycle) {
    if (!active_ || !complex_pending_ || cycle < last_change_) return protocol_status::invalid;
    complex_pending_ = false; last_change_ = cycle; return protocol_status::ok;
  }
  bool publishable(uint64_t cycle) const {
    return active_ && control_saved_ && !complex_pending_ &&
           required_ == completed_ && cycle > last_change_;
  }
  protocol_status end_operation(uint64_t cycle) {
    if (!publishable(cycle)) return protocol_status::not_ready;
    active_ = false; ended_cycle_ = cycle; return protocol_status::ok;
  }
  bool active() const { return active_; }
  const masks &completed() const { return completed_; }
 private:
  masks required_ = {}, captured_ = {}, completed_ = {};
  bool active_ = false, used_ = false, control_saved_ = false, complex_pending_ = false;
  uint64_t last_change_ = 0, ended_cycle_ = 0;
};
}} // namespace rtcore::backend_v1
#endif
