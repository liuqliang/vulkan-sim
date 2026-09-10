#ifndef RTCORE_CONTINUATION_HANDOFF_H
#define RTCORE_CONTINUATION_HANDOFF_H

#include "rtcore_continuation_codec.h"

namespace rtcore {
namespace continuation {

// Finite storage/control component. Native scheduler wiring and memory ACK
// producers are separate integration gates, not implied by these unit tests.
class HandoffTable {
 public:
  enum Phase { free = 0, sm = 1, rt = 2, ready = 3, starting = 4,
               drain = 5, fault = 6 };
  enum Entry { root = 0, rt_service = 1, callable = 2, returning = 3 };
  enum Result { ok, bad_slot, bad_state, bad_input, port_busy, waiting };
  using Row = std::array<uint8_t, 24>;

  HandoffTable() : rows_{}, used_port_(false), has_cycle_(false), cycle_(0) {}

  // A second call for the same cycle cannot manufacture more write bandwidth.
  bool begin_cycle(uint64_t cycle) {
    if (has_cycle_ && cycle < cycle_) return false;
    if (!has_cycle_ || cycle > cycle_) used_port_ = false;
    cycle_ = cycle; has_cycle_ = true; return true;
  }

  const Row *row(unsigned slot) const { return slot < 64 ? &rows_[slot] : nullptr; }
  unsigned active_rows() const {
    unsigned count = 0;
    for (const Row &row : rows_) count += phase(row) != free;
    return count;
  }
  static uint16_t control(const Row &r) { return r[22] | (uint16_t(r[23]) << 8); }
  static Phase phase(const Row &r) { return Phase(control(r) & 7); }
  static bool old_sm_bound(const Row &r) { return control(r) & 64; }
  static bool claimed(const Row &r) { return control(r) & 128; }

  Result allocate(unsigned slot, uint64_t context, uint64_t stack,
                  unsigned dispatch_slot) {
    if (slot >= 64) return bad_slot;
    if (phase(rows_[slot]) != free) return bad_state;
    uint64_t unused;
    if (!context || !stack || (context & 31) || (stack & 31) || dispatch_slot >= 64 ||
        !lane_context_address(context, 31, &unused)) return bad_input;
    Row n{};
    put64(n.data(), context); put64(n.data()+8, stack);
    n[20] = uint8_t(dispatch_slot);
    set_control(n, sm | (root << 3) | 64);
    return commit(slot, n);
  }

  Result submit(unsigned slot, bool to_rt, Entry next, uint32_t top,
                bool published, bool prior_refs_empty) {
    if (slot >= 64) return bad_slot;
    const Row &r = rows_[slot];
    if (phase(r) != sm || !old_sm_bound(r) || claimed(r)) return bad_state;
    if ((top & 31) || (to_rt ? next != rt_service :
        (next != callable && next != returning))) return bad_input;
    if (!published || !prior_refs_empty) return waiting;
    Row n = r; put32(n.data()+16, top);
    set_control(n, (to_rt ? rt : ready) | (next << 3) | 64);
    return commit(slot, n);
  }

  Result rt_complete(unsigned slot, bool published, bool rt_refs_empty) {
    if (slot >= 64) return bad_slot;
    const Row &r = rows_[slot];
    if (phase(r) != rt) return bad_state;
    if (!published || !rt_refs_empty) return waiting;
    Row n = r;
    set_control(n, ready | (rt_service << 3) | (control(r) & 64));
    return commit(slot, n);
  }

  Result unbind(unsigned slot) {
    if (slot >= 64) return bad_slot;
    const Row &r = rows_[slot];
    if (!old_sm_bound(r) || (phase(r) != rt && phase(r) != ready &&
                            phase(r) != drain && phase(r) != fault)) return bad_state;
    Row n = r; set_control(n, control(r) & ~uint16_t(64));
    return commit(slot, n);
  }

  Result claim(unsigned slot, bool resources_granted) {
    if (slot >= 64) return bad_slot;
    const Row &r = rows_[slot];
    if (phase(r) != ready || claimed(r)) return bad_state;
    if (old_sm_bound(r) || !resources_granted) return waiting;
    Row n = r; set_control(n, (control(r) & ~uint16_t(7)) | starting | 128);
    return commit(slot, n);
  }

  Result started(unsigned slot) {
    if (slot >= 64) return bad_slot;
    const Row &r = rows_[slot];
    if (phase(r) != starting || !claimed(r) || old_sm_bound(r)) return bad_state;
    Row n = r; set_control(n, (control(r) & ~uint16_t(7|128)) | sm | 64);
    return commit(slot, n);
  }

  Result restored_top(unsigned slot, uint32_t top, bool reads_complete) {
    if (slot >= 64) return bad_slot;
    const Row &r = rows_[slot];
    if (phase(r) != sm || !old_sm_bound(r)) return bad_state;
    if ((top & 31) || top > get32(r.data()+16)) return bad_input;
    if (!reads_complete) return waiting;
    Row n = r; put32(n.data()+16, top); return commit(slot, n);
  }

  Result finish(unsigned slot, bool outputs_published, bool refs_empty) {
    if (slot >= 64) return bad_slot;
    const Row &r = rows_[slot];
    if (phase(r) != sm || !old_sm_bound(r) || get32(r.data()+16)) return bad_state;
    if (!outputs_published || !refs_empty) return waiting;
    Row n = r; set_control(n, drain | 64); return commit(slot, n);
  }

  Result recycle(unsigned slot, bool all_refs_empty) {
    if (slot >= 64) return bad_slot;
    const Row &r = rows_[slot];
    if ((phase(r) != drain && phase(r) != fault) || old_sm_bound(r)) return bad_state;
    if (!all_refs_empty) return waiting;
    return commit(slot, Row{});
  }

 private:
  static void set_control(Row &r, uint16_t v) {
    r[22] = uint8_t(v); r[23] = uint8_t(v >> 8);
  }
  Result commit(unsigned slot, const Row &next) {
    if (!has_cycle_ || used_port_) return port_busy;
    rows_[slot] = next; used_port_ = true; return ok;
  }
  std::array<Row, 64> rows_;
  bool used_port_, has_cycle_;
  uint64_t cycle_;
};

} // namespace continuation
} // namespace rtcore
#endif
