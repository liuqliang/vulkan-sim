#ifndef RTCORE_BACKEND_V1_BOUNDARY_H
#define RTCORE_BACKEND_V1_BOUNDARY_H
#include <array>
#include <cstdint>
#include <cstring>

namespace rtcore { namespace backend_v1 {
// H: resident-lane SM selection projection, not a retained 128B writer image.
// selector bits24 + five32-bit scalar fields + hit kind8 = 192 logical bits.
// std::array storage/padding is M; zeros in reconstructed ABI words are M.
struct boundary_selection {
  std::array<uint32_t,7> fields{};
  void capture(const std::array<uint32_t,32> &image) {
    fields = {{image[13] & 0xffffff00u, image[16], image[17], image[18],
               image[19], image[20], image[22] & 255u}};
  }
  std::array<uint32_t,32> image() const {
    std::array<uint32_t,32> out{};
    static constexpr unsigned words[7] = {13,16,17,18,19,20,22};
    for (unsigned i=0;i<7;++i) out[words[i]]=fields[i];
    return out;
  }
};
// H: two in-place 160B work registers, read valid bits and four output-fragment
// consumers. Absolute cycles and binding cookies are M/V, never new HW tags.
class boundary_work {
 public:
  static constexpr unsigned capacity = 2;
  static constexpr unsigned bytes = 160;
  struct slot {
    std::array<uint8_t, bytes> data{};
    uint64_t binding = 0; // V: software stable-offer identity only.
    uint64_t allocated = 0, last_input = 0, published = 0, reusable = 0; // M
    uint8_t required = 0, received = 0, pending = 0; // H
    bool live = false, result = false; // H
  };
  std::array<slot, capacity> slots{};
  uint64_t reserves = 0, inputs = 0, publishes = 0, captures = 0, releases = 0;
  uint64_t stalls = 0, zero_write_releases = 0, lane_installs = 0, warp_handoffs = 0; // O
  unsigned peak = 0; // O
  bool available(uint64_t cycle) const {
    if ((input_used_ && cycle <= input_cycle_) || (clock_valid_ && cycle < clock_)) return false;
    for (const auto &s : slots) if (!s.live && cycle >= s.reusable) return true;
    return false;
  }
  bool reserve(uint64_t binding, uint8_t required, uint64_t cycle, unsigned *index) {
    if (!binding || !index || (required & ~31u)) return false;
    if (!available(cycle)) { ++stalls; return false; }
    for (unsigned i = 0; i < capacity; ++i) {
      auto &s = slots[i];
      if (s.live || cycle < s.reusable) continue;
      s = slot{}; s.live = true; s.binding = binding; s.required = required; s.allocated = cycle;
      clock_ = input_cycle_ = cycle; clock_valid_ = input_used_ = true;
      ++reserves; if (live() > peak) peak = live(); *index = i; return true;
    }
    return false;
  }
  bool land(unsigned index, uint64_t binding, unsigned fragment, const uint8_t *data, uint64_t cycle) {
    if (index >= capacity || fragment >= 5 || !data) return false;
    auto &s = slots[index]; const uint8_t bit = uint8_t(1u << fragment);
    if (!s.live || s.result || s.binding != binding || !(s.required & bit) ||
        (s.received & bit) || cycle < s.allocated || cycle < s.last_input) return false;
    std::memcpy(s.data.data() + fragment * 32, data, 32);
    s.received |= bit; s.last_input = cycle; ++inputs; return true;
  }
  bool ready(unsigned index, uint64_t binding, uint64_t cycle) const {
    if (index >= capacity) return false;
    const auto &s = slots[index];
    return s.live && !s.result && s.binding == binding && s.received == s.required &&
           cycle >= s.allocated && (!s.required || cycle > s.last_input);
  }
  bool publish(unsigned index, uint64_t binding, const uint8_t *image,
               uint8_t pending, uint64_t cycle) {
    if (!image || (pending & ~15u) || !ready(index, binding, cycle)) return false;
    auto &s = slots[index]; s.data.fill(0); std::memcpy(s.data.data(), image, 128);
    s.result = true; s.pending = pending; s.published = cycle; ++publishes;
    if (!pending) { ++zero_write_releases; release(s, cycle); }
    return true;
  }
  const uint8_t *fragment(unsigned index, uint64_t binding, unsigned fragment, uint64_t cycle) const {
    if (index >= capacity || fragment >= 4) return nullptr;
    const auto &s = slots[index];
    if (!s.live || !s.result || s.binding != binding || !(s.pending & (1u << fragment)) ||
        cycle <= s.published) return nullptr;
    return s.data.data() + fragment * 32;
  }
  bool capture(unsigned index, uint64_t binding, unsigned fragment_index, uint64_t cycle) {
    if (!fragment(index, binding, fragment_index, cycle)) return false;
    auto &s = slots[index]; s.pending &= uint8_t(~(1u << fragment_index)); ++captures;
    if (!s.pending) release(s, cycle);
    return true;
  }
  unsigned live() const { unsigned n = 0; for (const auto &s : slots) n += s.live; return n; }
  bool lane_available(uint64_t cycle) const { return !lane_used_ || cycle > lane_cycle_; }
  bool warp_available(uint64_t cycle) const { return !warp_used_ || cycle > warp_cycle_; }
  bool install_lane(uint64_t cycle) {
    if (!lane_available(cycle)) return false;
    lane_used_ = true; lane_cycle_ = cycle; ++lane_installs; return true;
  }
  bool handoff_warp(uint64_t cycle) {
    if (!warp_available(cycle)) return false;
    warp_used_ = true; warp_cycle_ = cycle; ++warp_handoffs; return true;
  }
 private:
  void release(slot &s, uint64_t cycle) {
    s.live = false; s.data.fill(0); s.reusable = cycle + 1; ++releases;
  }
  uint64_t clock_ = 0, input_cycle_ = 0, lane_cycle_ = 0, warp_cycle_ = 0; // M
  bool clock_valid_ = false, input_used_ = false, lane_used_ = false, warp_used_ = false; // M
};
}}
#endif
