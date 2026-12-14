#ifndef SM_5060_L1_HIT_H
#define SM_5060_L1_HIT_H

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <deque>
#include <map>

// Simulator review candidate. One fully resident, aligned scalar warp load.
namespace sm_5060_l1 {
// Minimum spacing of independent scalar global loads from one warp.
// Other warp instructions and other warps can use the intervening cycles.
struct load_issue {
  uint64_t next = 0;
  bool ready(uint64_t now) const { return now >= next; }
  void reserve(uint64_t now) { next = now + 4; }
};

struct shape {
  unsigned tag_rounds;
  unsigned data_rounds;
};

// A row contributes one tag lookup for the warp. A 32-bit load shares
// identical words across the warp; a 64-bit load shares within each half.
using line_word_groups = std::map<uint64_t, std::array<uint32_t, 2>>;
inline shape service_shape(const line_word_groups &line_words, unsigned groups) {
  unsigned tags[4] = {}, words[2][32] = {}, rounds[2] = {};
  shape result = {};
  for (const auto &line : line_words) {
    // Line number, i.e. VA >> 7. A common XOR of the bank names is immaterial.
    const unsigned bank = __builtin_parityll(line.first & 0x5555555555555555ULL) |
                          (__builtin_parityll(line.first & 0xaaaaaaaaaaaaaaaaULL) << 1);
    result.tag_rounds = std::max(result.tag_rounds, ++tags[bank]);
    for (unsigned group = 0; group < groups; ++group) {
      for (uint32_t mask = line.second[group]; mask; mask &= mask - 1) {
        const unsigned bank = __builtin_ctz(mask);
        rounds[group] = std::max(rounds[group], ++words[group][bank]);
      }
    }
  }
  result.data_rounds = rounds[0] + rounds[1];
  return result;
}

// Each entry records when a tag result stops waiting for the data stage.
// Admission reserves the entry at tag completion, and releases it at data
// initiation. Completion of the last word can occur after the slot is reused.
struct pipeline {
  uint64_t next_tag = 0;
  uint64_t next_data = 0;

  bool available(uint64_t now, shape s, bool buffered) const {
    const uint64_t tag_done = now + s.tag_rounds - 1;
    return now >= next_tag &&
           (tag_done >= next_data || (buffered && tag_done >= waiting_until[oldest]));
  }

  uint64_t accept(uint64_t now, shape s, uint64_t base_latency, bool buffered,
                  uint64_t *warp_readout = nullptr) {
    assert(available(now, s, buffered));
    const uint64_t tag_done = now + s.tag_rounds - 1;
    const uint64_t data_start = std::max(tag_done, next_data);
    if (data_start > tag_done) {
      waiting_until[oldest] = data_start;
      oldest = (oldest + 1) % waiting_until.size();
    }
    next_tag = now + s.tag_rounds;
    next_data = data_start + s.data_rounds;
    // Space rounds of one warp read two cycles apart. Its next read can start
    // the cycle after the last round. A one-round read has no replay delay.
    const uint64_t readout_start = warp_readout ? std::max(data_start, *warp_readout) : data_start;
    const uint64_t last_round = readout_start + 2 * (s.data_rounds - 1);
    if (warp_readout) *warp_readout = last_round + 1;
    return last_round + base_latency;
  }

 private:
  // Effective waiting capacity in this simulator profile.
  std::array<uint64_t, 2> waiting_until = {};
  unsigned oldest = 0;
};

// GB206 hitburst / hitorder / fillin. A place holds one granted instruction.
// The two halves carry different warps in parallel. Only granted transfers
// reserve time, so an arriving line can use gaps before a future readout.
template <unsigned FixedPlaces>
class readout_path {
 public:
  // Only a fully resident scalar 32-round read participates in the
  // source-sensitive experiment. In mixed traffic keep the fixed bound.
  static constexpr unsigned untracked = ~0u;
  bool can_grant(uint64_t now, unsigned source = untracked) const {
    if (return_waiting) return false;
    unsigned live = 0, first = untracked;
    bool shared = false, tracked = source != untracked;
    for (const auto &slot : places) {
      if (slot.release <= now) continue;
      if (!live) first = slot.owner;
      shared |= first != slot.owner;
      tracked &= slot.owner != untracked;
      ++live;
    }
    // Count owners of existing grants only. An arrival behind four
    // grants from one warp cannot create a second stream retroactively.
    return live < (tracked ? (shared ? 6u : 4u) : FixedPlaces);
  }

  uint64_t grant(uint64_t now, uint64_t first, unsigned rounds,
                 uint64_t &warp_ready, unsigned source = untracked) {
    assert(rounds && can_grant(now, source));
    expire(now);
    first = std::max(first, warp_ready);
    const uint64_t span = 2ull * rounds;
    const uint64_t a = first_fit(0, first, span);
    const uint64_t b = first_fit(1, first, span);
    auto &side = halves[a <= b ? 0 : 1];
    first = std::min(a, b);
    const uint64_t last = first + span - 2;
    auto pos = side.begin();
    while (pos != side.end() && pos->end <= first) ++pos;
    side.insert(pos, {first, first + span});
    // One long warp stream uses one half, leaving the other available
    // even when several instructions of the first warp have been granted.
    warp_ready = first + span;
    // A service position frees before register writeback (GB206 hit_place_tail).
    auto free = std::find_if(places.begin(), places.end(),
                             [now](const place &p) { return p.release <= now; });
    assert(free != places.end());
    free->release = last > now + 16 ? last - 16 : now + 1;
    free->owner = source;
    return last;
  }

  // Called only for the head of a return FIFO whose destination has room.
  // Two free halves deliver a line now. One free half takes two service beats.
  bool accept_return(uint64_t now) {
    if (now < next_beat) return false;
    next_beat = now + 1;
    expire(now);
    for (const auto &side : halves) {
      if (side.empty() || now < side.front().first) ++received;
    }
    return_waiting = received < 2;
    if (!return_waiting) received = 0;
    return !return_waiting;
  }

 private:
  struct interval {
    uint64_t first, end;
  };
  std::array<std::deque<interval>, 2> halves;
  struct place {
    uint64_t release;
    unsigned owner;
  };
  std::array<place, (FixedPlaces < 6 ? 6 : FixedPlaces)> places = {};
  uint64_t next_beat = 0;
  unsigned received = 0;
  bool return_waiting = false;

  uint64_t first_fit(unsigned side, uint64_t start, uint64_t span) const {
    for (const auto &busy : halves[side]) {
      if (start + span <= busy.first) break;
      start = std::max(start, busy.end);
    }
    return start;
  }
  void expire(uint64_t now) {
    for (auto &side : halves)
      while (!side.empty() && side.front().end <= now) side.pop_front();
  }
};
using data_path = readout_path<5>;
}  // namespace sm_5060_l1
#endif
