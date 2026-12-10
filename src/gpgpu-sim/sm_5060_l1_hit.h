#ifndef SM_5060_L1_HIT_H
#define SM_5060_L1_HIT_H

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <map>

// Simulator review candidate. One fully resident, aligned scalar warp load.
namespace sm_5060_l1 {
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
}  // namespace sm_5060_l1
#endif
