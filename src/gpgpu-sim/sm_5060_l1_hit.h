#ifndef SM_5060_L1_HIT_H
#define SM_5060_L1_HIT_H

#include <algorithm>
#include <cstdint>
#include <map>

// Simulator review candidate. One fully resident, aligned warp u32 load.
namespace sm_5060_l1 {
struct shape {
  unsigned tag_rounds;
  unsigned data_rounds;
};

inline shape service_shape(const std::map<uint64_t, uint32_t> &line_words) {
  unsigned tags[4] = {}, words[32] = {};
  shape result = {};
  for (const auto &line : line_words) {
    // Line number, i.e. VA >> 7. A common XOR of the bank names is immaterial.
    const unsigned bank = __builtin_parityll(line.first & 0x5555555555555555ULL) |
                          (__builtin_parityll(line.first & 0xaaaaaaaaaaaaaaaaULL) << 1);
    result.tag_rounds = std::max(result.tag_rounds, ++tags[bank]);
    for (uint32_t mask = line.second; mask; mask &= mask - 1) {
      const unsigned word = __builtin_ctz(mask);
      result.data_rounds = std::max(result.data_rounds, ++words[word]);
    }
  }
  return result;
}

// No intermediate request FIFO is assumed. A tag issue reserves downstream
// capacity. Data initiation and the last word's availability have different
// intervals; other instructions can use the pipe before this result returns.
struct pipeline {
  uint64_t next_tag = 0;
  uint64_t next_data = 0;

  bool available(uint64_t now, shape s) const {
    return now >= next_tag && now + s.tag_rounds - 1 >= next_data;
  }

  uint64_t accept(uint64_t now, shape s, unsigned base_latency) {
    const uint64_t data_start = now + s.tag_rounds - 1;
    next_tag = now + s.tag_rounds;
    next_data = data_start + s.data_rounds;
    return data_start + base_latency + 2 * (s.data_rounds - 1);
  }
};
}  // namespace sm_5060_l1
#endif
