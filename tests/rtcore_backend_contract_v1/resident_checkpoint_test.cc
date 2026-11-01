#include "rtcore_v05_context_480_codec.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <initializer_list>
using namespace rtcore::v05::context_480;

int main() {
  // Effect bits do not change C's payload footprint. Accept and changed
  // are independent, including an accepted equal-distance candidate.
  for (unsigned effects = 0; effects < 16; ++effects) {
    for (unsigned fields : {0u, 3u, 7u}) {
      const unsigned control = fields | (effects << 3);
      const bool legal = fields != 0 || !(effects & 1u);
      assert(valid_committed_control(control) == legal);
      if (!legal) continue;
      access_plan_v1 old{}, now{};
      assert(make_read_plan(kC, fields, 0, 0, &old) == kStatusOk);
      assert(make_read_plan(kC, control, 0, 0, &now) == kStatusOk);
      assert(std::memcmp(&old, &now, sizeof(old)) == 0);
    }
  }
  assert(valid_committed_control(0x17)); // accept, unchanged C
  assert(valid_committed_control(0x1f)); // accept and changed C
  assert(!valid_committed_control(0x87)); // reserved bit
  assert(!valid_committed_control(0x08)); // changed without a hit
  const uint64_t task = 0x100000;
  const unsigned lane = 7;
  const uint64_t base = lane_address(task, lane) + kTOffset;
  transaction_plan_v1 reads{};
  assert(make_resident_t_read_transactions(task, lane, &reads) == kStatusOk);
  bool read_bytes[192] = {};
  unsigned sectors = 0;
  for (unsigned i = 0; i < reads.count; ++i) {
    const auto &r = reads.transactions[i];
    const unsigned offset = r.aligned_32b_address - base;
    assert(offset < 192 && offset % 32 == 0);
    sectors |= 1u << (offset / 32);
    for (unsigned b = 0; b < 32; ++b)
      if (r.byte_mask & (1u << b)) { assert(!read_bytes[offset+b]); read_bytes[offset+b] = true; }
  }
  assert(reads.count == 5 && sectors == 0x37);
  for (unsigned b = 0; b < 192; ++b) {
    // Independent field intervals, deliberately not the implementation masks.
    const bool expected = b < 52 || (b >= 56 && b < 84) || (b >= 148 && b < 184);
    assert(read_bytes[b] == expected);
  }
  for (unsigned entries = 0; entries < 64; ++entries) {
    for (unsigned flags = 0; flags < 256; ++flags) {
      checkpoint_t_v1 t{};
      t.entry_valid_mask = entries; t.stack_count = __builtin_popcount(entries);
      t.stack_top = entries % 6; t.state_flags = flags;
      std::memset(t.frontier_entries, 0x5a, sizeof(t.frontier_entries));
      std::memset(t.selected_entry, 0x7b, sizeof(t.selected_entry));
      std::memset(t.pending_parent_entry, 0xc3, sizeof(t.pending_parent_entry));
      t.primitive_leaf_base = 0x123400;
      t.primitive_remaining_mask = 0x17;
      transaction_plan_v1 old{}, now{};
      assert(make_write_transactions(task, lane, kT, &t, sizeof(t), &old) == kStatusOk);
      assert(make_resident_t_write_transactions(task, lane, t, &now) == kStatusOk);
      unsigned char old_memory[192], memory[192];
      std::memset(old_memory, 0xa5, sizeof(old_memory));
      std::memset(memory, 0xa5, sizeof(memory));
      const auto apply = [&](const transaction_plan_v1 &p, unsigned char *out) {
        for (unsigned i = 0; i < p.count; ++i) {
          const auto &w = p.transactions[i];
          const unsigned offset = w.aligned_32b_address - base;
          for (unsigned b = 0; b < 32; ++b)
            if (w.byte_mask & (1u << b)) out[offset+b] = w.payload[b];
        }
      };
      apply(old, old_memory); apply(now, memory);
      assert(now.count <= 5 && memory[2] == entries); // Real Control preserved.
      for (unsigned b = 0; b < 192; ++b)
        assert(memory[b] == (b >= 88 && b < 148 ? 0xa5 : old_memory[b]));
    }
  }
  puts("resident checkpoint PASS: 16384 field combinations; original Stack untouched; fixed five-sector union; unchanged layout/Control/other fields");
}
