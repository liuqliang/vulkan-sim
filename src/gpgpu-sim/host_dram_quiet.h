#ifndef HOST_DRAM_QUIET_H
#define HOST_DRAM_QUIET_H

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

namespace host_dram_quiet {
enum mode { off, shadow, on };
mode selected_mode();
bool checked();
void initialize_output();
FILE *open_output(FILE *fallback);
void close_output(FILE *output, FILE *fallback);

// M: host implementation of existing queue occupancy and idle statistics.
// These fields do not add hardware state, credits, or request identity.
struct state {
  mode behavior;
  bool check;
  bool ready = true;
  uint64_t live = 0, arrivals = 0, completions = 0;
  uint64_t fast = 0, full = 0, eligible = 0;
  uint64_t entries = 1, wakes = 0, checks = 0;
  mutable uint64_t pending_bank_idle = 0;
  state(mode selected, bool validate) : behavior(selected), check(validate) {}
  void inject() {
    ++arrivals; ++live;
    if (ready) ++wakes;
    ready = false;
  }
  void complete() { assert(live); --live; ++completions; }
  void set_ready(bool value) {
    if (!ready && value) ++entries;
    ready = value;
  }
};
}  // namespace host_dram_quiet
#endif
