#include "../src/cuda-sim/sm_local_resources.h"
#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>

int main() {
  using sm_local_resources::frame_fits;
  const uint64_t capacity = 16384;
  assert(frame_fits(0, 0, capacity, capacity));
  assert(!frame_fits(0, 0, capacity + 1, capacity));
  assert(frame_fits(8192, 4096, 4096, capacity));
  assert(!frame_fits(8192, 4096, 4097, capacity));
  assert(!frame_fits(capacity + 1, 0, 0, capacity));
  assert(!frame_fits(0, std::numeric_limits<uint64_t>::max(), 2, capacity));
  assert(!frame_fits(std::numeric_limits<uint64_t>::max(), 1, 1, capacity));
  assert(!frame_fits(1, 1, std::numeric_limits<uint64_t>::max(), capacity));
  assert(frame_fits(capacity, 0, 0, capacity));
  // Recursive 4KiB activations: final exact fit, rejected fifth call leaves
  // live frames unchanged, return permits reuse without cumulative leakage.
  std::vector<uint64_t> frames(1, 0);
  uint64_t base = 0;
  for (unsigned i = 0; i < 3; ++i) {
    assert(frame_fits(base, 4096, 4096, capacity));
    base += 4096;
    frames.push_back(base);
  }
  assert(!frame_fits(base, 4096, 4096, capacity));
  assert(base == 12288 && frames.size() == 4);
  frames.pop_back();
  base = frames.back();
  assert(frame_fits(base, 4096, 4096, capacity));
  base += 4096;
  assert(base + 4096 == capacity);
}
