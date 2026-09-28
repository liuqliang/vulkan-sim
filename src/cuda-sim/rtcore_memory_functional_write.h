#ifndef RTCORE_MEMORY_FUNCTIONAL_WRITE_H
#define RTCORE_MEMORY_FUNCTIONAL_WRITE_H
#include <cstdint>
#include <cstring>

namespace rtcore {
namespace memory_functional {
// Functional backing is an M data oracle, not an L1 payload/validity array.
// Timing admission must succeed before calling with bind_at_accept=true.
template <typename Memory>
bool apply_masked_write(Memory *memory, uint64_t address, uint32_t mask,
                        const unsigned char *payload) {
  if (!memory || !payload || (address & 31) || !mask) return false;
  unsigned char data[32] = {}, observed[32] = {};
  memory->read_simulator_backing(address, sizeof(data), data);
  for (unsigned i = 0; i < sizeof(data); ++i)
    if (mask & (uint32_t{1} << i)) data[i] = payload[i];
  memory->write_simulator_backing(address, sizeof(data), data);
  memory->read_simulator_backing(address, sizeof(observed), observed);
  return std::memcmp(data, observed, sizeof(data)) == 0;
}

template <typename Memory>
bool write_phase(Memory *memory, uint64_t address, uint32_t mask,
                 const unsigned char *payload, bool early_binding,
                 bool bind_at_accept, bool already_bound) {
  if (early_binding) {
    if (!bind_at_accept) return already_bound; // ACK is timing only.
    if (already_bound) return false;            // Reject duplicate effects.
  } else if (bind_at_accept) {
    return false;
  }
  return apply_masked_write(memory, address, mask, payload);
}
} // namespace memory_functional
} // namespace rtcore
#endif
