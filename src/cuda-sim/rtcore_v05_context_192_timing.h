#ifndef RTCORE_V05_CONTEXT_192_TIMING_H
#define RTCORE_V05_CONTEXT_192_TIMING_H
#include <cstdint>
namespace rtcore { namespace v05 { namespace context_192_timing {
// H: two committed-hit sectors and one byte-enabled header sector.
// Legacy codec/serialization still contains the full V header image.
inline uint8_t commit_write_count(bool functional_only) {
  return functional_only ? 3u : 4u;
}
inline uint32_t commit_write_mask(bool functional_only, uint8_t ordinal) {
  return functional_only && ordinal == 2 ? 4u : 0xffffffffu;
}
// V only: called after successful header ACK validation, never submitted to
// Memory, Cache, the timing ledger or RC as another write/consumer.
template <typename Memory>
bool publish_validation_epoch(Memory *memory, uint64_t context, uint32_t epoch) {
  if (!memory || !epoch || (context & 63)) return false;
  unsigned char bytes[4];
  for (unsigned i=0;i<4;++i) bytes[i]=static_cast<unsigned char>(epoch>>(8*i));
  memory->write_simulator_backing(context+4, sizeof(bytes), bytes);
  return true;
}
}}}
#endif
