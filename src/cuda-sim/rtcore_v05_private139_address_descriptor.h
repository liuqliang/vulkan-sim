#ifndef RTCORE_V05_PRIVATE139_ADDRESS_DESCRIPTOR_H
#define RTCORE_V05_PRIVATE139_ADDRESS_DESCRIPTOR_H

#include <cstdint>

namespace rtcore {
namespace v05 {
namespace private139_address_prefetch {

// Derived address only. No raw A/F row or execution operand is retained.
struct address_ready_v1 {
  uint64_t owner;
  uint64_t private_epoch;
  uint64_t request_mutation_epoch;
  uint64_t age;
  uint64_t bvh_address;
  uint32_t request_index;
  uint16_t transaction_bytes;
  uint8_t target;
  uint8_t selected_frontier_index;
  uint8_t payload_kind;
  uint8_t committed_hot_valid;
  uint8_t reserved_zero[4];
};

}  // namespace private139_address_prefetch
}  // namespace v05
}  // namespace rtcore

#endif
