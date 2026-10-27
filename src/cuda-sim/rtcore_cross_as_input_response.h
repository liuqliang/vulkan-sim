#ifndef RTCORE_CROSS_AS_INPUT_RESPONSE_H
#define RTCORE_CROSS_AS_INPUT_RESPONSE_H

#include "rtcore_replay_interface.h"
#include "rtcore_simulator_profile.h"

namespace rtcore {
namespace v05 {

inline bool validate_cross_as_input_response_envelope(
    const rtcore_memory_unit_request_snapshot *request,
    const unsigned char *response_bytes, unsigned response_byte_count,
    bool context480) {
  if (request == NULL || response_bytes == NULL || response_byte_count != 32u ||
      !request->valid || request->is_write ||
      request->operation != RTCORE_MEMORY_OPERATION_READ ||
      request->address_space != RTCORE_MEMORY_ADDRESS_SPACE_GLOBAL ||
      request->destination != RTCORE_MEMORY_DESTINATION_TRACE_INPUT_FILL ||
      request->lane_id >= 32u) {
    return false;
  }
  const unsigned expected_access = context480
      ? RTCORE_MEMORY_ACCESS_CONTEXT480_B_READ
      : RTCORE_MEMORY_ACCESS_CONTEXT192_INPUT_READ;
  const unsigned expected_chunks = context480 && !simulator_profile::custom_compute_enabled() ? 3u : 2u;
  return request->access_kind == expected_access &&
         request->chunk_count == expected_chunks &&
         request->chunk_id < expected_chunks;
}

inline bool validate_cross_as_input_response_address(
    const rtcore_memory_unit_request_snapshot &request,
    unsigned long long context_pointer, unsigned long long input_offset) {
  return context_pointer != 0 &&
         request.aligned_32b_addr ==
             context_pointer + input_offset + request.chunk_id * 32u;
}

}  // namespace v05
}  // namespace rtcore

#endif  // RTCORE_CROSS_AS_INPUT_RESPONSE_H
