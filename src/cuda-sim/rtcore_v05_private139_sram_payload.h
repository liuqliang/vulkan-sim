#ifndef RTCORE_V05_PRIVATE139_SRAM_PAYLOAD_H
#define RTCORE_V05_PRIVATE139_SRAM_PAYLOAD_H

#include <cstddef>
#include <cstdint>

#include "rtcore_v05_private139_sram_timing.h"

namespace rtcore {
namespace v05 {
namespace private139_sram_payload {

namespace timing = rtcore::v05::private139_sram_timing;
namespace fields = rtcore::v05::private139_field_contract;
namespace private_state = rtcore::v05::private_state_139;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusOwnerMismatch,
  kStatusTimingRejected,
  kStatusNotReady,
  kStatusInvalidWrite,
  kStatusNoSlot,
  kStatusRequestBusy,
  kStatusInvalidCycle,
};

// Candidate payload transport for the finite bank/port timing model. The
// caller owns the fixed 256-row array and must install/release each request
// row with a unique owner and increasing epoch. It must not mutate a reserved
// row outside this service. The default-off live candidate currently uses
// this service for typed target/Frontier reads and post-commit writes.
// Producer values still come from the old Private352 projection, and root
// admission remains a direct array install during this default-off bring-up.
struct service_v1 {
  timing::model_v1 timing_model;
  private_state::array_v1 *array;
  private_state::image_v1 operands[timing::kOperationSlots];
  private_state::image_v1 staged_writes[timing::kOperationSlots];
  uint16_t staged_masks[timing::kOperationSlots]
                       [private_state::kGroupCount];
  uint64_t response_bytes[private_state::kGroupCount];
};

status_kind initialize(service_v1 *service,
                       private_state::array_v1 *array,
                       timing::layout_kind layout);
status_kind reserve(service_v1 *service, uint32_t request_index,
                    uint64_t owner, uint64_t epoch,
                    const fields::plan_v1 &plan, uint8_t *slot_id);
status_kind step(service_v1 *service, uint64_t cycle);
status_kind read_operand_group(const service_v1 &service, uint8_t slot_id,
                               private_state::group_kind group,
                               uint8_t *bytes, size_t byte_capacity);
status_kind stage_write_group(service_v1 *service, uint8_t slot_id,
                              private_state::group_kind group,
                              uint16_t field_mask, const uint8_t *bytes,
                              size_t byte_count);
status_kind begin_commit(service_v1 *service, uint8_t slot_id);
bool commit_ready(const service_v1 &service, uint8_t slot_id);
status_kind release(service_v1 *service, uint8_t slot_id);

}  // namespace private139_sram_payload
}  // namespace v05
}  // namespace rtcore

#endif
