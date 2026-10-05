#ifndef RTCORE_V05_FRONTIER_CONTROL_H
#define RTCORE_V05_FRONTIER_CONTROL_H

#include <cstdint>

#include "rtcore_v05_transition_router.h"

namespace rtcore {
namespace v05 {
namespace frontier_control {

namespace private_state = rtcore::v05::private_state_352;
namespace request_control = rtcore::v05::request_control;
namespace transition = rtcore::v05::transition_router;
namespace short_stack = rtcore::v05::short_stack;
namespace typed_node = rtcore::v05::typed_node;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidControl,
  kStatusInvalidCurrentNode,
  kStatusInvalidRoute,
  kStatusInvalidMergedState,
};

// Stable input to the Generation2 multi-child frontier merge.  The current
// node is the entry consumed by the producer operation.  post_pop_entries are
// the complete P4-P6 snapshot captured with that operation; the merge never
// performs a second private-state read.
struct node_multi_input_v1 {
  request_control::owner_key_v1 owner;
  uint32_t producer_operation_seq;
  private_state::request_control_v1 post_pop_control;
  short_stack::entry_v0 current_node;
  short_stack::entry_v0 pending_parent_resume;
  short_stack::parent_edge_v0 parent_edge;
  short_stack::entry_v0 post_pop_entries[short_stack::kLogicalCapacity];
  uint8_t post_pop_entry_valid_mask;
  uint8_t pending_parent_resume_valid;
  uint8_t parent_edge_valid;
  uint8_t reserved_zero[5];
  typed_node::route_result_v0 route;
};

struct node_multi_output_v1 {
  transition::transition_offer_v1 offer;
  private_state::image_v1 private_image;
  short_stack::state_v0 merged_frontier;
  uint8_t private_sectors[3];
  uint8_t private_sector_count;
  uint8_t compressed_to_replay;
  uint8_t overflowed;
  uint8_t protected_return_count;
  uint8_t entry_write_mask; // H: only these entries carry output data in summary mode.
  uint8_t payload_read_mask; // V/O: old Entry payloads actually consumed by merge.
};

status_kind prepare_node_multi(const node_multi_input_v1 &input,
                               node_multi_output_v1 *output,
                               bool preserve_ring = false,
                               const backend_v1::frontier_attribute *attributes = nullptr);

// A recovered node has already been removed from the physical frontier.  A
// no-child or single-child result must therefore finish the parent bailout
// before the ordinary transition router can decide whether traversal may
// terminate.  This input carries the same captured P4-P6 snapshot used by the
// multi-child merge and never performs a second private-state read.
struct node_recovery_input_v1 {
  request_control::owner_key_v1 owner;
  uint32_t producer_operation_seq;
  private_state::request_control_v1 post_pop_control;
  short_stack::entry_v0 current_node;
  short_stack::entry_v0 pending_parent_resume;
  short_stack::parent_edge_v0 parent_edge;
  short_stack::entry_v0 post_pop_entries[short_stack::kLogicalCapacity];
  transition::producer_result_v1 producer;
  float committed_hot_t;
  uint8_t post_pop_entry_valid_mask;
  uint8_t pending_parent_resume_valid;
  uint8_t parent_edge_valid;
  uint8_t committed_hot_valid;
  uint8_t reserved_zero[4];
};

struct node_recovery_output_v1 {
  transition::transition_offer_v1 offer;
  private_state::image_v1 private_image;
  short_stack::state_v0 merged_frontier;
  uint8_t private_sectors[3];
  uint8_t private_sector_count;
  uint8_t parent_resume_inserted;
  uint8_t root_recovery_completed;
  uint8_t protected_return_count;
};

status_kind prepare_node_recovery(const node_recovery_input_v1 &input,
                                  node_recovery_output_v1 *output);

const char *status_name(status_kind status);

}  // namespace frontier_control
}  // namespace v05
}  // namespace rtcore

#endif
