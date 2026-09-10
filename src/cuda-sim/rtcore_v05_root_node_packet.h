#ifndef RTCORE_V05_ROOT_NODE_PACKET_H
#define RTCORE_V05_ROOT_NODE_PACKET_H

#include <array>
#include <cstdint>

#include "rtcore_abi_v04_generated.h"
#include "rtcore_continuation_context_codec.h"
#include "rtcore_v05_fetch_target_queue.h"
#include "rtcore_v05_private_global_region.h"
#include "rtcore_v05_request_owner_binding.h"

class ptx_instruction;
class ptx_thread_info;
class memory_space;

namespace rtcore {
namespace v05 {
namespace root_node_packet {

static const uint8_t kLaneCapacity = 32;

struct lane_input_v0 {
  bool valid;
  uint8_t lane_id;
  uint8_t reserved_zero0[2];
  uint32_t thread_uid;
  uint32_t context_generation;
  uint64_t context_ptr;
  uint64_t handoff_window_base;
  uint64_t pds_address;
  uint64_t private_state_address;
  bool sm_private_init_visible;
  uint8_t reserved_zero_address_binding[7];
  // Simulator-only authority for the CTA shared-memory object named by the
  // second operand.  The Shader Core supplies this after it has initialized
  // and fenced the private-state image; RTcore only retains the authority.
  memory_space *simulator_private_shared_memory;
  ptx_thread_info *simulator_private_shared_thread;
  uint32_t sbt_record_offset;
  uint32_t sbt_record_stride;
  uint32_t miss_index;
  uint32_t reserved_zero1;
  bool v05_trace_input_valid;
  uint8_t reserved_zero2[7];
  std::array<uint32_t, abi_v04::kWordCount> v05_trace_input_words;
  fetch_target::target_reference_v0 target_reference;
  private_frontier::root_private_operands_v0 private_operands;
  typed_node::ray_policy_v0 ray_policy;
  uint64_t raw_payload_base_address;
  uint32_t root_build_generation;
  uint32_t reserved_zero3;
  // Present only for a continuation-megakernel RT_SERVICE re-entry.  These
  // values are decoded from the architected Context image before admission;
  // no prior RTcore request/private slot remains live.
  continuation::PrivateState detached_resume_private;
  private_frontier::committed_hit_projection_v0 detached_resume_committed;
  private_state_352::request_control_v1 detached_resume_control;
};

struct warp_input_v0 {
  bool valid;
  // The detached mode uses the boundary-table slot as warp_id and sources
  // operands from the formal Context ABI.  It has no resident-era handoff
  // window or CTA Shared private-state authority.
  bool detached_context;
  bool detached_resume;
  uint8_t reserved_zero0[1];
  uint32_t owner_hw_sid;
  uint32_t warp_uid;
  uint32_t warp_id;
  uint32_t static_inst_uid;
  uint32_t active_mask;
  lane_input_v0 lanes[kLaneCapacity];
};

enum shared_handoff_window_status_kind : uint8_t {
  kSharedHandoffWindowOk = 0,
  kSharedHandoffWindowInvalidInput,
  kSharedHandoffWindowMisaligned,
  kSharedHandoffWindowDivergent,
  kSharedHandoffWindowAddressOverflow,
};

inline shared_handoff_window_status_kind validate_shared_handoff_window(
    const warp_input_v0 &input, uint64_t *shared_window_base) {
  if (shared_window_base == NULL || !input.valid ||
      input.active_mask == 0) {
    return kSharedHandoffWindowInvalidInput;
  }
  uint64_t common_base = 0;
  for (unsigned lane = 0; lane < kLaneCapacity; ++lane) {
    if ((input.active_mask & (uint32_t{1} << lane)) == 0) continue;
    const lane_input_v0 &lane_input = input.lanes[lane];
    if (!lane_input.valid || lane_input.lane_id != lane ||
        lane_input.handoff_window_base == 0) {
      return kSharedHandoffWindowInvalidInput;
    }
    if ((lane_input.handoff_window_base &
         (abi_v04::kLaneSlotBytes - 1)) != 0) {
      return kSharedHandoffWindowMisaligned;
    }
    if (common_base == 0) {
      common_base = lane_input.handoff_window_base;
    } else if (common_base != lane_input.handoff_window_base) {
      return kSharedHandoffWindowDivergent;
    }
    const uint64_t lane_offset =
        static_cast<uint64_t>(lane) * abi_v04::kLaneSlotBytes;
    if (lane_input.handoff_window_base > UINT64_MAX - lane_offset) {
      return kSharedHandoffWindowAddressOverflow;
    }
  }
  *shared_window_base = common_base;
  return kSharedHandoffWindowOk;
}

}  // namespace root_node_packet
}  // namespace v05
}  // namespace rtcore

extern "C" bool rtcore_v05_root_node_ready_packet_gate_active();
extern "C" bool rtcore_v05_control_first_root_scheduler_gate_active();
extern "C" bool rtcore_v05_internal_resource_scale2_gate_active();
extern "C" bool
rtcore_v05_dual_address_sm_init_admission_gate_active();
extern "C" bool rtcore_validate_v05_dual_address_resubmit_lane(
    unsigned owner_hw_sid, unsigned warp_id, unsigned lane_id,
    unsigned long long pds_address,
    unsigned long long private_state_address);
extern "C" bool rtcore_v05_functional_node_driver_gate_active();
extern "C" bool rtcore_v05_functional_only_engine_gate_active();
extern "C" bool rtcore_v05_live_node_timing_gate_active();
extern "C" bool rtcore_v05_root_node_input_gate_active();
extern "C" bool rtcore_v05_functional_node_driver_configuration_valid();

enum rtcore_v05_first_submit_live_bind_preissue_status {
  RTCORE_V04_FIRST_SUBMIT_LIVE_BIND_NOT_APPLICABLE = 0,
  RTCORE_V04_FIRST_SUBMIT_LIVE_BIND_READY = 1,
  RTCORE_V04_FIRST_SUBMIT_LIVE_BIND_WAIT = 2,
  RTCORE_V04_FIRST_SUBMIT_LIVE_BIND_FAULT = 3,
  RTCORE_V04_FIRST_SUBMIT_LIVE_BIND_HANDOFF_READY = 4,
};

enum rtcore_v05_retire_live_release_status {
  RTCORE_V04_RETIRE_LIVE_RELEASE_NOT_APPLICABLE = 0,
  RTCORE_V04_RETIRE_LIVE_RELEASE_READY = 1,
  RTCORE_V04_RETIRE_LIVE_RELEASE_WAIT = 2,
  RTCORE_V04_RETIRE_LIVE_RELEASE_FAULT = 3,
};

extern "C" rtcore_v05_first_submit_live_bind_preissue_status
rtcore_service_v04_global384_first_submit_live_bind_before_issue(
    const ptx_instruction *instruction,
    ptx_thread_info *const *lane_threads, unsigned owner_hw_sid,
    unsigned dynamic_warp_id, unsigned expected_warp_uid,
    unsigned warp_id, unsigned active_mask,
    unsigned long long issue_cycle);

extern "C" rtcore_v05_first_submit_live_bind_preissue_status
rtcore_service_v04_global384_initial_handoff_acquire_before_issue(
    unsigned owner_hw_sid, unsigned dynamic_warp_id, unsigned warp_uid,
    unsigned warp_id, unsigned active_mask,
    unsigned resident_warp_generation, unsigned long long handoff_base,
    unsigned handoff_lane_stride_bytes, const unsigned *lane_request_ids,
    unsigned long long issue_cycle);

extern "C" rtcore_v05_first_submit_live_bind_preissue_status
rtcore_poll_v04_global384_initial_handoff_acquire_before_issue(
    unsigned owner_hw_sid, unsigned dynamic_warp_id, unsigned warp_uid,
    unsigned warp_id, unsigned active_mask,
    unsigned resident_warp_generation, unsigned long long handoff_base,
    unsigned handoff_lane_stride_bytes, unsigned long long issue_cycle);

extern "C" rtcore_v05_first_submit_live_bind_preissue_status
rtcore_service_v04_global384_private_init_before_issue(
    unsigned dynamic_warp_id, unsigned resident_warp_generation,
    const rtcore::v05::private_global_region::whole_mask_launch_plan_v0 *plan,
    unsigned long long issue_cycle);

extern "C" bool
rtcore_validate_v04_global384_private_init_before_functional(
    unsigned dynamic_warp_id, unsigned resident_warp_generation,
    const rtcore::v05::private_global_region::whole_mask_launch_plan_v0 *plan);

extern "C" bool
rtcore_validate_v04_global384_first_submit_live_bind_before_functional(
    const ptx_instruction *instruction,
    ptx_thread_info *const *lane_threads, unsigned owner_hw_sid,
    unsigned dynamic_warp_id, unsigned warp_uid, unsigned warp_id,
    unsigned active_mask);

extern "C" bool
rtcore_validate_v04_global384_resubmit_live_before_functional(
    const ptx_instruction *instruction,
    ptx_thread_info *const *lane_threads, unsigned owner_hw_sid,
    unsigned dynamic_warp_id, unsigned previous_warp_uid,
    unsigned warp_uid, unsigned warp_id, unsigned previous_active_mask,
    unsigned active_mask, unsigned resident_warp_generation);

extern "C" bool
rtcore_consume_v04_global384_resubmit_handoff_acquire_before_functional(
    unsigned owner_hw_sid, unsigned dynamic_warp_id,
    unsigned previous_warp_uid, unsigned warp_id,
    unsigned previous_active_mask, unsigned active_mask,
    unsigned resident_warp_generation, unsigned warp_uid);

extern "C" bool
rtcore_copy_v04_global384_initial_handoff_acquire_lane_before_functional(
    unsigned owner_hw_sid, unsigned dynamic_warp_id, unsigned warp_uid,
    unsigned warp_id, unsigned active_mask,
    unsigned resident_warp_generation, unsigned lane_id,
    unsigned char *lane_bytes, unsigned lane_byte_count);

extern "C" bool
rtcore_consume_v04_global384_initial_handoff_acquire_lane_before_functional(
    unsigned owner_hw_sid, unsigned dynamic_warp_id, unsigned warp_uid,
    unsigned warp_id, unsigned active_mask,
    unsigned resident_warp_generation, unsigned lane_id,
    unsigned thread_uid);

extern "C" rtcore_v05_retire_live_release_status
rtcore_service_v04_global384_retire_live_release(
    unsigned owner_hw_sid, unsigned retire_warp_uid,
    unsigned warp_id, unsigned resident_warp_generation,
    unsigned active_mask, unsigned long long service_cycle);

enum rtcore_v05_global384_timing_owner_status {
  RTCORE_V04_GLOBAL384_TIMING_OWNER_FAULT = 0,
  RTCORE_V04_GLOBAL384_TIMING_OWNER_READY = 1,
  RTCORE_V04_GLOBAL384_TIMING_OWNER_WAIT = 2,
};

extern "C" rtcore_v05_global384_timing_owner_status
rtcore_prepare_commit_v04_global384_timing_owner_plan(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned warp_id,
    unsigned active_mask,
    rtcore::v05::request_owner::new_warp_plan_v0 *owner_plan);

extern "C" rtcore_v05_global384_timing_owner_status
rtcore_prepare_commit_v04_global384_nested_timing_owner_plan(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned warp_id,
    unsigned active_mask,
    rtcore::v05::request_owner::new_warp_plan_v0 *owner_plan);

extern "C" bool rtcore_suspend_v04_recursive_parent_owner(
    unsigned owner_hw_sid, unsigned parent_warp_uid,
    unsigned child_warp_uid, unsigned warp_id, unsigned active_mask,
    const char **failure_reason);

extern "C" bool rtcore_restore_v04_recursive_parent_owner_if_present(
    unsigned owner_hw_sid, unsigned child_warp_uid, unsigned warp_id,
    unsigned long long service_cycle, bool *restored,
    const char **failure_reason);

// The Vulkan pipeline declares the maximum live trace chain.  The resident
// candidate snapshots that scalar at pipeline creation and checks it before
// mutating caller continuation or traversal state.

extern "C" bool rtcore_validate_v04_global384_timing_owner_plan(
    unsigned owner_hw_sid,
    const rtcore::v05::request_owner::new_warp_plan_v0 *owner_plan);

extern "C" bool rtcore_rollback_v04_global384_timing_preissue(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned warp_id,
    unsigned active_mask,
    const rtcore::v05::request_owner::new_warp_plan_v0 *owner_plan);

extern "C" bool rtcore_prepare_v04_global384_resident_warp_shell(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned warp_id,
    unsigned active_mask, unsigned static_inst_uid,
    const rtcore::v05::request_owner::new_warp_plan_v0 *owner_plan,
    bool timing_driver_owned,
    unsigned *resident_generation, const char **failure_reason);

extern "C" bool rtcore_bind_v04_global384_resident_layout(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned warp_id,
    unsigned active_mask, unsigned resident_generation,
    const rtcore::v05::private_global_region::region_layout_v0 *layout);

extern "C" bool rtcore_validate_v04_global384_resident_warp_shell(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned warp_id,
    unsigned active_mask, unsigned static_inst_uid,
    unsigned resident_generation);

extern "C" bool rtcore_admit_v04_root_node_packet(
    const rtcore::v05::root_node_packet::warp_input_v0 *input,
    unsigned long long issue_cycle, const char **failure_reason);

extern "C" bool rtcore_v05_root_node_packet_issue_capacity_available(
    unsigned owner_hw_sid, unsigned warp_id, unsigned active_mask);

extern "C" bool rtcore_prepare_v04_root_node_packet_before_functional(
    const ptx_instruction *instruction, ptx_thread_info *const *lane_threads,
    unsigned owner_hw_sid, unsigned warp_uid, unsigned dynamic_warp_id,
    unsigned warp_id, unsigned active_mask, unsigned long long issue_cycle);

extern "C" bool rtcore_prepare_detached_root_node_packet_before_functional(
    const ptx_instruction *instruction, ptx_thread_info *const *lane_threads,
    unsigned owner_hw_sid, unsigned warp_uid, unsigned timing_warp_id,
    unsigned active_mask, unsigned long long issue_cycle);

extern "C" bool rtcore_load_detached_private139_lane(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned timing_warp_id,
    unsigned lane_id, unsigned char *private_image,
    unsigned private_image_bytes);

extern "C" bool rtcore_publish_detached_private139_lane_ready(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned timing_warp_id,
    unsigned lane_id);

extern "C" bool rtcore_snapshot_detached_checkpoint_lane(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned timing_warp_id,
    unsigned lane_id, unsigned char *checkpoint_image,
    unsigned checkpoint_image_bytes);

extern "C" bool rtcore_snapshot_detached_committed_lane(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned timing_warp_id,
    unsigned lane_id, unsigned char *committed_image,
    unsigned committed_image_bytes);

extern "C" bool rtcore_finalize_v04_root_node_packet_after_functional(
    unsigned owner_hw_sid, unsigned warp_uid, unsigned warp_id,
    unsigned active_mask);

#endif
