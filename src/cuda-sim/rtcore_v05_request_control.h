#ifndef RTCORE_V05_REQUEST_CONTROL_H
#define RTCORE_V05_REQUEST_CONTROL_H

#include <cstdint>
#include "rtcore_backend_v1_frontier_ring.h"

#include "rtcore_v05_private139_address_descriptor.h"
#include "rtcore_v05_private_state_352_codec.h"

namespace rtcore {
namespace v05 {
namespace request_control {

namespace private_state = rtcore::v05::private_state_352;
namespace short_stack = rtcore::v05::short_stack;

static const uint16_t kEntryCount = 256;
static const uint8_t kBankCount = 8;
static const uint8_t kRowsPerBank = kEntryCount / kBankCount;
static const uint8_t kTargetCount = 4; // Existing serialized/logical target classes.
static const uint8_t kPhysicalTargetCount = 5;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidConfiguration,
  kStatusEntryAlreadyLive,
  kStatusEntryNotLive,
  kStatusOwnerMismatch,
  kStatusNoReadyCandidate,
  kStatusCandidateChanged,
  kStatusResourceBackpressure,
  kStatusInvalidTarget,
  kStatusInvalidFrontierEntry,
  kStatusInvalidControl,
  kStatusNotQuiescent,
};

enum target_kind : uint8_t {
  kTargetInvalid = 0,
  kTargetNode = private_state::kSlotClassNode,
  kTargetPrimitive = private_state::kSlotClassPrimitive,
  kTargetInstance = private_state::kSlotClassInstance,
  kTargetFrontierControl = private_state::kSlotClassFrontierControl,
  kTargetProcedural = 5, // Physical selector only, never serialized into Stack/Control.
  kTargetTriangle = kTargetPrimitive,
};

struct owner_key_v1 {
  uint32_t owner_hw_sid;
  uint32_t request_identity;
  uint32_t request_generation;
  uint16_t request_control_index;
  uint8_t resident_warp_slot;
  uint8_t lane_id;
};

struct entry_state_v1 {
  uint8_t live;
  uint8_t ready_entry_valid;
  uint8_t prepared_ray_valid; // H: paired Private/72bit preparation committed.
  uint8_t work_mode; // H2: ordinary=0, Initialize=1, Return=2.
  uint8_t physical_destination; // H3: chosen by producer publication, not SRAM lookup.
  uint64_t mutation_epoch;
  owner_key_v1 owner;
  private_state::request_control_v1 control;
  short_stack::entry_v0 ready_entry; // Unified-SRAM V view; actual F supplies prepared descriptor.
  backend_v1::frontier_attribute frontier_attributes[6]; // Baseline H; unified-SRAM V mirror, late read supplies actual attributes.
  uint8_t frontier_known_mask; // V: initialized-by-write coverage, not extra H validity.
};

// H view of the paused rows whose hot work kind is Shader Resume. The
// current-cycle write mask and its timestamp implement clock visibility in C++.
struct resume_intents_v1 {
  static constexpr unsigned kWords = kEntryCount / 64;
  uint64_t requested[kWords], written_this_cycle[kWords], write_cycle;

  void capture(uint8_t row, uint64_t cycle) {
    if (write_cycle != cycle) {
      for (auto &word : written_this_cycle) word = 0;
      write_cycle = cycle;
    }
    const uint64_t bit = uint64_t{1} << (row % 64);
    const unsigned word = row / 64;
    written_this_cycle[word] |= bit & ~requested[word];
    requested[word] |= bit;
  }
  void clear(uint8_t row) {
    const uint64_t keep = ~(uint64_t{1} << (row % 64));
    requested[row / 64] &= keep;
    written_this_cycle[row / 64] &= keep;
  }
  template <typename F>
  void for_each_visible(uint64_t cycle, unsigned cursor, F visit) const {
    // Walk physical rows in RR order, including the two halves of the cursor word.
    const uint64_t suffix = ~uint64_t{0} << (cursor % 64);
    for (unsigned step = 0; step <= kWords; ++step) {
      const unsigned word = (cursor / 64 + step) % kWords;
      uint64_t bits = requested[word];
      if (cycle == write_cycle) bits &= ~written_this_cycle[word];
      if (step == 0) bits &= suffix;
      if (step == kWords) bits &= ~suffix;
      while (bits) {
        visit(word * 64 + __builtin_ctzll(bits));
        bits &= bits - 1;
      }
    }
  }
};

struct engine_state_v1 {
  uint8_t initialized;
  uint8_t frontier_summary_enabled; // M candidate topology switch.
  uint8_t split_leaf_targets; // M topology; H independent Triangle/Procedural selectors.
  uint8_t instance_return_enabled; // M candidate topology, default off.
  uint8_t instance_initialize_enabled; // M: initialization shares Instance.
  uint8_t reserved_zero[2];
  uint16_t live_count;
  // O/V incremental populations. Never read by scheduling/protocol decisions.
  uint16_t observed_phase_count[7];
  uint16_t observed_ready_count[kPhysicalTargetCount];
  // O: nonterminal phase membership includes Paused. A Terminal transition
  // is NOT physical binding/credit release: RC, tail ACK and B may remain.
  // These counters never control reuse and add no hardware generation fields.
  uint8_t observed_nonterminal[kEntryCount];
  uint64_t observed_nonterminal_entries, observed_nonterminal_exits;
  uint8_t observed_flow_overflow;
  uint64_t mutation_epoch;
  uint8_t row_rr[kBankCount][kPhysicalTargetCount];
  uint8_t bank_rr[kPhysicalTargetCount];
  resume_intents_v1 resume_intents;
  entry_state_v1 entries[kEntryCount];
};

struct publish_input_v1 {
  owner_key_v1 owner;
  private_state::request_control_v1 control;
  short_stack::entry_v0 ready_entry;
  uint8_t ready_entry_valid;
  uint8_t reserved_zero[7];
};

struct candidate_v1 {
  uint8_t valid;
  uint8_t bank;
  uint8_t row;
  uint8_t target;
  uint8_t work_mode;
  uint16_t entry_index;
  uint8_t reserved_zero[2];
  uint64_t expected_entry_mutation_epoch;
  owner_key_v1 owner;
  private_state::request_control_v1 control;
  short_stack::entry_v0 selected_entry;
  uint8_t selected_entry_valid;
  uint8_t reserved_zero1[7];
};

// Optional externally supplied ordering key for a bank-local ready nominee.
// Lower tuples win.  RequestControl owns readiness and RR tie-breaking; the
// integration may derive the tuple from warp age or remaining active lanes
// without copying that policy state into every RequestControl entry.
struct entry_priority_v1 {
  uint64_t primary;
  uint64_t secondary;
  uint64_t tertiary;
  uint8_t valid;
  uint8_t reserved_zero[7];
};

// Table fallback is a two-level selector.  Every bank first nominates at most
// one row for the requested target, then the target-local bank RR chooses one
// final winner.  Producer-result bypass does not use or advance either RR.
struct target_selection_v1 {
  uint8_t valid;
  uint8_t target;
  uint8_t bank_candidate_count;
  uint8_t bank_candidate_mask;
  uint8_t selected_bank;
  uint8_t reserved_zero[3];
  candidate_v1 bank_candidates[kBankCount];
  candidate_v1 winner;
};

// Default-off timing candidate: one persistent Ready identity per
// RequestControl bank and target class. The selected cycle is separate from
// the Private SRAM read latency; a newly filled latch cannot issue this cycle.
// candidate_v1 is a simulator snapshot used for protocol checks and downstream
// compatibility; the modeled latch does not acquire Private139 payload bytes.
struct bank_ready_latch_v1 {
  candidate_v1 candidate;
  private139_address_prefetch::address_ready_v1 address;
  uint64_t selected_cycle;
  uint64_t address_received_cycle;
  uint8_t address_valid;
  uint8_t reserved_zero[7];
};

struct bank_ready_latches_v1 {
  bank_ready_latch_v1 entries[kBankCount][kPhysicalTargetCount];
  uint64_t fills;
  uint64_t stale_drops; // O compatibility field, always zero; no discard path.
  uint64_t grants;
  uint64_t occupied_cycles;
  uint64_t address_transfers;
  uint64_t address_stale_drops; // O compatibility field, always zero.
  uint64_t address_occupied_cycles;
  uint8_t max_occupied;
  uint8_t max_address_occupied;
};

status_kind step_bank_ready_latches(
    const engine_state_v1 &state,
    const entry_priority_v1 priorities[kEntryCount], uint64_t cycle,
    bank_ready_latches_v1 *latches);

status_kind peek_bank_ready_latch(
    const engine_state_v1 &state, const bank_ready_latches_v1 &latches,
    uint8_t bank, target_kind target, uint64_t cycle,
    candidate_v1 *candidate);

status_kind select_target_from_latches(
    const engine_state_v1 &state, const bank_ready_latches_v1 &latches,
    target_kind target, const entry_priority_v1 priorities[kEntryCount],
    uint64_t cycle, target_selection_v1 *selection);

status_kind release_bank_ready_latch(bank_ready_latches_v1 *latches,
                                     const candidate_v1 &candidate);

status_kind attach_bank_ready_address(
    const engine_state_v1 &state, bank_ready_latches_v1 *latches,
    const private139_address_prefetch::address_ready_v1 &address,
    uint64_t cycle);

status_kind peek_bank_ready_address(
    const engine_state_v1 &state, const bank_ready_latches_v1 &latches,
    uint8_t bank, target_kind target, uint64_t cycle,
    candidate_v1 *candidate,
    private139_address_prefetch::address_ready_v1 *address);

struct resource_acceptance_v1 {
  uint8_t operation_slot_accepted;
  uint8_t operand_credit_accepted;
  uint8_t memory_credit_accepted;
  uint8_t reserved_zero[5];
};

struct reservation_receipt_v1 {
  uint8_t valid;
  uint8_t selected_slot_class;
  uint8_t selected_physical_index;
  uint8_t bootstrap_no_pop;
  uint16_t entry_index;
  uint8_t reserved_zero[2];
  uint32_t producer_operation_seq;
  owner_key_v1 owner;
  private_state::request_control_v1 pre_control;
  private_state::request_control_v1 post_pop_control;
  short_stack::entry_v0 selected_entry;
  uint8_t selected_entry_valid;
  uint8_t reserved_zero1[7];
  backend_v1::frontier_attribute post_pop_attributes[6]; // H input view of Control attributes.
};

// Preserve the logical ABI while opting into five independent physical selectors.
// H classification uses existing Control fields, with no Entry prefetch.
bool is_instance_return(const private_state::request_control_v1 &control);
bool is_instance_initialize(const entry_state_v1 &entry);
target_kind physical_target(const entry_state_v1 &entry, bool split_leaf_targets,
                            bool instance_return_enabled = false,
                bool instance_initialize_enabled = false);
target_kind logical_target(target_kind target);
uint8_t target_count(const engine_state_v1 &state);
void initialize(engine_state_v1 *state, bool split_leaf_targets = false,
                bool frontier_summary_enabled = false,
                bool instance_return_enabled = false,
                bool instance_initialize_enabled = false);

// Caller drives this only at an actual protected ray-state mutation/paired
// commit, while the request is not Ready. No implicit preparation or memory.
status_kind set_prepared_ray_valid(engine_state_v1 *state,
    const owner_key_v1 &owner, bool valid);

// Update only the Entry attributes carried by completed physical writes.
// No payload reads, new hardware identity or scheduling bandwidth limit.
status_kind write_frontier_attributes(engine_state_v1 *state,
    const owner_key_v1 &owner, uint8_t mask,
    const backend_v1::frontier_attribute attributes[6]);

status_kind publish(engine_state_v1 *state,
                    const publish_input_v1 &input);

status_kind peek_bank(const engine_state_v1 &state, uint8_t bank,
                      target_kind target, candidate_v1 *candidate);

status_kind peek_bank_ranked(
    const engine_state_v1 &state, uint8_t bank, target_kind target,
    const entry_priority_v1 priorities[kEntryCount],
    candidate_v1 *candidate);

status_kind select_target(const engine_state_v1 &state, target_kind target,
                          target_selection_v1 *selection);

status_kind select_target_ranked(
    const engine_state_v1 &state, target_kind target,
    const entry_priority_v1 priorities[kEntryCount],
    target_selection_v1 *selection);

status_kind accept_candidate(engine_state_v1 *state,
                             const candidate_v1 &candidate,
                             const resource_acceptance_v1 &resources,
                             uint32_t producer_operation_seq,
                             reservation_receipt_v1 *receipt);

status_kind accept_target_winner(engine_state_v1 *state,
                                 const target_selection_v1 &selection,
                                 const resource_acceptance_v1 &resources,
                                 uint32_t producer_operation_seq,
                                 reservation_receipt_v1 *receipt);

status_kind accept_producer_bypass(
    engine_state_v1 *state, const owner_key_v1 &owner, target_kind target,
    const resource_acceptance_v1 &resources,
    uint32_t producer_operation_seq, reservation_receipt_v1 *receipt);

// Dedicated shader resume is admitted from PAUSED without selecting or
// popping a frontier entry.  The retained boundary remains armed until the
// matching Result Commit atomically publishes the resumed control state.
status_kind accept_dedicated_resume(
    engine_state_v1 *state, const owner_key_v1 &owner,
    const resource_acceptance_v1 &resources,
    uint32_t producer_operation_seq,
    reservation_receipt_v1 *receipt);

// Owned stage advancement or completed-result publication only. Ready cannot
// be overwritten; Paused/Terminal boundary work cannot restart an operation.
// Violations return a V diagnostic, never a modeled cancel/retry handshake.
status_kind replace_after_commit(
    engine_state_v1 *state, const owner_key_v1 &owner,
    const private_state::request_control_v1 &control,
    const short_stack::entry_v0 *ready_entry);

status_kind retire(engine_state_v1 *state, const owner_key_v1 &owner);

const entry_state_v1 *find(const engine_state_v1 &state,
                           const owner_key_v1 &owner);

uint8_t bank_for_index(uint16_t entry_index);
uint8_t row_for_index(uint16_t entry_index);
uint16_t index_for_bank_row(uint8_t bank, uint8_t row);
target_kind classify_entry(const short_stack::entry_v0 &entry);
const char *status_name(status_kind status);

}  // namespace request_control
}  // namespace v05
}  // namespace rtcore

#endif
