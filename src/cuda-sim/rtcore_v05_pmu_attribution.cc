#include "rtcore_v05_pmu_attribution.h"

#include <cstdlib>
#include <cstring>

namespace rtcore {
namespace v05 {
namespace pmu_attribution {
namespace {

bool target_index(request_control::target_kind target, uint8_t *index) {
  if (index == NULL || target < request_control::kTargetNode ||
      target > request_control::kTargetFrontierControl) {
    return false;
  }
  *index = static_cast<uint8_t>(target - request_control::kTargetNode);
  return true;
}

unsigned popcount16(uint16_t mask) {
  unsigned count = 0;
  while (mask != 0) {
    count += mask & 1u;
    mask = static_cast<uint16_t>(mask >> 1);
  }
  return count;
}

void distribute_population(uint64_t total_weight,
                           const uint16_t *population, unsigned count,
                           uint64_t *destination) {
  uint64_t population_total = 0;
  unsigned last = count;
  for (unsigned index = 0; index < count; ++index) {
    population_total += population[index];
    if (population[index] != 0) last = index;
  }
  if (population_total == 0 || last == count) {
    destination[kRootFaultOrUnknown] += total_weight;
    return;
  }
  uint64_t assigned = 0;
  for (unsigned index = 0; index < count; ++index) {
    if (population[index] == 0) continue;
    const uint64_t share = index == last
                               ? total_weight - assigned
                               : (total_weight * population[index]) /
                                     population_total;
    destination[index] += share;
    assigned += share;
  }
}

void distribute_ready_winners(state_v1 *state, unsigned winner_count) {
  uint64_t assigned_cycle = 0;
  unsigned winner_ordinal = 0;
  for (unsigned target = 0; target < request_control::kTargetCount;
       ++target) {
    const target_cycle_v1 &observation = state->pending_target[target];
    const unsigned target_winners =
        observation.bypass_winners + observation.table_winners;
    for (unsigned winner = 0; winner < target_winners; ++winner) {
      ++winner_ordinal;
      const uint64_t winner_weight =
          winner_ordinal == winner_count
              ? kOneCycleQ16 - assigned_cycle
              : kOneCycleQ16 / winner_count;
      assigned_cycle += winner_weight;
      uint16_t roots = observation.winner_root_mask;
      if (roots == 0) roots = uint16_t{1} << kRootFaultOrUnknown;
      const unsigned root_count = popcount16(roots);
      uint64_t assigned_winner = 0;
      unsigned root_ordinal = 0;
      for (unsigned root = 0; root < kRootCauseCount; ++root) {
        if ((roots & (uint16_t{1} << root)) == 0) continue;
        ++root_ordinal;
        const uint64_t share =
            root_ordinal == root_count
                ? winner_weight - assigned_winner
                : winner_weight / root_count;
        state->root_cause_weight_q16[root] += share;
        assigned_winner += share;
      }
    }
  }
}

bool add_fits(uint64_t base, uint64_t increment) {
  return base <= UINT64_MAX - increment;
}

bool multiply_fits(uint64_t left, uint64_t right) {
  return left == 0 || right <= UINT64_MAX / left;
}

bool idle_interval_counters_fit(
    const state_v1 &state, const idle_interval_snapshot_v1 &snapshot,
    uint64_t cycle_count) {
  if (!multiply_fits(kOneCycleQ16, cycle_count) ||
      !multiply_fits(uint64_t{request_control::kEntryCount}, cycle_count)) {
    return false;
  }
  const uint64_t root_weight = kOneCycleQ16 * cycle_count;
  // distribute_population() multiplies the total weight by an individual
  // population before division.  Bound against the largest legal population
  // so interval accounting cannot wrap in that intermediate expression.
  if (!multiply_fits(root_weight, request_control::kEntryCount) ||
      !add_fits(state.service_cycles, cycle_count) ||
      !add_fits(state.cycle_class_cycles[kCycleNoReadyWinner], cycle_count) ||
      !add_fits(state.diagnostic_scans, cycle_count) ||
      !add_fits(state.diagnostic_entries_scanned,
                uint64_t{request_control::kEntryCount} * cycle_count) ||
      !add_fits(state.diagnostic_invalid_snapshots, cycle_count) ||
      !add_fits(state.active_zero_issue_cycles, cycle_count)) {
    return false;
  }
  for (unsigned root = 0; root < kRootCauseCount; ++root) {
    if (!add_fits(state.root_cause_weight_q16[root], root_weight)) {
      return false;
    }
  }
  for (unsigned bin = 0; bin < kLifecycleBinCount; ++bin) {
    if (!multiply_fits(snapshot.diagnostic.lifecycle_population[bin],
                       cycle_count) ||
        !add_fits(state.diagnostic_lifecycle_population[bin],
                  uint64_t{snapshot.diagnostic.lifecycle_population[bin]} *
                      cycle_count)) {
      return false;
    }
  }
  for (unsigned resource = 0; resource < kResourceCount; ++resource) {
    if (snapshot.resource_observed[resource] == 0) continue;
    const resource_counter_v1 &counter = state.resource[resource];
    if (!multiply_fits(snapshot.resource_occupancy[resource], cycle_count) ||
        !multiply_fits(snapshot.resource_capacity[resource], cycle_count) ||
        !add_fits(counter.occupancy_integral,
                  uint64_t{snapshot.resource_occupancy[resource]} *
                      cycle_count) ||
        !add_fits(counter.capacity_integral,
                  uint64_t{snapshot.resource_capacity[resource]} *
                      cycle_count) ||
        !add_fits(counter.saturated_cycles, cycle_count)) {
      return false;
    }
  }
  return true;
}

void account_no_ready_cycles(state_v1 *state,
                             const diagnostic_snapshot_v1 *diagnostic,
                             uint64_t cycle_count) {
  state->cycle_class_cycles[kCycleNoReadyWinner] += cycle_count;
  state->diagnostic_scans += cycle_count;
  bool diagnostic_valid = diagnostic != NULL && diagnostic->valid == 1 &&
                          diagnostic->total_entries ==
                              request_control::kEntryCount;
  uint32_t lifecycle_total = 0;
  uint32_t live_total = 0;
  uint32_t root_total = 0;
  if (diagnostic_valid) {
    for (unsigned bin = 0; bin < kLifecycleBinCount; ++bin) {
      lifecycle_total += diagnostic->lifecycle_population[bin];
      if (bin != kLifecycleFree) {
        live_total += diagnostic->lifecycle_population[bin];
      }
    }
    for (unsigned root = 0; root < kRootCauseCount; ++root) {
      root_total += diagnostic->root_population[root];
    }
    diagnostic_valid =
        lifecycle_total == request_control::kEntryCount &&
        (live_total == 0 || root_total == live_total);
  }
  state->diagnostic_entries_scanned +=
      uint64_t{request_control::kEntryCount} * cycle_count;
  if (!diagnostic_valid) {
    state->diagnostic_invalid_snapshots += cycle_count;
    state->active_zero_issue_cycles += cycle_count;
    state->root_cause_weight_q16[kRootFaultOrUnknown] +=
        kOneCycleQ16 * cycle_count;
    return;
  }
  for (unsigned bin = 0; bin < kLifecycleBinCount; ++bin) {
    state->diagnostic_lifecycle_population[bin] +=
        uint64_t{diagnostic->lifecycle_population[bin]} * cycle_count;
  }
  if (live_total == 0) {
    if (diagnostic->submit_pending != 0) {
      state->active_zero_issue_cycles += cycle_count;
      state->root_cause_weight_q16[kRootAdmission] +=
          kOneCycleQ16 * cycle_count;
    } else {
      state->root_cause_weight_q16[kRootInactive] +=
          kOneCycleQ16 * cycle_count;
    }
    return;
  }
  state->active_zero_issue_cycles += cycle_count;
  distribute_population(kOneCycleQ16 * cycle_count,
                        diagnostic->root_population, kRootCauseCount,
                        state->root_cause_weight_q16);
}

}  // namespace

bool enabled() {
  // Simulator feature selection is fixed before a run starts.  This helper is
  // called from several per-cycle attribution sites, so reading the process
  // environment on every query adds host work without modeling hardware.
  static const bool enabled = []() {
    const char *value =
        std::getenv("VULKAN_SIM_RTCORE_V05_PMU_ATTRIBUTION_CANDIDATE");
    return value != NULL && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

void initialize(state_v1 *state) {
  if (state == NULL) return;
  std::memset(state, 0, sizeof(*state));
  state->initialized = 1;
}

bool begin_cycle(state_v1 *state, uint64_t service_cycle) {
  if (state == NULL || state->initialized != 1 || state->cycle_open != 0 ||
      (state->service_cycles != 0 && service_cycle <= state->open_cycle)) {
    return false;
  }
  std::memset(state->pending_target, 0, sizeof(state->pending_target));
  std::memset(state->pending_resource_occupancy, 0,
              sizeof(state->pending_resource_occupancy));
  std::memset(state->pending_resource_capacity, 0,
              sizeof(state->pending_resource_capacity));
  std::memset(state->pending_resource_observed, 0,
              sizeof(state->pending_resource_observed));
  state->open_cycle = service_cycle;
  state->cycle_open = 1;
  return true;
}

bool observe_target_issue_width(state_v1 *state,
                                request_control::target_kind target,
                                uint8_t issue_width) {
  uint8_t index = 0;
  if (state == NULL || state->cycle_open != 1 || issue_width == 0 ||
      !target_index(target, &index)) {
    return false;
  }
  state->pending_target[index].issue_width = issue_width;
  return true;
}

bool observe_bypass_candidate(state_v1 *state,
                              request_control::target_kind target,
                              uint16_t count) {
  uint8_t index = 0;
  if (state == NULL || state->cycle_open != 1 ||
      !target_index(target, &index)) {
    return false;
  }
  state->pending_target[index].bypass_candidates = static_cast<uint16_t>(
      state->pending_target[index].bypass_candidates + count);
  return true;
}

bool observe_bypass_winner(state_v1 *state,
                           request_control::target_kind target,
                           uint8_t count) {
  uint8_t index = 0;
  if (state == NULL || state->cycle_open != 1 ||
      !target_index(target, &index) || count > 1 ||
      count > state->pending_target[index].bypass_candidates) {
    return false;
  }
  state->pending_target[index].bypass_winners = count;
  return true;
}

bool observe_table_selection(
    state_v1 *state, request_control::target_kind target,
    const request_control::target_selection_v1 *selection,
    uint16_t residual_bank_candidates) {
  uint8_t index = 0;
  if (state == NULL || state->cycle_open != 1 ||
      !target_index(target, &index)) {
    return false;
  }
  target_cycle_v1 &observation = state->pending_target[index];
  if (observation.bypass_candidates != 0) return false;
  observation.table_candidates =
      selection == NULL ? 0 : selection->bank_candidate_count;
  observation.table_winners =
      selection != NULL && selection->valid != 0 ? 1 : 0;
  observation.residual_bank_candidates = residual_bank_candidates;
  return true;
}

bool observe_table_suppressed_by_bypass(
    state_v1 *state, request_control::target_kind target) {
  uint8_t index = 0;
  if (state == NULL || state->cycle_open != 1 ||
      !target_index(target, &index) ||
      state->pending_target[index].bypass_candidates == 0) {
    return false;
  }
  state->pending_target[index].table_suppressed_by_bypass = 1;
  return true;
}

bool observe_issue(state_v1 *state,
                   request_control::target_kind target,
                   issue_source_kind source, uint8_t count) {
  uint8_t index = 0;
  if (state == NULL || state->cycle_open != 1 ||
      !target_index(target, &index) || count > 1 ||
      source <= kIssueSourceInvalid || source >= kIssueSourceCount) {
    return false;
  }
  target_cycle_v1 &observation = state->pending_target[index];
  if (source == kIssueSourceProducerBypass) {
    if (count > observation.bypass_winners) return false;
    observation.bypass_issues = count;
  } else {
    if (count > observation.table_winners) return false;
    observation.table_issues = count;
  }
  return true;
}

bool observe_reject(state_v1 *state,
                    request_control::target_kind target,
                    uint32_t direct_reason_mask,
                    uint16_t root_cause_mask) {
  uint8_t index = 0;
  if (state == NULL || state->cycle_open != 1 ||
      !target_index(target, &index) ||
      (direct_reason_mask >> kDirectReasonCount) != 0 ||
      (root_cause_mask >> kRootCauseCount) != 0) {
    return false;
  }
  state->pending_target[index].direct_reason_mask |= direct_reason_mask;
  state->pending_target[index].winner_root_mask |= root_cause_mask;
  return true;
}

bool observe_resource(state_v1 *state, resource_kind resource,
                      uint32_t occupancy, uint32_t capacity) {
  if (state == NULL || state->cycle_open != 1 || resource >= kResourceCount ||
      occupancy > capacity) {
    return false;
  }
  state->pending_resource_observed[resource] = 1;
  state->pending_resource_occupancy[resource] = occupancy;
  state->pending_resource_capacity[resource] = capacity;
  return true;
}

bool finalize_cycle(state_v1 *state,
                    const diagnostic_snapshot_v1 *diagnostic) {
  if (state == NULL || state->initialized != 1 || state->cycle_open != 1) {
    return false;
  }
  unsigned winner_count = 0;
  unsigned issued_count = 0;
  for (unsigned target = 0; target < request_control::kTargetCount;
       ++target) {
    const target_cycle_v1 &observation = state->pending_target[target];
    const unsigned winners =
        observation.bypass_winners + observation.table_winners;
    const unsigned issues =
        observation.bypass_issues + observation.table_issues;
    if (winners > 1 || issues > winners ||
        (observation.bypass_winners != 0 &&
         observation.table_winners != 0)) {
      state->cycle_open = 0;
      return false;
    }
    winner_count += winners;
    issued_count += issues;
    target_counter_v1 &counter = state->target[target];
    counter.bypass_candidates += observation.bypass_candidates;
    counter.bypass_winners += observation.bypass_winners;
    counter.bypass_issues += observation.bypass_issues;
    counter.bypass_materialized +=
        observation.bypass_candidates - observation.bypass_issues;
    counter.table_candidates += observation.table_candidates;
    counter.table_winners += observation.table_winners;
    counter.table_issues += observation.table_issues;
    counter.table_suppressed_cycles +=
        observation.table_suppressed_by_bypass;
    counter.residual_bank_candidates +=
        observation.residual_bank_candidates;
    if (issues != 0 && observation.issue_width != 0 &&
        issues == observation.issue_width &&
        observation.residual_bank_candidates != 0) {
      ++counter.issue_width_saturated_cycles;
    }
    if (winners != 0 && issues == 0) {
      ++counter.ready_not_issued_cycles;
    }
    for (unsigned reason = 0; reason < kDirectReasonCount; ++reason) {
      if ((observation.direct_reason_mask & (uint32_t{1} << reason)) == 0) {
        continue;
      }
      ++state->direct_reason_present_cycles[reason];
      state->direct_blocked_winners[reason] += winners;
    }
  }

  for (unsigned resource = 0; resource < kResourceCount; ++resource) {
    if (state->pending_resource_observed[resource] == 0) continue;
    resource_counter_v1 &counter = state->resource[resource];
    const uint32_t occupancy = state->pending_resource_occupancy[resource];
    const uint32_t capacity = state->pending_resource_capacity[resource];
    counter.occupancy_integral += occupancy;
    counter.capacity_integral += capacity;
    if (occupancy > counter.high_water) counter.high_water = occupancy;
    if (capacity != 0 && occupancy == capacity) ++counter.saturated_cycles;
  }

  ++state->service_cycles;
  state->issue_count += issued_count;
  for (unsigned target = 0; target < request_control::kTargetCount;
       ++target) {
    state->issue_count_by_source[kIssueSourceProducerBypass] +=
        state->pending_target[target].bypass_issues;
    state->issue_count_by_source[kIssueSourceTableFallback] +=
        state->pending_target[target].table_issues;
  }

  if (issued_count != 0) {
    ++state->cycle_class_cycles[kCycleIssueProgress];
  } else if (winner_count != 0) {
    ++state->cycle_class_cycles[kCycleReadyNotIssued];
    ++state->active_zero_issue_cycles;
    distribute_ready_winners(state, winner_count);
  } else {
    account_no_ready_cycles(state, diagnostic, 1);
  }
  state->cycle_open = 0;
  return conservation_valid(*state);
}

bool account_idle_interval(state_v1 *state, uint64_t first_service_cycle,
                           uint64_t cycle_count,
                           const idle_interval_snapshot_v1 *snapshot) {
  if (state == NULL || snapshot == NULL || state->initialized != 1 ||
      state->cycle_open != 0 || cycle_count == 0 ||
      first_service_cycle > UINT64_MAX - (cycle_count - 1) ||
      (state->service_cycles != 0 &&
       first_service_cycle <= state->open_cycle)) {
    return false;
  }
  for (unsigned resource = 0; resource < kResourceCount; ++resource) {
    if (snapshot->resource_observed[resource] != 0 &&
        snapshot->resource_occupancy[resource] >
            snapshot->resource_capacity[resource]) {
      return false;
    }
  }
  if (!idle_interval_counters_fit(*state, *snapshot, cycle_count)) {
    return false;
  }

  for (unsigned resource = 0; resource < kResourceCount; ++resource) {
    if (snapshot->resource_observed[resource] == 0) continue;
    resource_counter_v1 &counter = state->resource[resource];
    const uint32_t occupancy = snapshot->resource_occupancy[resource];
    const uint32_t capacity = snapshot->resource_capacity[resource];
    counter.occupancy_integral += uint64_t{occupancy} * cycle_count;
    counter.capacity_integral += uint64_t{capacity} * cycle_count;
    if (occupancy > counter.high_water) counter.high_water = occupancy;
    if (capacity != 0 && occupancy == capacity) {
      counter.saturated_cycles += cycle_count;
    }
  }
  account_no_ready_cycles(state, &snapshot->diagnostic, cycle_count);
  state->service_cycles += cycle_count;
  state->open_cycle = first_service_cycle + cycle_count - 1;
  return conservation_valid(*state);
}

bool conservation_valid(const state_v1 &state) {
  if (state.initialized != 1 || state.cycle_open != 0) return false;
  const uint64_t classified =
      state.cycle_class_cycles[kCycleIssueProgress] +
      state.cycle_class_cycles[kCycleReadyNotIssued] +
      state.cycle_class_cycles[kCycleNoReadyWinner];
  uint64_t active_weight = 0;
  for (unsigned root = 0; root < kRootCauseCount; ++root) {
    if (root == kRootInactive) continue;
    active_weight += state.root_cause_weight_q16[root];
  }
  return classified == state.service_cycles &&
         state.issue_count ==
             state.issue_count_by_source[kIssueSourceProducerBypass] +
                 state.issue_count_by_source[kIssueSourceTableFallback] &&
         active_weight == state.active_zero_issue_cycles * kOneCycleQ16;
}

void accumulate(state_v1 *destination, const state_v1 &source) {
  if (destination == NULL || destination->initialized != 1 ||
      destination->cycle_open != 0 || !conservation_valid(source)) {
    return;
  }
  destination->service_cycles += source.service_cycles;
  destination->active_zero_issue_cycles += source.active_zero_issue_cycles;
  destination->issue_count += source.issue_count;
  destination->diagnostic_scans += source.diagnostic_scans;
  destination->diagnostic_entries_scanned +=
      source.diagnostic_entries_scanned;
  destination->diagnostic_invalid_snapshots +=
      source.diagnostic_invalid_snapshots;
  for (unsigned index = 0; index < kCycleClassCount; ++index) {
    destination->cycle_class_cycles[index] += source.cycle_class_cycles[index];
  }
  for (unsigned index = 0; index < kIssueSourceCount; ++index) {
    destination->issue_count_by_source[index] +=
        source.issue_count_by_source[index];
  }
  for (unsigned index = 0; index < kDirectReasonCount; ++index) {
    destination->direct_reason_present_cycles[index] +=
        source.direct_reason_present_cycles[index];
    destination->direct_blocked_winners[index] +=
        source.direct_blocked_winners[index];
  }
  for (unsigned index = 0; index < kRootCauseCount; ++index) {
    destination->root_cause_weight_q16[index] +=
        source.root_cause_weight_q16[index];
  }
  for (unsigned index = 0; index < kLifecycleBinCount; ++index) {
    destination->diagnostic_lifecycle_population[index] +=
        source.diagnostic_lifecycle_population[index];
  }
  for (unsigned index = 0; index < request_control::kTargetCount; ++index) {
    target_counter_v1 &left = destination->target[index];
    const target_counter_v1 &right = source.target[index];
    left.bypass_candidates += right.bypass_candidates;
    left.bypass_winners += right.bypass_winners;
    left.bypass_issues += right.bypass_issues;
    left.bypass_materialized += right.bypass_materialized;
    left.table_candidates += right.table_candidates;
    left.table_winners += right.table_winners;
    left.table_issues += right.table_issues;
    left.table_suppressed_cycles += right.table_suppressed_cycles;
    left.residual_bank_candidates += right.residual_bank_candidates;
    left.issue_width_saturated_cycles += right.issue_width_saturated_cycles;
    left.ready_not_issued_cycles += right.ready_not_issued_cycles;
  }
  for (unsigned index = 0; index < kResourceCount; ++index) {
    resource_counter_v1 &left = destination->resource[index];
    const resource_counter_v1 &right = source.resource[index];
    left.occupancy_integral += right.occupancy_integral;
    left.capacity_integral += right.capacity_integral;
    left.saturated_cycles += right.saturated_cycles;
    if (right.high_water > left.high_water) left.high_water = right.high_water;
  }
}

void emit_summary(FILE *stream, unsigned owner_hw_sid,
                  const state_v1 &state) {
  if (stream == NULL || state.initialized != 1) return;
  std::fprintf(stream,
               "RTCORE_V05_PMU_ATTRIBUTION_SUMMARY owner_hw_sid=%u "
               "service_cycles=%llu issue_progress_cycles=%llu "
               "ready_not_issued_cycles=%llu no_ready_winner_cycles=%llu "
               "active_zero_issue_cycles=%llu issues=%llu "
               "bypass_issues=%llu table_issues=%llu conservation=%u\n",
               owner_hw_sid,
               static_cast<unsigned long long>(state.service_cycles),
               static_cast<unsigned long long>(
                   state.cycle_class_cycles[kCycleIssueProgress]),
               static_cast<unsigned long long>(
                   state.cycle_class_cycles[kCycleReadyNotIssued]),
               static_cast<unsigned long long>(
                   state.cycle_class_cycles[kCycleNoReadyWinner]),
               static_cast<unsigned long long>(state.active_zero_issue_cycles),
               static_cast<unsigned long long>(state.issue_count),
               static_cast<unsigned long long>(
                   state.issue_count_by_source[kIssueSourceProducerBypass]),
               static_cast<unsigned long long>(
                   state.issue_count_by_source[kIssueSourceTableFallback]),
               conservation_valid(state) ? 1u : 0u);
  std::fprintf(stream,
               "RTCORE_V05_PMU_DIAGNOSTIC owner_hw_sid=%u scans=%llu "
               "entries_scanned=%llu invalid_snapshots=%llu\n",
               owner_hw_sid,
               static_cast<unsigned long long>(state.diagnostic_scans),
               static_cast<unsigned long long>(
                   state.diagnostic_entries_scanned),
               static_cast<unsigned long long>(
                   state.diagnostic_invalid_snapshots));
  for (unsigned target = 0; target < request_control::kTargetCount; ++target) {
    const target_counter_v1 &counter = state.target[target];
    std::fprintf(stream,
                 "RTCORE_V05_PMU_TARGET owner_hw_sid=%u target=%u "
                 "bypass_candidates=%llu bypass_winners=%llu "
                 "bypass_issues=%llu bypass_materialized=%llu "
                 "table_candidates=%llu table_winners=%llu "
                 "table_issues=%llu table_suppressed_cycles=%llu "
                 "residual_bank_candidates=%llu saturated_cycles=%llu "
                 "ready_not_issued_cycles=%llu\n",
                 owner_hw_sid, target + request_control::kTargetNode,
                 static_cast<unsigned long long>(counter.bypass_candidates),
                 static_cast<unsigned long long>(counter.bypass_winners),
                 static_cast<unsigned long long>(counter.bypass_issues),
                 static_cast<unsigned long long>(counter.bypass_materialized),
                 static_cast<unsigned long long>(counter.table_candidates),
                 static_cast<unsigned long long>(counter.table_winners),
                 static_cast<unsigned long long>(counter.table_issues),
                 static_cast<unsigned long long>(
                     counter.table_suppressed_cycles),
                 static_cast<unsigned long long>(
                     counter.residual_bank_candidates),
                 static_cast<unsigned long long>(
                     counter.issue_width_saturated_cycles),
                 static_cast<unsigned long long>(
                     counter.ready_not_issued_cycles));
  }
  for (unsigned reason = 0; reason < kDirectReasonCount; ++reason) {
    if (state.direct_reason_present_cycles[reason] == 0 &&
        state.direct_blocked_winners[reason] == 0) {
      continue;
    }
    std::fprintf(stream,
                 "RTCORE_V05_PMU_DIRECT owner_hw_sid=%u reason=%s "
                 "present_cycles=%llu blocked_winners=%llu\n",
                 owner_hw_sid,
                 direct_reason_name(
                     static_cast<direct_reason_kind>(reason)),
                 static_cast<unsigned long long>(
                     state.direct_reason_present_cycles[reason]),
                 static_cast<unsigned long long>(
                     state.direct_blocked_winners[reason]));
  }
  for (unsigned lifecycle = 0; lifecycle < kLifecycleBinCount;
       ++lifecycle) {
    if (state.diagnostic_lifecycle_population[lifecycle] == 0) continue;
    std::fprintf(stream,
                 "RTCORE_V05_PMU_LIFECYCLE owner_hw_sid=%u lifecycle=%s "
                 "population_integral=%llu\n",
                 owner_hw_sid,
                 lifecycle_bin_name(
                     static_cast<lifecycle_bin_kind>(lifecycle)),
                 static_cast<unsigned long long>(
                     state.diagnostic_lifecycle_population[lifecycle]));
  }
  for (unsigned root = 0; root < kRootCauseCount; ++root) {
    std::fprintf(stream,
                 "RTCORE_V05_PMU_ROOT owner_hw_sid=%u cause=%s "
                 "weight_q16=%llu\n",
                 owner_hw_sid,
                 root_cause_name(static_cast<root_cause_kind>(root)),
                 static_cast<unsigned long long>(
                     state.root_cause_weight_q16[root]));
  }
  for (unsigned resource = 0; resource < kResourceCount; ++resource) {
    const resource_counter_v1 &counter = state.resource[resource];
    if (counter.capacity_integral == 0 && counter.high_water == 0) continue;
    std::fprintf(stream,
                 "RTCORE_V05_PMU_RESOURCE owner_hw_sid=%u resource=%s "
                 "occupancy_integral=%llu capacity_integral=%llu "
                 "high_water=%u saturated_cycles=%llu\n",
                 owner_hw_sid,
                 resource_name(static_cast<resource_kind>(resource)),
                 static_cast<unsigned long long>(counter.occupancy_integral),
                 static_cast<unsigned long long>(counter.capacity_integral),
                 counter.high_water,
                 static_cast<unsigned long long>(counter.saturated_cycles));
  }
}

const char *cycle_class_name(cycle_class_kind cycle_class) {
  static const char *const names[kCycleClassCount] = {
      "ISSUE_PROGRESS", "READY_NOT_ISSUED", "NO_READY_WINNER"};
  return cycle_class < kCycleClassCount ? names[cycle_class] : "INVALID";
}

const char *issue_source_name(issue_source_kind source) {
  static const char *const names[kIssueSourceCount] = {
      "INVALID", "PRODUCER_BYPASS", "TABLE_FALLBACK"};
  return source < kIssueSourceCount ? names[source] : "INVALID";
}

const char *lifecycle_bin_name(lifecycle_bin_kind lifecycle) {
  static const char *const names[kLifecycleBinCount] = {
      "FREE",       "READY",  "OPERAND_WAIT", "EXECUTING",
      "COMMIT_WAIT", "PAUSED", "TERMINAL",     "FAULT"};
  return lifecycle < kLifecycleBinCount ? names[lifecycle] : "INVALID";
}

const char *root_cause_name(root_cause_kind cause) {
  static const char *const names[kRootCauseCount] = {
      "COMPUTE",          "PRIVATE_SHARED", "CACHE_MEMORY",
      "RESULT_AND_CONTROL", "COMPLETION",     "EXTERNAL_SHADER",
      "ADMISSION",        "INACTIVE",       "FAULT_OR_UNKNOWN"};
  return cause < kRootCauseCount ? names[cause] : "INVALID";
}

const char *direct_reason_name(direct_reason_kind reason) {
  static const char *const names[kDirectReasonCount] = {
      "OPERATION_CAPACITY", "RESERVATION_WIDTH", "PIPELINE_BUSY",
      "UNIT_II",            "RESULT_SINK",       "OPERAND_CREDIT",
      "PRIVATE_SHARED",     "MEMORY_CREDIT",     "MEMORY_RESPONSE",
      "RESULT_COMMIT",      "COMPLETION",        "SELECTOR",
      "OWNER_IDENTITY",     "EXTERNAL_SHADER",   "ADMISSION",
      "UNKNOWN"};
  return reason < kDirectReasonCount ? names[reason] : "INVALID";
}

const char *resource_name(resource_kind resource) {
  static const char *const names[kResourceCount] = {
      "SUBMITTED_HEADERS",       "REQUEST_CONTROL",
      "NODE_QUEUE",              "PRIMITIVE_QUEUE",
      "INSTANCE_QUEUE",          "FRONTIER_CONTROL_QUEUE",
      "NODE_EXECUTION",          "PRIMITIVE_EXECUTION",
      "INSTANCE_EXECUTION",      "COMPLEX_STACK_EXECUTION",
      "RESULT_COMMIT",           "PRIVATE_SHARED_INGRESS",
      "PRIVATE_SHARED_OUTSTANDING", "MEMORY_FRONTEND",
      "MEMORY_OUTSTANDING",      "COMPLETION"};
  return resource < kResourceCount ? names[resource] : "INVALID";
}

}  // namespace pmu_attribution
}  // namespace v05
}  // namespace rtcore
