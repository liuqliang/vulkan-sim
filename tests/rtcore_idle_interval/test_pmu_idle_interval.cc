#include <cassert>
#include <cstdint>
#include <cstring>

#include "../../src/cuda-sim/rtcore_v05_pmu_attribution.h"

namespace pmu = rtcore::v05::pmu_attribution;
namespace control = rtcore::v05::request_control;

static pmu::idle_interval_snapshot_v1 make_snapshot(bool live,
                                                    bool submit_pending) {
  pmu::idle_interval_snapshot_v1 snapshot = {};
  snapshot.diagnostic.valid = 1;
  snapshot.diagnostic.total_entries = control::kEntryCount;
  snapshot.diagnostic.submit_pending = submit_pending ? 1 : 0;
  if (live) {
    snapshot.diagnostic.lifecycle_population[pmu::kLifecycleExecuting] = 2;
    snapshot.diagnostic.lifecycle_population[pmu::kLifecycleFree] =
        control::kEntryCount - 2;
    snapshot.diagnostic.root_population[pmu::kRootCompute] = 1;
    snapshot.diagnostic.root_population[pmu::kRootCacheMemory] = 1;
  } else {
    snapshot.diagnostic.lifecycle_population[pmu::kLifecycleFree] =
        control::kEntryCount;
  }
  snapshot.resource_observed[pmu::kResourceNodeExecution] = 1;
  snapshot.resource_occupancy[pmu::kResourceNodeExecution] = 2;
  snapshot.resource_capacity[pmu::kResourceNodeExecution] = 4;
  snapshot.resource_observed[pmu::kResourcePrimitiveExecution] = 1;
  snapshot.resource_occupancy[pmu::kResourcePrimitiveExecution] = 4;
  snapshot.resource_capacity[pmu::kResourcePrimitiveExecution] = 4;
  return snapshot;
}

static void account_one_cycle(
    pmu::state_v1 *state, uint64_t cycle,
    const pmu::idle_interval_snapshot_v1 &snapshot) {
  assert(pmu::begin_cycle(state, cycle));
  for (unsigned resource = 0; resource < pmu::kResourceCount; ++resource) {
    if (snapshot.resource_observed[resource] == 0) continue;
    assert(pmu::observe_resource(
        state, static_cast<pmu::resource_kind>(resource),
        snapshot.resource_occupancy[resource],
        snapshot.resource_capacity[resource]));
  }
  assert(pmu::finalize_cycle(state, &snapshot.diagnostic));
}

static void assert_equivalent(const pmu::state_v1 &left,
                              const pmu::state_v1 &right) {
  assert(left.open_cycle == right.open_cycle);
  assert(left.service_cycles == right.service_cycles);
  assert(left.active_zero_issue_cycles == right.active_zero_issue_cycles);
  assert(left.issue_count == right.issue_count);
  assert(left.diagnostic_scans == right.diagnostic_scans);
  assert(left.diagnostic_entries_scanned == right.diagnostic_entries_scanned);
  assert(left.diagnostic_invalid_snapshots ==
         right.diagnostic_invalid_snapshots);
  assert(std::memcmp(left.cycle_class_cycles, right.cycle_class_cycles,
                     sizeof(left.cycle_class_cycles)) == 0);
  assert(std::memcmp(left.root_cause_weight_q16,
                     right.root_cause_weight_q16,
                     sizeof(left.root_cause_weight_q16)) == 0);
  assert(std::memcmp(left.diagnostic_lifecycle_population,
                     right.diagnostic_lifecycle_population,
                     sizeof(left.diagnostic_lifecycle_population)) == 0);
  assert(std::memcmp(left.resource, right.resource,
                     sizeof(left.resource)) == 0);
  assert(pmu::conservation_valid(left));
  assert(pmu::conservation_valid(right));
}

static void compare_interval(bool live, bool submit_pending) {
  pmu::state_v1 repeated = {};
  pmu::state_v1 interval = {};
  pmu::initialize(&repeated);
  pmu::initialize(&interval);
  const pmu::idle_interval_snapshot_v1 snapshot =
      make_snapshot(live, submit_pending);
  for (uint64_t cycle = 11; cycle != 18; ++cycle) {
    account_one_cycle(&repeated, cycle, snapshot);
  }
  assert(pmu::account_idle_interval(&interval, 11, 7, &snapshot));
  assert_equivalent(repeated, interval);
  assert(pmu::begin_cycle(&repeated, 18));
  assert(pmu::begin_cycle(&interval, 18));
}

int main() {
  compare_interval(false, false);
  compare_interval(false, true);
  compare_interval(true, false);

  pmu::state_v1 state = {};
  pmu::initialize(&state);
  pmu::idle_interval_snapshot_v1 snapshot = make_snapshot(false, false);
  assert(!pmu::account_idle_interval(&state, 1, 0, &snapshot));
  snapshot.resource_occupancy[pmu::kResourceNodeExecution] = 5;
  assert(!pmu::account_idle_interval(&state, 1, 1, &snapshot));
  snapshot = make_snapshot(false, false);
  assert(pmu::account_idle_interval(&state, 5, 3, &snapshot));
  assert(!pmu::account_idle_interval(&state, 7, 1, &snapshot));
  assert(!pmu::account_idle_interval(&state, UINT64_MAX, 2, &snapshot));
  pmu::state_v1 overflow = {};
  pmu::initialize(&overflow);
  const uint64_t maximum_scaled_interval =
      UINT64_MAX / pmu::kOneCycleQ16 / control::kEntryCount;
  assert(!pmu::account_idle_interval(
      &overflow, 1, maximum_scaled_interval + 1, &snapshot));
  return 0;
}
