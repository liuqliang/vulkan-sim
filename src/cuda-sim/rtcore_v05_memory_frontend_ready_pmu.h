#ifndef RTCORE_V05_MEMORY_FRONTEND_READY_PMU_H
#define RTCORE_V05_MEMORY_FRONTEND_READY_PMU_H

#include <cstdint>

namespace rtcore {
namespace v05 {
namespace memory_frontend_ready_pmu {

static const unsigned kHistogramBins = 6;
static const unsigned kOverflowBin = 5;

inline unsigned histogram_bin(uint32_t width) {
  return width <= 4u ? width : kOverflowBin;
}

struct cycle_sample_v1 {
  bool rt_active;
  uint32_t issue_budget;
  uint32_t offer_transport_width;
  uint32_t ready_requests;
  uint32_t shared_ready_requests;
  uint32_t offer_attempts;
  uint32_t accepted_requests;
  uint32_t shared_accepted_requests;
  uint32_t deferred_requests;
  uint32_t shared_ingress_blocked_requests;
  uint32_t l1d_arbiter_blocked_requests;
  uint32_t l1d_data_port_blocked_requests;
  uint32_t l1d_reservation_blocked_requests;
};

struct stats_v1 {
  uint32_t issue_budget;
  uint32_t offer_transport_width;
  uint64_t service_cycles;
  uint64_t rt_active_cycles;
  uint64_t ready_request_slots;
  uint64_t shared_ready_request_slots;
  uint64_t accepted_requests;
  uint64_t shared_accepted_requests;
  uint64_t deferred_request_slots;
  uint64_t ready_ge2_cycles;
  uint64_t shared_ready_ge2_cycles;
  uint64_t ready_above_transport_width_cycles;
  uint64_t ready_above_transport_width_slots;
  uint64_t shared_ready_above_transport_width_cycles;
  uint64_t shared_ready_above_transport_width_slots;
  uint64_t offer_attempts;
  uint64_t accepted_ge2_cycles;
  uint64_t shared_accepted_ge2_cycles;
  uint64_t budget_limited_cycles;
  uint64_t budget_limited_request_slots;
  uint64_t shared_ingress_blocked_cycles;
  uint64_t shared_ingress_blocked_requests;
  uint64_t l1d_arbiter_blocked_cycles;
  uint64_t l1d_arbiter_blocked_requests;
  uint64_t l1d_data_port_blocked_cycles;
  uint64_t l1d_data_port_blocked_requests;
  uint64_t l1d_reservation_blocked_cycles;
  uint64_t l1d_reservation_blocked_requests;
  uint32_t max_ready_requests;
  uint32_t max_shared_ready_requests;
  uint32_t max_deferred_requests;
  uint64_t ready_width_cycles[kHistogramBins];
  uint64_t active_ready_width_cycles[kHistogramBins];
  uint64_t shared_ready_width_cycles[kHistogramBins];
  uint64_t offer_attempt_width_cycles[kHistogramBins];
  uint64_t accepted_width_cycles[kHistogramBins];
  uint64_t shared_accepted_width_cycles[kHistogramBins];
};

inline bool sample_valid(const cycle_sample_v1 &sample) {
  return sample.issue_budget != 0u && sample.offer_transport_width != 0u &&
         sample.offer_transport_width <= sample.issue_budget &&
         sample.shared_ready_requests <= sample.ready_requests &&
         sample.shared_accepted_requests <= sample.accepted_requests &&
         sample.accepted_requests <= sample.offer_attempts &&
         sample.offer_attempts <= sample.ready_requests;
}

inline bool observe(stats_v1 *stats, const cycle_sample_v1 &sample) {
  if (stats == 0 || !sample_valid(sample)) return false;
  if (stats->issue_budget == 0u) {
    stats->issue_budget = sample.issue_budget;
  } else if (stats->issue_budget != sample.issue_budget) {
    return false;
  }
  if (stats->offer_transport_width == 0u) {
    stats->offer_transport_width = sample.offer_transport_width;
  } else if (stats->offer_transport_width != sample.offer_transport_width) {
    return false;
  }
  ++stats->service_cycles;
  ++stats->ready_width_cycles[histogram_bin(sample.ready_requests)];
  ++stats->shared_ready_width_cycles[
      histogram_bin(sample.shared_ready_requests)];
  ++stats->offer_attempt_width_cycles[
      histogram_bin(sample.offer_attempts)];
  ++stats->accepted_width_cycles[
      histogram_bin(sample.accepted_requests)];
  ++stats->shared_accepted_width_cycles[
      histogram_bin(sample.shared_accepted_requests)];
  if (sample.rt_active) {
    ++stats->rt_active_cycles;
    ++stats->active_ready_width_cycles[
        histogram_bin(sample.ready_requests)];
  }
  stats->ready_request_slots += sample.ready_requests;
  stats->shared_ready_request_slots += sample.shared_ready_requests;
  stats->offer_attempts += sample.offer_attempts;
  stats->accepted_requests += sample.accepted_requests;
  stats->shared_accepted_requests += sample.shared_accepted_requests;
  stats->deferred_request_slots += sample.deferred_requests;
  if (sample.ready_requests >= 2u) ++stats->ready_ge2_cycles;
  if (sample.shared_ready_requests >= 2u) ++stats->shared_ready_ge2_cycles;
  if (sample.ready_requests > sample.offer_transport_width) {
    ++stats->ready_above_transport_width_cycles;
    stats->ready_above_transport_width_slots +=
        sample.ready_requests - sample.offer_transport_width;
  }
  if (sample.shared_ready_requests > sample.offer_transport_width) {
    ++stats->shared_ready_above_transport_width_cycles;
    stats->shared_ready_above_transport_width_slots +=
        sample.shared_ready_requests - sample.offer_transport_width;
  }
  if (sample.accepted_requests >= 2u) ++stats->accepted_ge2_cycles;
  if (sample.shared_accepted_requests >= 2u) {
    ++stats->shared_accepted_ge2_cycles;
  }
  if (sample.deferred_requests != 0u &&
      sample.accepted_requests >= sample.issue_budget) {
    ++stats->budget_limited_cycles;
    stats->budget_limited_request_slots += sample.deferred_requests;
  }
  if (sample.shared_ingress_blocked_requests != 0u) {
    ++stats->shared_ingress_blocked_cycles;
    stats->shared_ingress_blocked_requests +=
        sample.shared_ingress_blocked_requests;
  }
  if (sample.l1d_arbiter_blocked_requests != 0u) {
    ++stats->l1d_arbiter_blocked_cycles;
    stats->l1d_arbiter_blocked_requests +=
        sample.l1d_arbiter_blocked_requests;
  }
  if (sample.l1d_data_port_blocked_requests != 0u) {
    ++stats->l1d_data_port_blocked_cycles;
    stats->l1d_data_port_blocked_requests +=
        sample.l1d_data_port_blocked_requests;
  }
  if (sample.l1d_reservation_blocked_requests != 0u) {
    ++stats->l1d_reservation_blocked_cycles;
    stats->l1d_reservation_blocked_requests +=
        sample.l1d_reservation_blocked_requests;
  }
  if (sample.ready_requests > stats->max_ready_requests) {
    stats->max_ready_requests = sample.ready_requests;
  }
  if (sample.shared_ready_requests > stats->max_shared_ready_requests) {
    stats->max_shared_ready_requests = sample.shared_ready_requests;
  }
  if (sample.deferred_requests > stats->max_deferred_requests) {
    stats->max_deferred_requests = sample.deferred_requests;
  }
  return true;
}

inline bool merge(stats_v1 *aggregate, const stats_v1 &source) {
  if (aggregate == 0 || source.issue_budget == 0u) return false;
  if (aggregate->issue_budget == 0u) {
    aggregate->issue_budget = source.issue_budget;
  } else if (aggregate->issue_budget != source.issue_budget) {
    return false;
  }
  if (aggregate->offer_transport_width == 0u) {
    aggregate->offer_transport_width = source.offer_transport_width;
  } else if (aggregate->offer_transport_width !=
             source.offer_transport_width) {
    return false;
  }
#define RTCORE_V05_FRONTEND_PMU_ADD(field) aggregate->field += source.field
  RTCORE_V05_FRONTEND_PMU_ADD(service_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(rt_active_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(ready_request_slots);
  RTCORE_V05_FRONTEND_PMU_ADD(shared_ready_request_slots);
  RTCORE_V05_FRONTEND_PMU_ADD(accepted_requests);
  RTCORE_V05_FRONTEND_PMU_ADD(shared_accepted_requests);
  RTCORE_V05_FRONTEND_PMU_ADD(deferred_request_slots);
  RTCORE_V05_FRONTEND_PMU_ADD(ready_ge2_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(shared_ready_ge2_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(ready_above_transport_width_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(ready_above_transport_width_slots);
  RTCORE_V05_FRONTEND_PMU_ADD(shared_ready_above_transport_width_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(shared_ready_above_transport_width_slots);
  RTCORE_V05_FRONTEND_PMU_ADD(offer_attempts);
  RTCORE_V05_FRONTEND_PMU_ADD(accepted_ge2_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(shared_accepted_ge2_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(budget_limited_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(budget_limited_request_slots);
  RTCORE_V05_FRONTEND_PMU_ADD(shared_ingress_blocked_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(shared_ingress_blocked_requests);
  RTCORE_V05_FRONTEND_PMU_ADD(l1d_arbiter_blocked_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(l1d_arbiter_blocked_requests);
  RTCORE_V05_FRONTEND_PMU_ADD(l1d_data_port_blocked_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(l1d_data_port_blocked_requests);
  RTCORE_V05_FRONTEND_PMU_ADD(l1d_reservation_blocked_cycles);
  RTCORE_V05_FRONTEND_PMU_ADD(l1d_reservation_blocked_requests);
#undef RTCORE_V05_FRONTEND_PMU_ADD
  for (unsigned bin = 0; bin < kHistogramBins; ++bin) {
    aggregate->ready_width_cycles[bin] += source.ready_width_cycles[bin];
    aggregate->active_ready_width_cycles[bin] +=
        source.active_ready_width_cycles[bin];
    aggregate->shared_ready_width_cycles[bin] +=
        source.shared_ready_width_cycles[bin];
    aggregate->offer_attempt_width_cycles[bin] +=
        source.offer_attempt_width_cycles[bin];
    aggregate->accepted_width_cycles[bin] +=
        source.accepted_width_cycles[bin];
    aggregate->shared_accepted_width_cycles[bin] +=
        source.shared_accepted_width_cycles[bin];
  }
  if (source.max_ready_requests > aggregate->max_ready_requests) {
    aggregate->max_ready_requests = source.max_ready_requests;
  }
  if (source.max_shared_ready_requests >
      aggregate->max_shared_ready_requests) {
    aggregate->max_shared_ready_requests = source.max_shared_ready_requests;
  }
  if (source.max_deferred_requests > aggregate->max_deferred_requests) {
    aggregate->max_deferred_requests = source.max_deferred_requests;
  }
  return true;
}

inline bool valid(const stats_v1 &stats) {
  if (stats.issue_budget == 0u || stats.offer_transport_width == 0u) {
    return stats.issue_budget == 0u && stats.offer_transport_width == 0u &&
           stats.service_cycles == 0u;
  }
  if (stats.offer_transport_width > stats.issue_budget) return false;
  uint64_t ready_cycles = 0;
  uint64_t active_cycles = 0;
  uint64_t shared_ready_cycles = 0;
  uint64_t offer_attempt_cycles = 0;
  uint64_t accepted_cycles = 0;
  uint64_t shared_accepted_cycles = 0;
  for (unsigned bin = 0; bin < kHistogramBins; ++bin) {
    ready_cycles += stats.ready_width_cycles[bin];
    active_cycles += stats.active_ready_width_cycles[bin];
    shared_ready_cycles += stats.shared_ready_width_cycles[bin];
    offer_attempt_cycles += stats.offer_attempt_width_cycles[bin];
    accepted_cycles += stats.accepted_width_cycles[bin];
    shared_accepted_cycles += stats.shared_accepted_width_cycles[bin];
  }
  return ready_cycles == stats.service_cycles &&
         active_cycles == stats.rt_active_cycles &&
         shared_ready_cycles == stats.service_cycles &&
         offer_attempt_cycles == stats.service_cycles &&
         accepted_cycles == stats.service_cycles &&
         shared_accepted_cycles == stats.service_cycles &&
         stats.rt_active_cycles <= stats.service_cycles &&
         stats.shared_ready_request_slots <= stats.ready_request_slots &&
         stats.offer_attempts <= stats.ready_request_slots &&
         stats.shared_accepted_requests <= stats.accepted_requests &&
         stats.accepted_requests <= stats.offer_attempts &&
         stats.accepted_requests <= stats.ready_request_slots &&
         stats.shared_accepted_requests <= stats.shared_ready_request_slots &&
         stats.shared_ready_ge2_cycles <= stats.ready_ge2_cycles &&
         stats.shared_accepted_ge2_cycles <= stats.accepted_ge2_cycles;
}

}  // namespace memory_frontend_ready_pmu
}  // namespace v05
}  // namespace rtcore

#endif
