#ifndef RTCORE_PMU_OBSERVER_INTERFACE_H
#define RTCORE_PMU_OBSERVER_INTERFACE_H
// O-only full CORE clock observer. It does not request replay/functional work.
extern "C" void rtcore_backend_pmu_fact_clock(unsigned owner_hw_sid,
                                             unsigned long long cycle);
extern "C" void rtcore_backend_pmu_fact_cycle_end(unsigned owner_hw_sid,
                                                 unsigned long long cycle);
#endif
