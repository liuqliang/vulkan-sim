#ifndef RT_LEGACY_OWNER_STATS_H
#define RT_LEGACY_OWNER_STATS_H

#include <algorithm>

// Host observation only. One row per SM; aggregate only after workers join.
// Never resize the owner collection while any worker can access a row.
template <unsigned WarpStatuses, unsigned RayStatuses>
struct rt_legacy_owner_stats {
  unsigned long long rt_total_warp_latency = 0;
  unsigned long long rt_total_thread_latency = 0;
  double rt_total_simt_efficiency = 0;
  unsigned rt_total_warps = 0;
  unsigned long long rt_writes = 0;
  unsigned rt_max_store_q = 0;
  unsigned rt_warp_dist[11] = {};
  unsigned empty_warp_dist[11] = {};
  unsigned n_rt_warps = 0, n_shd_warps = 0, n_empty_warps = 0;
  unsigned long long rt_latency_dist[WarpStatuses][RayStatuses] = {};
  unsigned rt_latency_counter = 0;

  void add_rt_latency_dist(const unsigned *update) {
    for (unsigned i = 0; i < WarpStatuses; ++i)
      for (unsigned j = 0; j < RayStatuses; ++j)
        rt_latency_dist[i][j] += update[i * RayStatuses + j];
    ++rt_latency_counter;
  }

  void add(const rt_legacy_owner_stats &other) {
    rt_total_warp_latency += other.rt_total_warp_latency;
    rt_total_thread_latency += other.rt_total_thread_latency;
    rt_total_simt_efficiency += other.rt_total_simt_efficiency;
    rt_total_warps += other.rt_total_warps;
    rt_writes += other.rt_writes;
    rt_max_store_q = std::max(rt_max_store_q, other.rt_max_store_q);
    n_rt_warps += other.n_rt_warps;
    n_shd_warps += other.n_shd_warps;
    n_empty_warps += other.n_empty_warps;
    rt_latency_counter += other.rt_latency_counter;
    for (unsigned i = 0; i < 11; ++i) {
      rt_warp_dist[i] += other.rt_warp_dist[i];
      empty_warp_dist[i] += other.empty_warp_dist[i];
    }
    for (unsigned i = 0; i < WarpStatuses; ++i)
      for (unsigned j = 0; j < RayStatuses; ++j)
        rt_latency_dist[i][j] += other.rt_latency_dist[i][j];
  }
};

#endif
