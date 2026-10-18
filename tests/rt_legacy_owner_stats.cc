#include "../src/gpgpu-sim/rt_legacy_owner_stats.h"
#include <cassert>
#include <thread>
#include <vector>

int main() {
  typedef rt_legacy_owner_stats<2, 3> row;
  std::vector<row> owners(8);
  std::vector<std::thread> workers;
  for (unsigned sid = 0; sid < owners.size(); ++sid) {
    workers.emplace_back([&, sid] {
      row &r = owners[sid];
      const unsigned latency[] = {1, 2, 3, 4, 5, 6};
      for (unsigned i = 0; i < 10000; ++i) {
        ++r.rt_total_warps;
        r.rt_total_warp_latency += sid + 1;
        r.rt_total_thread_latency += 2;
        r.rt_total_simt_efficiency += 0.5;
        ++r.rt_writes;
        ++r.rt_warp_dist[sid];
        ++r.empty_warp_dist[10 - sid];
        r.rt_max_store_q = sid + 1;
        r.add_rt_latency_dist(latency);
      }
    });
  }
  for (auto &worker : workers) worker.join();
  for (unsigned repeat = 0; repeat < 2; ++repeat) {
    row sum;
    for (const auto &owner : owners) sum.add(owner);
    assert(sum.rt_total_warps == 80000);
    assert(sum.rt_total_warp_latency == 360000);
    assert(sum.rt_total_thread_latency == 160000);
    assert(sum.rt_total_simt_efficiency == 40000);
    assert(sum.rt_writes == 80000 && sum.rt_max_store_q == 8);
    assert(sum.rt_latency_counter == 80000);
    for (unsigned i = 0; i < 2; ++i)
      for (unsigned j = 0; j < 3; ++j)
        assert(sum.rt_latency_dist[i][j] == 80000 * (i * 3 + j + 1));
    for (unsigned i = 0; i < 11; ++i) {
      assert(sum.rt_warp_dist[i] == (i < 8 ? 10000u : 0u));
      assert(sum.empty_warp_dist[i] == (i >= 3 ? 10000u : 0u));
    }
  }
}
