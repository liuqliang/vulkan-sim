#ifndef VSIM_LAUNCH_CHECKS_H
#define VSIM_LAUNCH_CHECKS_H

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "vsim_driver.h"

class ptx_thread_info;

// Host validation only. The blocking queue keeps the pipeline and SBT alive
// while all worker threads use this dispatch's immutable limits.
struct vsim_launch_checks {
  explicit vsim_launch_checks(const vsim_rt_limits &input)
      : limits(input), peak(0) {}

  const vsim_rt_limits limits;
  std::atomic<uint64_t> peak;

  void frame(uint64_t required, const char *function) {
    if (required > limits.stack_bytes) {
      fprintf(stderr,
              "NVK_SIM_STACK_OVERFLOW budget=%llu required=%llu function=%s\n",
              (unsigned long long)limits.stack_bytes,
              (unsigned long long)required, function);
      std::abort();
    }
    uint64_t seen = peak.load(std::memory_order_relaxed);
    while (seen < required && !peak.compare_exchange_weak(
                                  seen, required, std::memory_order_relaxed)) {
    }
  }

  void diagnose_trap(ptx_thread_info *thread) const;

  void record(bool miss, uint32_t selector, uint64_t address) const {
    const unsigned region = miss ? 1 : 2;
    const vsim_sbt &s = limits.tables[region];
    // Validate the actual selected record, even when the next allocation or
    // another table is contiguous and holds an otherwise valid handle.
    const char *reason = "outside_region";
    if (s.stride && s.size >= 32 && selector <= (s.size - 32) / s.stride &&
        address == s.device + selector * s.stride) {
      auto *handle = static_cast<const uint8_t *>(s.host) + selector * s.stride;
      if (limits.valid_group(limits.pipeline, region, handle)) return;
      const uint8_t zero[32] = {};
      reason = std::memcmp(handle, zero, sizeof(zero)) == 0
                   ? "unsupported_zero_group"
                   : "invalid_pipeline_group";
    }
    fprintf(stderr,
            "NVK_SIM_SBT_SELECTION region=%u selector=%u address=0x%llx reason=%s\n",
            region, selector, (unsigned long long)address, reason);
    std::abort();
  }
};
#endif
