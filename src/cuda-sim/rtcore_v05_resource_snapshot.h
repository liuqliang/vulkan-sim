#ifndef RTCORE_V05_RESOURCE_SNAPSHOT_H
#define RTCORE_V05_RESOURCE_SNAPSHOT_H

#include <cstdint>

namespace rtcore {
namespace v05 {
namespace resources {
// Read on the simulator worker at a stable boundary. This interface neither
// allocates/releases resources nor depends on any monitoring feature.
struct snapshot_v1 {
  uint64_t request_control;
  uint64_t result_commit;
  uint64_t live_operations;
  uint64_t pending_commits;
  uint64_t terminal_reads;
  uint64_t complex_operations;
  uint64_t complex_reservation_index;
  uint64_t resident_warps;
  uint64_t active_lanes;
  uint64_t complex_reserved;
  uint64_t complex_issued;
  uint64_t complex_result_accepted;
  uint64_t complex_retired;
};

inline bool quiescent(const snapshot_v1 &s) {
  return s.request_control == 0 && s.result_commit == 0 &&
         s.live_operations == 0 && s.pending_commits == 0 &&
         s.terminal_reads == 0 && s.complex_operations == 0 &&
         s.complex_reservation_index == 0 && s.resident_warps == 0 &&
         s.active_lanes == 0;
}

inline bool lifecycle_conserved(const snapshot_v1 &s) {
  return s.complex_reserved == s.complex_issued &&
         s.complex_issued == s.complex_result_accepted &&
         s.complex_result_accepted == s.complex_retired;
}

snapshot_v1 snapshot();
}  // namespace resources
}  // namespace v05
}  // namespace rtcore
#endif
