#ifndef RTCORE_REPLAY_ACTIVITY_H
#define RTCORE_REPLAY_ACTIVITY_H

// Simulator observation only. No model state, scheduling decision or payload.
// Inline definitions also allow the production drivers' standalone tests to
// remain independent of the simulator executable and its profiler library.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>

namespace rtcore { namespace replay_activity {
enum stage {
  advance, base, private139, root, node, result_commit, address,
  instance, primitive, complex, boundary, runtime_writes, sideband, pmu,
  stage_count
};
enum metric {
  loop_iterations, slot_checks, empty_checks, future_checks, eligible_checks,
  issued, captured, committed, sink_wait, ready_visits, new_completion,
  apply_visits, no_grant, reservation_attempt, reservation_retry,
  reservation_accept, retired, due_return, private_write_fire,
  private_write_ack, bank_conflict, inflight_full, request_busy,
  ready_index_insert, ready_index_remove, metric_count
};
inline const char *stage_name(unsigned s) {
  static const char *names[] = {"advance", "base", "private139", "root",
    "node", "result_commit", "address", "instance", "primitive", "complex",
    "boundary", "runtime_writes", "sideband", "pmu"};
  static_assert(sizeof(names) / sizeof(*names) == stage_count, "stage names");
  return names[s];
}
inline const char *metric_name(unsigned m) {
  static const char *names[] = {"loop_iterations", "slot_checks", "empty_checks",
    "future_checks", "eligible_checks", "issued", "captured", "committed",
    "sink_wait", "ready_visits", "new_completion", "apply_visits", "no_grant",
    "reservation_attempt", "reservation_retry", "reservation_accept", "retired",
    "due_return", "private_write_fire", "private_write_ack", "bank_conflict",
    "inflight_full", "request_busy", "ready_index_insert", "ready_index_remove"};
  static_assert(sizeof(names) / sizeof(*names) == metric_count, "metric names");
  return names[m];
}
struct counters {
  uint64_t calls, inclusive_ns, exclusive_ns;
  uint64_t values[metric_count];
};
struct alignas(64) owner_data {
  uint64_t opportunities, samples;
  counters stages[stage_count];
};
struct config {
  FILE *output;
  unsigned owners, period;
  owner_data *data;
};
inline config &configuration() { static config c = {}; return c; }
inline void fail(const char *reason) {
  std::fprintf(stderr, "RTCORE_REPLAY_ACTIVITY_FAULT reason=%s\n", reason);
  std::abort();
}
inline uint64_t cpu_ns() {
  timespec t;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) != 0) fail("clock");
  return uint64_t(t.tv_sec) * 1000000000ull + t.tv_nsec;
}
inline void report() {
  config &c = configuration();
  if (!c.output) return;
  // A stop hook may run between kernels. Keep the observer alive and replace
  // the cumulative snapshot; atexit also reports ordinary CUDA applications.
  if (std::fseek(c.output, 0, SEEK_SET) != 0) fail("output_seek");
  for (unsigned owner = 0; owner < c.owners; ++owner) {
    const owner_data &d = c.data[owner];
    if (!d.opportunities) continue;
    for (unsigned s = 0; s < stage_count; ++s) {
      const counters &n = d.stages[s];
      std::fprintf(c.output, "RTCORE_REPLAY_ACTIVITY schema=1 owner=%u stage=%s "
        "period=%u opportunities=%llu samples=%llu calls=%llu "
        "inclusive_ns=%llu exclusive_ns=%llu", owner, stage_name(s), c.period,
        (unsigned long long)d.opportunities, (unsigned long long)d.samples,
        (unsigned long long)n.calls, (unsigned long long)n.inclusive_ns,
        (unsigned long long)n.exclusive_ns);
      for (unsigned m = 0; m < metric_count; ++m)
        std::fprintf(c.output, " %s=%llu", metric_name(m),
                     (unsigned long long)n.values[m]);
      std::fprintf(c.output, " behavior_changed=0\n");
    }
  }
  if (std::ferror(c.output) || std::fflush(c.output) != 0) fail("output_write");
  const long length = std::ftell(c.output);
  if (length < 0 || ::ftruncate(::fileno(c.output), length) != 0)
    fail("output_truncate");
}
// Called on the coordinator before Workers are created. Reconfiguration is
// allowed for the same owner topology across kernels. Reporting must only
// inspect owners after their Workers have joined.
inline void configure(unsigned owners) {
  const char *path = std::getenv("VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_OUTPUT");
  if (!path || !*path) return;
  config &c = configuration();
  if (c.data) {
    if (owners != c.owners || !c.output) fail("reconfigure");
    return;
  }
  if (owners == 0) fail("configure");
  unsigned long period = 256;
  const char *value = std::getenv("VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_PERIOD");
  if (value) {
    char *end = NULL;
    errno = 0;
    period = std::strtoul(value, &end, 10);
    if (errno || !*value || *end || period == 0 || period > 1048576)
      fail("period");
  }
  c.output = std::fopen(path, "w");
  if (!c.output) fail("output_open");
  c.owners = owners;
  c.period = static_cast<unsigned>(period);
  void *storage = NULL;
  if (posix_memalign(&storage, alignof(owner_data), sizeof(owner_data) * owners))
    fail("allocation");
  c.data = static_cast<owner_data *>(storage);
  std::memset(c.data, 0, sizeof(owner_data) * owners);
  if (std::atexit(report) != 0) fail("atexit");
}
struct frame {
  counters *counter;
  uint64_t children_ns;
};
inline frame *&current_frame() { static thread_local frame *p = NULL; return p; }
inline owner_data *&current_owner() {
  static thread_local owner_data *p = NULL; return p;
}
inline void add(metric m, uint64_t n = 1) {
  frame *f = current_frame();
  if (f) f->counter->values[m] += n;
}
// Each actual slot probe belongs to exactly one of these three categories.
// Eligibility is temporal only; it does not assert downstream acceptability.
inline void visit(bool valid, bool due) {
  if (!current_frame()) return;
  add(slot_checks);
  add(!valid ? empty_checks : !due ? future_checks : eligible_checks);
}
class scope {
 public:
  explicit scope(stage s) : parent_(current_frame()), start_(0), active_(false) {
    owner_data *d = current_owner();
    if (!d) return;
    frame_.counter = &d->stages[s];
    frame_.children_ns = 0;
    ++frame_.counter->calls;
    current_frame() = &frame_;
    active_ = true;
    start_ = cpu_ns();
  }
  ~scope() {
    if (!active_) return;
    const uint64_t duration = cpu_ns() - start_;
    if (duration < frame_.children_ns) fail("nested_clock");
    frame_.counter->inclusive_ns += duration;
    frame_.counter->exclusive_ns += duration - frame_.children_ns;
    if (parent_) parent_->children_ns += duration;
    current_frame() = parent_;
  }
  scope(const scope &) = delete;
  scope &operator=(const scope &) = delete;
 private:
  frame frame_;
  frame *parent_;
  uint64_t start_;
  bool active_;
};
class owner_scope {
 public:
  owner_scope(unsigned sid, uint64_t cycle) : active_(false) {
    config &c = configuration();
    if (!c.output) return;
    if (sid >= c.owners || current_owner() || current_frame()) fail("owner_scope");
    owner_data &d = c.data[sid];
    ++d.opportunities;
    if ((cycle % c.period + (uint64_t(sid) * 17) % c.period) % c.period)
      return;
    ++d.samples;
    current_owner() = &d;
    active_ = true;
  }
  ~owner_scope() {
    if (active_) {
      if (current_frame()) fail("unclosed_scope");
      current_owner() = NULL;
    }
  }
  owner_scope(const owner_scope &) = delete;
  owner_scope &operator=(const owner_scope &) = delete;
 private:
  bool active_;
};
}}  // namespace rtcore::replay_activity
#endif
