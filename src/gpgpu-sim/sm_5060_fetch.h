#ifndef SM_5060_FETCH_H
#define SM_5060_FETCH_H

#include <stdint.h>

#include <deque>
#include <vector>
#include "../sm_5060_simt.h"

// First-level instruction timing only. Addresses are bytes in the caller's
// program space. Neither the data cache nor the scoreboard owns this state.
namespace sm_5060_fetch {

enum class path { sequential, hit, forwarded, merged, queued };
struct ticket {
  uint64_t pc, requested, lookup, ready;
  path source;
  bool start;
};

class frontend {
 public:
  // No per-warp or cache allocation in the default (disabled) configuration.
  void configure(unsigned warps, unsigned subcores = 4, unsigned lines = 36,
                 bool phase_retry = true);
  bool enabled() const { return !banks.empty(); }
  void release(unsigned warp);
  // Repeated scheduler attempts for a blocked instruction use the same ticket.
  const ticket &request(unsigned warp, uint64_t pc, uint64_t now);
  // Called once on issue, after resolving the architectural successor. A
  // redirect can overlap the simulator's existing wrong-path buffer flush.
  void issued(unsigned warp, unsigned bytes, uint64_t successor, uint64_t now,
              sm_5060_simt::action control = {});
  bool can_issue(unsigned warp, uint64_t pc, uint64_t now) {
    return request(warp, pc, now).ready <= now && slots[warp].issue_after <= now;
  }
  unsigned domain(unsigned warp) const { return warp % banks.size(); }
  bool resident(unsigned warp, uint64_t pc, uint64_t now);

 private:
  struct slot {
    ticket entry{};
    bool active = false;
    uint64_t base = 0;
    unsigned held = 0;
    uint64_t issue_after = 0;
  };
  struct line {
    uint64_t tag, head, valid;
  };
  struct transfer {
    line data;
    uint64_t send, arrival, allocation;
    unsigned position;
  };
  struct lookup {
    uint64_t when;
    unsigned warp, member;
    bool packet;
  };
  struct bank {
    std::deque<line> fifo;
    std::vector<transfer> fills;
    std::deque<lookup> probes;
    std::vector<unsigned> deferred;
    uint64_t lookup_free = 0, bus_free = 0, request_free = 0;
  };
  unsigned capacity = 0;
  bool retry = false;
  std::vector<bank> banks;
  std::vector<slot> slots;
  bool held(unsigned sub, uint64_t tag) const;
  void advance(unsigned sub, uint64_t now);
  const line *find(const bank &b, uint64_t tag) const;
  void allocate(unsigned sub, const line &l);
  void fill(bank &b, uint64_t tag, uint64_t when, unsigned member);
  void send(bank &b, uint64_t now);
  void probe(unsigned sub, lookup &op);
  void arbitrate(unsigned sub, uint64_t head);
  void retry_hit(unsigned warp);
  void restart(unsigned warp, uint64_t pc, uint64_t now, bool start);
  void enqueue(unsigned warp, uint64_t now);
  void cancel(unsigned warp);
};
}  // namespace sm_5060_fetch
#endif
