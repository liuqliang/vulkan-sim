#ifndef SM_GLOBAL_MEMORY_ORDER_H
#define SM_GLOBAL_MEMORY_ORDER_H
#include <cassert>
#include <cstdint>
#include <deque>
#include <map>

// M/V references to existing instructions, not a new hardware request buffer.
// Model the per-warp program-order eligibility of the existing collector ->
// LSU path. Payloads stay in the original pipeline registers; there is no ACK
// dependency, extra capacity/port, global ordering or new pipeline stage.
class sm_global_memory_order {
 public:
  void issue(unsigned warp, uint64_t uid) {
    auto &q = pending_[warp];
    assert(q.empty() || q.back() < uid);
    q.push_back(uid);
  }
  bool eligible(unsigned warp, uint64_t uid) const {
    const auto it = pending_.find(warp);
    assert(it != pending_.end() && !it->second.empty());
    return it->second.front() == uid;
  }
  void dispatch(unsigned warp, uint64_t uid) {
    assert(eligible(warp, uid));
    auto it = pending_.find(warp);
    it->second.pop_front();
    if (it->second.empty()) pending_.erase(it);
  }
  bool empty() const { return pending_.empty(); }
 private:
  std::map<unsigned, std::deque<uint64_t>> pending_;
};
#endif
