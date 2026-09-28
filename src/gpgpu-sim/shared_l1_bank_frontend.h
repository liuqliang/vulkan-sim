#ifndef SHARED_L1_BANK_FRONTEND_H
#define SHARED_L1_BANK_FRONTEND_H

#include <cassert>
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>
#include <vector>

// Software-only common receive side. Source identity is captured by the
// callback for completion routing, never used to choose a bank winner.
class shared_l1_bank_frontend {
 public:
  typedef std::function<bool(uint64_t)> service;
  shared_l1_bank_frontend() : last_cycle_(0), cycled_(false), pending_count_(0) {}
  void configure(unsigned banks, unsigned latency) {
    assert(banks && latency);
    if (!pending_.empty()) {
      assert(pending_.size() == banks && pipe_[0].size() == latency);
      return;
    }
    pending_.resize(banks);
    pipe_.resize(banks, std::vector<service>(latency));
  }
  void enqueue(unsigned bank, uint64_t cycle, service operation) {
    assert(bank < pending_.size() && operation);
    pending_[bank].push_back(entry{cycle, std::move(operation)});
    ++pending_count_;
  }
  unsigned cycle(uint64_t now) {
    if (cycled_ && now == last_cycle_) return 0;
    assert(!cycled_ || now > last_cycle_);
    cycled_ = true;
    last_cycle_ = now;
    unsigned accepted = 0;
    for (unsigned bank = 0; bank < pipe_.size(); ++bank) {
      std::vector<service> &stages = pipe_[bank];
      if (stages[0] && stages[0](now)) {
        stages[0] = service();
        assert(pending_count_ != 0);
        --pending_count_;
        ++accepted;
      }
      for (unsigned i = 0; i + 1 < stages.size(); ++i) {
        if (!stages[i]) {
          stages[i] = std::move(stages[i + 1]);
          stages[i + 1] = service();
        }
      }
      // Both producers become visible next cycle, independent of function
      // execution order. No capacity gate is added to software pending buckets.
      if (!stages.back() && !pending_[bank].empty() &&
          pending_[bank].front().arrival < now) {
        stages.back() = std::move(pending_[bank].front().operation);
        pending_[bank].pop_front();
      }
    }
    return accepted;
  }
  unsigned pending() const {
    return pending_count_;
  }

 private:
  struct entry { uint64_t arrival; service operation; };
  std::vector<std::deque<entry> > pending_;
  std::vector<std::vector<service> > pipe_;
  uint64_t last_cycle_;
  bool cycled_;
  unsigned pending_count_;
};

#endif
