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
  shared_l1_bank_frontend() : last_cycle_(0), cycled_(false), pending_count_(0), prefer_write_(false) {}
  void configure(unsigned banks, unsigned latency) {
    assert(banks && latency);
    if (!pending_.empty()) {
      assert(pending_.size() == banks && pipe_[0].size() == latency);
      return;
    }
    pending_.resize(banks);
    pipe_.resize(banks, std::vector<entry>(latency));
  }
  void enqueue(unsigned bank, uint64_t cycle, bool is_write, service operation,
               bool staged = false) {
    assert(bank < pending_.size() && operation);
    pending_[bank].push_back(entry{cycle, is_write, std::move(operation), staged});
    if (staged) ++staged_count_;
    ++pending_count_;
  }
  unsigned cycle(uint64_t now, std::function<void(unsigned,bool,bool)> observe = {}) {
    if (cycled_ && now == last_cycle_) return 0;
    assert(!cycled_ || now > last_cycle_);
    cycled_ = true;
    last_cycle_ = now;
    // One Cache wavefront contains only reads or only writes. Choose from
    // service-ready bank heads; never bypass a head to fill the wavefront.
    bool present[2] = {false, false};
    for (unsigned bank = 0; bank < pipe_.size(); ++bank) {
      auto &stages = pipe_[bank];
      auto &pending = pending_[bank];
      // The instruction FIFO already paid the request latency. Join the
      // same receiver once all older unstaged transactions have passed.
      if (!pending.empty() && pending.front().staged &&
          pending.front().arrival < now && pipeline_empty(stages)) {
        stages[0] = std::move(pending.front());
        pending.pop_front();
      }
      if (stages[0].operation) present[stages[0].is_write] = true;
    }
    const bool selected_write = present[prefer_write_] ? prefer_write_ : !prefer_write_;
    // Rotate after an attempted wavefront, even if every Cache access refuses,
    // so a blocked class cannot prevent the opposite class from trying.
    if (present[0] || present[1]) prefer_write_ = !selected_write;
    unsigned accepted = 0;
    for (unsigned bank = 0; bank < pipe_.size(); ++bank) {
      std::vector<entry> &stages = pipe_[bank];
      if (stages[0].operation && stages[0].is_write == selected_write) {
        // Call the functional receiver exactly once. Observation has no return
        // value and cannot select a head, direction or retry.
        const bool received = stages[0].operation(now);
        if (observe) observe(bank,selected_write,received);
        if (received) {
          if (stages[0].staged) {
            assert(staged_count_);
            --staged_count_;
          }
          stages[0] = entry();
          assert(pending_count_ != 0);
          --pending_count_;
          ++accepted;
        }
      }
      for (unsigned i = 0; i + 1 < stages.size(); ++i) {
        if (!stages[i].operation) {
          stages[i] = std::move(stages[i + 1]);
          stages[i + 1] = entry();
        }
      }
      // Both producers become visible next cycle, independent of function
      // execution order. No capacity gate is added to software pending buckets.
      if (!stages.back().operation && !pending_[bank].empty() &&
          !pending_[bank].front().staged &&
          pending_[bank].front().arrival < now) {
        stages.back() = std::move(pending_[bank].front());
        pending_[bank].pop_front();
      }
    }
    return accepted;
  }
  unsigned pending() const {
    return pending_count_;
  }
  bool staged_pending() const { return staged_count_ != 0; }

 private:
  struct entry {
    uint64_t arrival = 0;
    bool is_write = false;
    service operation;
    bool staged = false;
    entry() = default;
    entry(uint64_t cycle, bool write, service callback, bool ready)
        : arrival(cycle), is_write(write), operation(std::move(callback)), staged(ready) {}
  };
  static bool pipeline_empty(const std::vector<entry> &stages) {
    for (const auto &stage : stages)
      if (stage.operation) return false;
    return true;
  }
  std::vector<std::deque<entry> > pending_;
  std::vector<std::vector<entry> > pipe_;
  uint64_t last_cycle_;
  bool cycled_;
  unsigned pending_count_;
  unsigned staged_count_ = 0;
  bool prefer_write_;
};

#endif
