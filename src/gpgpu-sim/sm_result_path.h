// Bounded result ownership. UID is Simulator validation metadata, not an H tag.
#ifndef SM_RESULT_PATH_H
#define SM_RESULT_PATH_H
#include <cassert>
#include <map>
#include <cstdint>

class sm_result_path_state {
 public:
  sm_result_path_state() : reserved(0), arrived(0), committed(0),
      refused(0), blocked(0), peak(0), peak_ready(0), capacity_(0), ready_(0) {}
  void configure(unsigned n) { assert(live_.empty() && n > 0); capacity_ = n; }
  bool available() const { return live_.size() < capacity_; }
  void reserve(unsigned uid) {
    assert(available() && !live_.count(uid));
    live_[uid] = false; ++reserved;
    if (live_.size() > peak) peak = live_.size();
  }
  void arrive(unsigned uid) {
    auto i = live_.find(uid); assert(i != live_.end() && !i->second);
    i->second = true; ++arrived; ++ready_;
    if (ready_ > peak_ready) peak_ready = ready_;
  }
  void commit(unsigned uid) {
    auto i = live_.find(uid); assert(i != live_.end() && i->second);
    live_.erase(i); --ready_; ++committed;
  }
  unsigned outstanding() const { return live_.size(); }
  unsigned ready() const { return ready_; }
  unsigned capacity() const { return capacity_; }
  bool conserved() const {
    return reserved == committed + live_.size() && arrived == committed + ready_ &&
           ready_ <= live_.size() && live_.size() <= capacity_;
  }
  void drain_check() const { assert(conserved() && live_.empty() && ready_ == 0); }
  uint64_t reserved, arrived, committed, refused, blocked;
  unsigned peak, peak_ready;
 private:
  unsigned capacity_, ready_;
  std::map<unsigned, bool> live_;
};
#endif
