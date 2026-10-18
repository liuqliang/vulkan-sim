#ifndef TEXTURE_RESULT_DELAY_H
#define TEXTURE_RESULT_DELAY_H

#include <assert.h>

#include <deque>

// An elastic delay line. Capacity defaults to the configured latency for the
// original one-entry-per-cycle Texture path. Callers that can accept multiple
// entries per cycle may provide a larger finite capacity; downstream
// backpressure still propagates to the cache.
template <class T>
class texture_result_delay_queue {
 public:
  explicit texture_result_delay_queue(unsigned latency, unsigned capacity = 0)
      : m_latency(latency),
        m_capacity(capacity == 0 ? latency : capacity) {
    assert(latency != 0 || capacity == 0);
  }

  bool enabled() const { return m_latency != 0; }
  bool empty() const { return m_entries.empty(); }
  bool full() const {
    assert(enabled());
    return m_entries.size() >= m_capacity;
  }
  unsigned size() const { return m_entries.size(); }
  unsigned latency() const { return m_latency; }
  unsigned capacity() const { return m_capacity; }

  bool ready(unsigned long long cycle) const {
    return !empty() && m_entries.front().ready_cycle <= cycle;
  }

  void push(const T &value, unsigned long long cycle) {
    assert(enabled());
    assert(!full());
    m_entries.push_back(entry(value, cycle + m_latency));
  }

  T pop(unsigned long long cycle) {
    assert(ready(cycle));
    T value = m_entries.front().value;
    m_entries.pop_front();
    return value;
  }

 private:
  struct entry {
    entry(const T &value_, unsigned long long ready_cycle_)
        : value(value_), ready_cycle(ready_cycle_) {}

    T value;
    unsigned long long ready_cycle;
  };

  unsigned m_latency;
  unsigned m_capacity;
  std::deque<entry> m_entries;
};

#endif  // TEXTURE_RESULT_DELAY_H
