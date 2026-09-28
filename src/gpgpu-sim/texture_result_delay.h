#ifndef TEXTURE_RESULT_DELAY_H
#define TEXTURE_RESULT_DELAY_H

#include <assert.h>

#include <deque>

// A one-entry-per-cycle elastic delay line. The configured latency also sets
// the number of in-flight entries that the line can hold, so downstream
// backpressure eventually propagates to the texture cache.
template <class T>
class texture_result_delay_queue {
 public:
  explicit texture_result_delay_queue(unsigned latency) : m_latency(latency) {}

  bool enabled() const { return m_latency != 0; }
  bool empty() const { return m_entries.empty(); }
  bool full() const {
    assert(enabled());
    return m_entries.size() >= m_latency;
  }
  unsigned size() const { return m_entries.size(); }
  unsigned latency() const { return m_latency; }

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
  std::deque<entry> m_entries;
};

#endif  // TEXTURE_RESULT_DELAY_H
