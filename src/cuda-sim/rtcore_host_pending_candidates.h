#ifndef RTCORE_HOST_PENDING_CANDIDATES_H
#define RTCORE_HOST_PENDING_CANDIDATES_H
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
#include <cassert>
#include <cstdio>
namespace rtcore_host_candidates {
inline bool gate(const char *name) {
  const char *v = std::getenv(name);
  return v && std::strcmp(v, "1") == 0;
}
inline bool activity() {
  static const bool v = gate("VULKAN_SIM_HOST_ACTIVITY_CANDIDATE");
  return v;
}
inline bool completion() {
  static const bool v = gate("VULKAN_SIM_HOST_COMPLETION_CANDIDATE");
  return v;
}
inline bool occupancy() {
  static const bool v = gate("VULKAN_SIM_HOST_OCCUPANCY_CANDIDATE");
  return v;
}
inline bool verify() {
  static const bool v = gate("VULKAN_SIM_HOST_PENDING_VERIFY");
  return v;
}
struct experiment_counts {
  unsigned long long completion_pruned = 0;
  unsigned long long activity_checks = 0;
  unsigned long long activity_idle = 0;
  unsigned long long occupancy_cycles = 0;
};
inline experiment_counts &counts();
inline void emit_counts() {
  const auto &c = counts();
  std::fprintf(stderr, "HOST_PENDING_COUNTS completion_pruned=%llu activity_checks=%llu activity_idle=%llu occupancy_cycles=%llu\n",
      c.completion_pruned, c.activity_checks, c.activity_idle, c.occupancy_cycles);
}
inline experiment_counts &counts() {
  static experiment_counts c;
  static const bool registered = (std::atexit(emit_counts), true);
  (void)registered; return c;
}
// O/M: host container membership only; never a hardware credit or capacity.
template<class Key, class Value>
class owner_counted_map : public std::map<Key, Value> {
  using base = std::map<Key, Value>;
  std::vector<unsigned> counts;
  void add(unsigned owner) {
    if (counts.size() <= owner) counts.resize(owner + 1, 0);
    ++counts[owner];
  }
 public:
  using typename base::iterator;
  using typename base::value_type;
  unsigned owner_count(unsigned owner) const {
    return owner < counts.size() ? counts[owner] : 0;
  }
  Value &operator[](const Key &key) {
    auto it = base::find(key);
    if (it != base::end()) return it->second;
    auto inserted = base::insert(value_type(key, Value()));
    add(key.owner_hw_sid);
    return inserted.first->second;
  }
  std::pair<iterator, bool> insert(const value_type &value) {
    auto result = base::insert(value);
    if (result.second) add(value.first.owner_hw_sid);
    return result;
  }
  iterator erase(iterator it) {
    assert(counts[it->first.owner_hw_sid]);
    --counts[it->first.owner_hw_sid];
    return base::erase(it);
  }
  size_t erase(const Key &key) {
    auto it = base::find(key);
    if (it == base::end()) return 0;
    erase(it); return 1;
  }
  void clear() { base::clear(); counts.clear(); }
};
}  // namespace rtcore_host_candidates
extern "C" bool rtcore_host_completion_maybe_ready(unsigned sid, unsigned uid, unsigned warp);
#endif
