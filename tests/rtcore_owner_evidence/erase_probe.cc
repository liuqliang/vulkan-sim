#include "rtcore_owner_state_table.h"

#include <cassert>
#include <cstring>
#include <thread>

struct Owner {
  unsigned operator()(unsigned key) const { return key / 100; }
};
using Table = rtcore_owner_sharded_map<unsigned, unsigned, 2, Owner>;

// Preserve the old successor-producing API as a negative control even when
// the surrounding caller does not use the returned iterator.
__attribute__((noinline)) Table::iterator old_erase(Table &table, unsigned key) {
  return table.erase(table.find(key));
}

int main(int argc, char **argv) {
  const bool old = argc > 1 && std::strcmp(argv[1], "old") == 0;
  Table table;
  auto worker = [&](unsigned owner) {
    const unsigned key = owner * 100;
    for (unsigned i = 0; i < 10000; ++i) {
      table[key] = i;
      if (old)
        old_erase(table, key);
      else
        assert(table.erase(key) == 1);
    }
  };
  std::thread first(worker, 0), second(worker, 1);
  first.join();
  second.join();
  assert(table.size() == 0);
  assert(table.shard(0).empty() && table.shard(1).empty());
}
