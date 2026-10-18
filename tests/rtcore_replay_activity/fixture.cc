#include "rtcore_replay_activity.h"
#include <cassert>
#include <thread>
namespace a = rtcore::replay_activity;
void cross_translation_unit();
void worker(unsigned owner) {
  for (unsigned cycle = 0; cycle < 8; ++cycle) {
    a::owner_scope binding(owner, cycle);
    a::scope advance(a::advance);
    {
      a::scope node(a::node);
      a::visit(false, false);
      a::visit(true, false);
      a::visit(true, true);
      cross_translation_unit();
      { a::scope child(a::result_commit); a::add(a::reservation_retry); }
      a::add(a::captured);
    }
    a::add(a::due_return);
  }
}
int main() {
  a::configure(2);
  a::configure(2); // multiple kernel initialization, same owner topology
  std::thread first(worker, 0), second(worker, 1);
  first.join(); second.join();
  a::report(); // a kernel-stop snapshot must not end observer lifetime
  a::configure(2);
  a::report(); // snapshots replace, rather than append duplicate owner rows
  if (a::configuration().data) {
    for (unsigned owner = 0; owner < 2; ++owner) {
      auto &d = a::configuration().data[owner];
      assert(d.opportunities == 8 && d.samples == 4);
      assert(d.stages[a::node].values[a::issued] == 4);
      assert(d.stages[a::node].values[a::slot_checks] == 12);
      uint64_t sum = 0;
      for (unsigned s = 0; s < a::stage_count; ++s) sum += d.stages[s].exclusive_ns;
      assert(sum == d.stages[a::advance].inclusive_ns);
    }
  }
}
