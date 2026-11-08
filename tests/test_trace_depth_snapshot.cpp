#include "../src/cuda-sim/vulkan_rt_thread_data.h"
#include <cassert>
#include <iostream>
int main() {
  Vulkan_RT_thread_data state;
  for (unsigned configured : {2u, 9u, 12u, 1u}) {
    assert(state.traversal_data.empty() && state.ccs_lane_control.trace_depth == 0);
    for (unsigned i=0;i<configured;++i)
      assert(state.push_traversal_binding(reinterpret_cast<Traversal_data*>(uintptr_t(i+1)),configured));
    assert(!state.push_traversal_binding(reinterpret_cast<Traversal_data*>(uintptr_t(99)),configured));
    assert(state.traversal_data.size()==configured);
    for (unsigned i=configured;i>0;--i) {
      Traversal_data *p=nullptr;
      assert(state.pop_traversal_binding(&p));
      assert(p==reinterpret_cast<Traversal_data*>(uintptr_t(i)));
    }
  }
  assert(!state.push_traversal_binding(reinterpret_cast<Traversal_data*>(uintptr_t(1)),0));
  assert(!state.push_traversal_binding(nullptr,9));
  assert(!state.pop_traversal_binding(nullptr));
  std::cout << "PASS launch depth 2/9/12/1 reuse, exact depth, overflow and LIFO\n";
}
