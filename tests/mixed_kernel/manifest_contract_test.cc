#include "../../src/cuda-sim/mixed_kernel_workload_manifest.h"

#include <cassert>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
  assert(argc == 2);
  const mixed_kernel_workload::initial_pair pair =
      mixed_kernel_workload::read_initial_pair(
          argv[1], 4, 4, 1, "resident-megakernel");
  assert(pair.rt_task_id == "ray_0");
  assert(pair.compute_task_id == "compute_0");
  assert(pair.rt_queue == "rt_q");
  assert(pair.compute_queue == "compute_q");
  assert(pair.compute_ctas == 64);
  assert(pair.iterations == 1000);
  assert(pair.rt_first);
  bool rejected_mode = false;
  try {
    mixed_kernel_workload::read_initial_pair(
        argv[1], 4, 4, 1, "continuation-megakernel");
  } catch (const std::runtime_error &error) {
    rejected_mode = std::string(error.what()) ==
                    "rt_execution_mode_mismatch";
  }
  assert(rejected_mode);
  return 0;
}
