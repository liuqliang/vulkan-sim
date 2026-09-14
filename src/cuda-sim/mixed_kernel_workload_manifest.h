#ifndef VULKAN_SIM_MIXED_KERNEL_WORKLOAD_MANIFEST_H
#define VULKAN_SIM_MIXED_KERNEL_WORKLOAD_MANIFEST_H

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include <stdexcept>
#include <string>
#include <vector>

// Strict first vertical slice of the opt-in software-task workload contract.
// The Vulkan frontend has already prepared the RT launch when this is read;
// the compute frontend supplies independently compiled PTX and ptxinfo.
namespace mixed_kernel_workload {

struct initial_pair {
  std::string rt_task_id;
  std::string compute_task_id;
  std::string rt_queue;
  std::string compute_queue;
  std::string compute_ptx;
  std::string compute_entry;
  std::string compute_profile;
  unsigned compute_ctas;
  unsigned iterations;
  unsigned long long compute_ready_cycle;
  bool rt_first;
};

inline void require(bool condition, const char *reason) {
  if (!condition) throw std::runtime_error(reason);
}

inline bool safe_token(const std::string &value) {
  if (value.empty()) return false;
  for (char ch : value) {
    if (!((ch >= 'a' && ch <= 'z') ||
          (ch >= 'A' && ch <= 'Z') ||
          (ch >= '0' && ch <= '9') || ch == '_' || ch == '-'))
      return false;
  }
  return true;
}

inline std::vector<unsigned> dimension3(
    const boost::property_tree::ptree &node) {
  std::vector<unsigned> result;
  for (const auto &item : node) {
    require(item.first.empty(), "dimension_not_array");
    result.push_back(item.second.get_value<unsigned>());
  }
  require(result.size() == 3 && result[0] != 0 && result[1] != 0 &&
              result[2] != 0,
          "invalid_dimension3");
  return result;
}

inline void require_empty_dependencies(const boost::property_tree::ptree &task) {
  const auto &deps = task.get_child("depends_on");
  require(deps.empty(), "dependencies_not_supported_in_initial_pair");
}

inline initial_pair read_initial_pair(const char *path, unsigned rt_width,
                                     unsigned rt_height, unsigned rt_depth,
                                     const char *compiled_rt_mode) {
  require(path && path[0], "missing_manifest_path");
  boost::property_tree::ptree root;
  boost::property_tree::read_json(path, root);
  require(root.get<unsigned>("version") == 1, "unsupported_manifest_version");
  const auto &tasks = root.get_child("tasks");
  require(tasks.size() == 2, "initial_pair_requires_two_tasks");

  initial_pair result = {};
  bool saw_rt = false;
  bool saw_compute = false;
  unsigned ordinal = 0;
  for (const auto &item : tasks) {
    require(item.first.empty(), "tasks_not_array");
    const auto &task = item.second;
    const std::string frontend = task.get<std::string>("frontend");
    const std::string task_id = task.get<std::string>("task_id");
    const std::string queue = task.get<std::string>("queue");
    require(safe_token(task_id) && safe_token(queue),
            "invalid_task_id_or_queue");
    const unsigned long long ready_cycle =
        task.get<unsigned long long>("ready_cycle");
    require(ready_cycle <= 100000000ULL, "ready_cycle_out_of_range");
    require_empty_dependencies(task);
    if (frontend == "vulkan_rt") {
      require(!saw_rt, "duplicate_rt_task");
      saw_rt = true;
      result.rt_first = ordinal == 0;
      require(ready_cycle == 0, "initial_rt_ready_cycle_must_be_zero");
      result.rt_task_id = task_id;
      result.rt_queue = queue;
      require(task.get<std::string>("entry") == "raygen",
              "unsupported_rt_entry");
      require(task.get<std::string>("execution_mode") == compiled_rt_mode,
              "rt_execution_mode_mismatch");
      const auto &launch = task.get_child("launch");
      require(launch.get<unsigned>("width") == rt_width &&
                  launch.get<unsigned>("height") == rt_height &&
                  launch.get<unsigned>("depth") == rt_depth,
              "rt_launch_mismatch");
    } else if (frontend == "cuda_ptx_compute") {
      require(!saw_compute, "duplicate_compute_task");
      saw_compute = true;
      result.compute_task_id = task_id;
      result.compute_ready_cycle = ready_cycle;
      result.compute_queue = queue;
      result.compute_ptx = task.get<std::string>("source");
      require(!result.compute_ptx.empty() && result.compute_ptx[0] == '/',
              "compute_ptx_must_be_absolute");
      result.compute_entry = task.get<std::string>("entry");
      require(result.compute_entry == "mixed_compute_probe",
              "unsupported_compute_entry_or_oracle");
      result.compute_profile = task.get<std::string>("profile", "alu");
      require(result.compute_profile == "alu" ||
                  result.compute_profile == "register" ||
                  result.compute_profile == "global" ||
                  result.compute_profile == "shared",
              "unsupported_compute_profile");
      const auto &launch = task.get_child("launch");
      const std::vector<unsigned> grid = dimension3(launch.get_child("grid"));
      const std::vector<unsigned> block = dimension3(launch.get_child("block"));
      require(grid[1] == 1 && grid[2] == 1 && grid[0] <= 4096 &&
                  block[0] == 32 && block[1] == 1 && block[2] == 1,
              "unsupported_compute_launch");
      result.compute_ctas = grid[0];
      const auto &args = task.get_child("arguments");
      require(args.size() == 2, "compute_requires_two_arguments");
      auto arg = args.begin();
      require(arg->second.get<std::string>("type") == "buffer",
              "compute_arg0_not_buffer");
      const std::string buffer_id =
          arg->second.get<std::string>("buffer_id");
      ++arg;
      require(arg->second.get<std::string>("type") == "u32",
              "compute_arg1_not_u32");
      result.iterations = arg->second.get<unsigned>("value");
      require(result.iterations != 0 && result.iterations <= 1000000,
              "invalid_compute_iterations");
      const auto &buffers = task.get_child("buffers");
      require(buffers.size() == 1, "compute_requires_one_output_buffer");
      const auto &buffer = buffers.begin()->second;
      const unsigned long long expected_bytes =
          static_cast<unsigned long long>(result.compute_ctas) * 32u * 4u;
      require(buffer.get<std::string>("id") == buffer_id &&
                  buffer.get<unsigned long long>("bytes") == expected_bytes &&
                  buffer.get<std::string>("access") == "write" &&
                  buffer.get<std::string>("check") == "cpu_oracle",
              "compute_output_contract_mismatch");
    } else {
      throw std::runtime_error("unsupported_frontend");
    }
    ++ordinal;
  }
  require(saw_rt && saw_compute, "missing_rt_or_compute_task");
  require(result.rt_task_id != result.compute_task_id,
          "duplicate_task_id");
  require(result.rt_queue != result.compute_queue,
          "initial_pair_requires_distinct_queues");
  return result;
}

}  // namespace mixed_kernel_workload

#endif  // VULKAN_SIM_MIXED_KERNEL_WORKLOAD_MANIFEST_H
