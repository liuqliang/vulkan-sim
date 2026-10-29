#include "rtcore_backend_v1_config.h"
#include <cassert>
#include <map>
#include <string>
using namespace rtcore::backend_v1;
int main() {
  std::map<std::string, std::string> env;
  auto get = [&](const char *key) -> const char * {
    auto it = env.find(key); return it == env.end() ? nullptr : it->second.c_str();
  };
  config c; const char *error = nullptr;
  assert(read_config(get,&c,&error) && c.write_export_slots==1);
  env["RT_BACKEND_WRITE_EXPORT_SLOTS"]="3";
  assert(read_config(get,&c,&error) && c.write_export_slots==3);
  env["RT_BACKEND_WRITE_EXPORT_SLOTS"]="17";
  assert(!read_config(get,&c,&error));env.clear();

  env["VULKAN_SIM_RTCORE_TEST_C15_DUPLICATE_RC_TAKE"]="1";
  assert(!read_config(get,&c,&error));
  env.clear();
  env["VULKAN_SIM_RTCORE_BACKEND_V1_FIELD_LIFETIMES"]="1";
  assert(!read_config(get,&c,&error));
  env.clear();
  env["VULKAN_SIM_RTCORE_TEST_MEMORY_EFFECTS"]="1";
  assert(!read_config(get,&c,&error));
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"]="1";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES"]="1";
  assert(!read_config(get,&c,&error));
  env["VULKAN_SIM_MEMORY_FUNCTIONAL_AT_CACHE_ACCEPT"]="1";
  assert(read_config(get,&c,&error) && c.test_memory_effects);
  env.clear();
  env["VULKAN_SIM_RTCORE_TEST_SM_HANDOFF_STALL"]="1";
  assert(!read_config(get,&c,&error));
  env.clear();
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"]="1";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_ALL_READS"]="1";
  assert(!read_config(get,&c,&error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS"]="1";
  assert(read_config(get,&c,&error) && c.all_reads);
  env.clear();
  assert(read_config(get, &c, &error) && !c.enabled && !c.pmu_enabled && !c.b_work);
  assert(integration_error(c) == nullptr && c.complex_input_width==1);
  env["VULKAN_SIM_RTCORE_BACKEND_V1_READ_WORK"]="1";
  assert(!read_config(get,&c,&error));
  env.erase("VULKAN_SIM_RTCORE_BACKEND_V1_READ_WORK");
  env["RT_BACKEND_COMPLEX_INPUT_WIDTH"]="2";
  assert(read_config(get,&c,&error) && c.complex_input_width==2);
  env["RT_BACKEND_COMPLEX_INPUT_WIDTH"]="5";
  assert(!read_config(get,&c,&error));
  env.clear();
  for (const char *flag : {"VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS",
                          "VULKAN_SIM_RTCORE_BACKEND_V1_RESIDENT_PAUSE",
                          "VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE"}) {
    env[flag] = "1";
    assert(!read_config(get, &c, &error));
    env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"] = "1";
    assert(read_config(get, &c, &error) && !integration_error(c));
    env.erase(flag); env.erase("VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION");
  }
  env["VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE"] = "1";
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"] = "1";
  env["RT_BACKEND_TRIANGLE_INPUTS"] = "40";
  env["RT_BACKEND_PROCEDURAL_INPUTS"] = "40";
  assert(!read_config(get, &c, &error));
  env["RT_BACKEND_TRIANGLE_INPUTS"] = "16";
  env["RT_BACKEND_PROCEDURAL_INPUTS"] = "8";
  assert(read_config(get, &c, &error) && c.leaf_compute);
  env["VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_POST"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES"] = "1";
  assert(read_config(get, &c, &error) && c.leaf_post);
  env.erase("VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE");
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_FIVE_TARGET_SCHEDULER"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE"] = "1";
  assert(read_config(get, &c, &error) && c.five_target_scheduler);
  env.clear();
  env["VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_POST"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"] = "1";
  assert(!read_config(get, &c, &error)); // No early release without write capture.
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES"] = "1";
  assert(read_config(get, &c, &error) && c.instance_post);
  env.clear();
  env["RT_BACKEND_READ_RECORDS"] = "129";
  assert(!read_config(get, &c, &error));
  env.erase("RT_BACKEND_READ_RECORDS");
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"] = "1";
  assert(read_config(get, &c, &error) && c.unified_writes && !integration_error(c));
  env.erase("VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES");
  env.erase("VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION");
  assert(c.read_records == 128 && c.write_blocks == 1 && c.read_width == 4);
  env["VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT"]="rtcore_sram";
  env["VULKAN_SIM_RTCORE_BACKEND_V1"] = "1";
  assert(!read_config(get, &c, &error) && !c.enabled);
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"] = "1";
  assert(read_config(get, &c, &error) && c.enabled);
  env["RT_BACKEND_READ_RECORDS"]="3";
  assert(read_config(get,&c,&error)); // writes do not consume read tags
  env["RT_BACKEND_WRITE_BLOCKS"]="16";
  assert(!read_config(get,&c,&error));
  env.erase("RT_BACKEND_WRITE_BLOCKS");
  env["RT_BACKEND_WRITE_EXPORT_SLOTS"]="2";
  assert(!read_config(get,&c,&error));
  env.erase("RT_BACKEND_WRITE_EXPORT_SLOTS");
  env["RT_BACKEND_READ_RECORDS"]="4";
  assert(read_config(get,&c,&error));
  env.erase("RT_BACKEND_READ_RECORDS");
  assert(read_config(get,&c,&error));
  assert(!integration_error(c)); // Qualified aggregate needs no V test gate.
  assert(c.unified_writes && c.private_writes && c.memory_reads && c.all_reads &&
      c.lsu_responses && c.field_lifetimes && c.b_work && c.resident_pause &&
      c.instance_post && c.leaf_compute && c.leaf_post && c.five_target_scheduler &&
      c.node_schedule && c.complex_slots && c.functional_at_cache_accept);
  assert(!c.pmu_enabled && !c.test_pmu_facts && !c.test_memory_effects);
  env["VULKAN_SIM_RTCORE_TEST_MEMORY_EFFECTS"]="1";
  assert(read_config(get,&c,&error) && c.enabled && !integration_error(c));
  env["VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT"]="shared";
  assert(!read_config(get,&c,&error)); // retired Shared placement
  env["VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT"]="invalid";
  assert(!read_config(get,&c,&error));
  env["VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT"]="rtcore_sram";
  env.erase("VULKAN_SIM_RTCORE_TEST_MEMORY_EFFECTS");
  assert(read_config(get,&c,&error) && !integration_error(c));
  env["VULKAN_SIM_RTCORE_BACKEND_V1"] = "0";
  env["VULKAN_SIM_RTCORE_PMU_V2"] = "1";
  assert(!read_config(get, &c, &error)); // Normal V2 requires actual five targets.
  env["VULKAN_SIM_RTCORE_BACKEND_V1_FIVE_TARGET_SCHEDULER"] = "1";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE"] = "1";
  assert(read_config(get, &c, &error) && !c.enabled && c.pmu_enabled);
  assert(!integration_error(c)); // Normal PMU is independent of the full backend flag.
  for (const char *bad : {"-1", "+8", " 8", "8x", "0", "65",
                         "1844674407370955161600000"}) {
    env["RT_BACKEND_TRIANGLE_INPUTS"] = bad;
    assert(!read_config(get, &c, &error));
    assert(c.triangle_inputs == 8); // Failed parse cannot partly update config.
  }
  env["RT_BACKEND_TRIANGLE_INPUTS"] = "16";
  env["VULKAN_SIM_RTCORE_PMU_V2"] = "flase";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_PMU_V2"] = "off";
  assert(read_config(get, &c, &error) && c.triangle_inputs == 16);
  assert(TargetCount == 5 && std::string(target_name(Procedural)) == "Procedural");
  assert(std::string(target_name(100)) == "Invalid");
  env.clear();
  env["VULKAN_SIM_RTCORE_BACKEND_V1_NODE_SCHEDULE"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES"] = "1";
  assert(read_config(get, &c, &error) && c.node_schedule && !c.enabled);
  env.clear();
  env["VULKAN_SIM_RTCORE_BACKEND_V1_LSU_RESPONSES"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS"] = "1";
  assert(read_config(get, &c, &error) && c.lsu_responses && !c.enabled);
  env.clear();
  env["VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION"] = "1";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES"] = "1";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_NODE_SCHEDULE"] = "1";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_B_WORK"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE"] = "1";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_POST"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_MEMORY_FUNCTIONAL_AT_CACHE_ACCEPT"] = "1";
  assert(read_config(get, &c, &error) && c.b_work && !c.enabled);
  env["VULKAN_SIM_RTCORE_BACKEND_V1_B_WORK"] = "0";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS"] = "0";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_COMPLEX_SLOTS"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_POST"] = "1";
  assert(!read_config(get, &c, &error));
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS"] = "1";
  assert(read_config(get, &c, &error) && c.complex_slots && !c.enabled);
  assert(c.complex_inputs == 4 && c.complex_results == 2);
  env["VULKAN_SIM_RTCORE_BACKEND_V1_B_WORK"]="1";
  env["VULKAN_SIM_RTCORE_BACKEND_V1_FIELD_LIFETIMES"]="1";
  assert(read_config(get,&c,&error) && c.field_lifetimes && !c.private_writes);
  // Shared352 needs no Private139 service; Context480's profile gate is
  // checked at the actual entry alongside the existing local-result gates.
  env["VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES"]="0";
  assert(!read_config(get,&c,&error));
  puts("backend v1 config PASS: strict parsing, independent gates, bounded resources, atomic validation, incomplete integration refused");
}
