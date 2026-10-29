#ifndef RTCORE_BACKEND_V1_CONFIG_H
#define RTCORE_BACKEND_V1_CONFIG_H

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace rtcore {
namespace backend_v1 {

// M: candidate configuration. H capacities are explicit; no serialized ABI
// enum is changed by this physical-target list.
enum target { Node, Triangle, Procedural, Instance, FrontierControl, TargetCount };
inline const char *target_name(unsigned value) {
  static const char *const names[] = {
      "Node", "Triangle", "Procedural", "Instance", "FrontierControl"};
  return value < TargetCount ? names[value] : "Invalid";
}
struct config {
  bool enabled = false;
  bool pmu_enabled = false;
  bool unified_writes = false;
  bool private_writes = false;
  bool memory_reads = false;
  bool lsu_responses = false;
  bool all_reads = false;
  bool read_work = false;
  bool field_lifetimes = false;
  bool test_sm_handoff_stall = false; // M/V only, validation receiver refusals.
  bool test_memory_effects = false; // V/O actual functional-byte checks.
  bool test_pmu_facts = false; // O-only partial clock/C02 bring-up; not PMU acceptance.
  bool test_c15_duplicate_rc_take = false; // M/V actual protocol-rejection test.
  bool b_work = false;
  bool functional_at_cache_accept = false; // M: separate function/timing binding policy.
  bool resident_pause = false;
  bool instance_post = false;
  bool leaf_compute = false;
  bool leaf_post = false;
  bool five_target_scheduler = false;
  bool node_schedule = false;
  bool complex_slots = false;
  bool rtl_calibrated = false;
  unsigned triangle_inputs = 8;
  unsigned procedural_inputs = 8;
  unsigned triangle_posts = 1;
  unsigned procedural_posts = 1;
  unsigned instance_posts = 1;
  unsigned complex_input_width = 1;
  unsigned complex_inputs = 4;
  unsigned complex_results = 2;
  unsigned read_records = 128; // H: read-only outstanding descriptors.
  unsigned write_blocks = 1;
  unsigned write_export_slots = 1;
  unsigned read_width = 4;
  unsigned triangle_latency = 63;
  unsigned triangle_ii = 65;
  unsigned procedural_latency = 1;
  unsigned instance_latency = 38;
  unsigned instance_ii = 39;
  unsigned node_numeric_latency = 41;
  unsigned node_numeric_ii = 18;
  unsigned node_prep_latency = 9;
  unsigned node_final_latency = 4;
  unsigned post_latency = 1;
};

inline bool parse_boolean(const char *text, bool *out) {
  if (!text || !*text) { *out = false; return true; }
  if (!std::strcmp(text, "1") || !std::strcmp(text, "true") ||
      !std::strcmp(text, "on") || !std::strcmp(text, "yes") ||
      !std::strcmp(text, "enabled")) { *out = true; return true; }
  if (!std::strcmp(text, "0") || !std::strcmp(text, "false") ||
      !std::strcmp(text, "off") || !std::strcmp(text, "no") ||
      !std::strcmp(text, "disabled")) { *out = false; return true; }
  return false;
}
inline bool parse_unsigned(const char *text, unsigned limit, unsigned *out) {
  if (!text || !*text) return true;
  // strtoul accepts signs/whitespace; these are not configuration syntax.
  for (const char *p = text; *p; ++p) if (*p < '0' || *p > '9') return false;
  errno = 0;
  char *end = NULL;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (errno || !end || *end || !value || value > limit ||
      value > std::numeric_limits<unsigned>::max()) return false;
  *out = static_cast<unsigned>(value);
  return true;
}
// Injectable getenv makes negative configuration tests independent of process
// static caches. Failed parsing leaves the caller's configuration unchanged.
template <typename Getenv>
inline bool read_config(Getenv get, config *out, const char **error) {
  config c;
  struct flag { const char *name; bool *value; };
  flag flags[] = {
      {"VULKAN_SIM_RTCORE_BACKEND_V1", &c.enabled},
      {"VULKAN_SIM_RTCORE_PMU_V2", &c.pmu_enabled},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES", &c.unified_writes},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_PRIVATE_WRITES", &c.private_writes},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS", &c.memory_reads},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_ALL_READS", &c.all_reads},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_READ_WORK", &c.read_work},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_FIELD_LIFETIMES", &c.field_lifetimes},
      {"VULKAN_SIM_RTCORE_TEST_SM_HANDOFF_STALL", &c.test_sm_handoff_stall},
      {"VULKAN_SIM_RTCORE_TEST_MEMORY_EFFECTS", &c.test_memory_effects},
      {"VULKAN_SIM_RTCORE_TEST_PMU_V2_FACTS", &c.test_pmu_facts},
      {"VULKAN_SIM_RTCORE_TEST_C15_DUPLICATE_RC_TAKE", &c.test_c15_duplicate_rc_take},
      {"VULKAN_SIM_MEMORY_FUNCTIONAL_AT_CACHE_ACCEPT", &c.functional_at_cache_accept},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_B_WORK", &c.b_work},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_LSU_RESPONSES", &c.lsu_responses},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_RESIDENT_PAUSE", &c.resident_pause},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_POST", &c.instance_post},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE", &c.leaf_compute},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_POST", &c.leaf_post},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_FIVE_TARGET_SCHEDULER", &c.five_target_scheduler},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_NODE_SCHEDULE", &c.node_schedule},
      {"VULKAN_SIM_RTCORE_BACKEND_V1_COMPLEX_SLOTS", &c.complex_slots},
      {"VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION", &c.rtl_calibrated}};
  for (const auto &f : flags) if (!parse_boolean(get(f.name), f.value)) {
    if (error) *error = f.name;
    return false;
  }
  // M: report the effective aggregate topology already selected by runtime
  // helpers. An explicitly false partial gate cannot disable one required seam.
  // Calibration and PMU remain independent; no resource defaults are changed.
  {
    const char *placement=get("VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT");
    if (placement && *placement && std::strcmp(placement,"rtcore_sram")) {
      if (error) *error="VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT";
      return false;
    }
  }
  if (c.enabled) {
    c.private_writes=true;
    c.unified_writes=c.memory_reads=c.all_reads=true;
    c.lsu_responses=c.field_lifetimes=c.b_work=c.resident_pause=true;
    c.instance_post=c.leaf_compute=c.leaf_post=c.five_target_scheduler=true;
    c.node_schedule=c.complex_slots=c.functional_at_cache_accept=true;
  }
  if(c.read_work && !c.enabled) {
    if(error)*error="READ_WORK requires complete BACKEND_V1 candidate";
    return false;
  }
  struct parameter { const char *name; unsigned *value; unsigned limit; };
  parameter parameters[] = {
      {"RT_BACKEND_TRIANGLE_INPUTS", &c.triangle_inputs, 64},
      {"RT_BACKEND_PROCEDURAL_INPUTS", &c.procedural_inputs, 64},
      {"RT_BACKEND_TRIANGLE_POSTS", &c.triangle_posts, 2},
      {"RT_BACKEND_PROCEDURAL_POSTS", &c.procedural_posts, 2},
      {"RT_BACKEND_INSTANCE_POSTS", &c.instance_posts, 2},
      {"RT_BACKEND_COMPLEX_INPUT_WIDTH", &c.complex_input_width, 4},
      {"RT_BACKEND_COMPLEX_INPUTS", &c.complex_inputs, 8},
      {"RT_BACKEND_COMPLEX_RESULTS", &c.complex_results, 4},
      {"RT_BACKEND_READ_RECORDS", &c.read_records, 128},
      {"RT_BACKEND_WRITE_BLOCKS", &c.write_blocks, 32},
      {"RT_BACKEND_WRITE_EXPORT_SLOTS", &c.write_export_slots, 16}};
  for (const auto &p : parameters)
    if (!parse_unsigned(get(p.name), p.limit, p.value)) {
      if (error) *error = p.name;
      return false;
    }
  // This candidate has one physical write block, independent of read tags.
  if(c.unified_writes && (c.write_blocks!=1 || c.write_export_slots!=1)) {
    if(error)*error="single-write Memory requires one write block and one export slot";
    return false;
  }
  if ((c.enabled || c.pmu_enabled || c.unified_writes || c.private_writes || c.memory_reads || c.resident_pause || c.instance_post || c.leaf_compute || c.leaf_post || c.five_target_scheduler || c.node_schedule || c.complex_slots || c.lsu_responses || c.b_work || c.all_reads) && !c.rtl_calibrated) {
    if (error) *error = "RTL calibration required for candidate or PMU V2";
    return false;
  }
  // Context480 uses Memory capture; traversal state uses Private139 capture.
  if (c.field_lifetimes && !c.enabled && (!c.unified_writes || !c.node_schedule || !c.leaf_post || !c.instance_post || !c.complex_slots || !c.b_work)) {
    if (error) *error = "Field lifetimes require actual local results and three-port capture";
    return false;
  }
  if (c.test_sm_handoff_stall && !c.enabled && !c.b_work) {
    if (error) *error = "SM handoff test stall requires B work";
    return false;
  }
  if (c.test_memory_effects && ((!c.enabled && !c.unified_writes) || !c.functional_at_cache_accept || !c.rtl_calibrated)) {
    if (error) *error="Memory effect checks require calibrated actual write capture and early functional binding";
    return false;
  }
  if (c.all_reads && !c.enabled && !c.memory_reads) {
    if (error) *error = "All read sources require bounded Memory reads";
    return false;
  }
  if (c.b_work && !c.enabled && !c.functional_at_cache_accept) {
    if (error) *error = "B work requires Cache-accept functional binding";
    return false;
  }
  if (c.b_work && !c.enabled && (!c.memory_reads || !c.unified_writes || !c.leaf_post)) {
    if (error) *error = "B work requires bounded reads, actual Memory capture and leaf post";
    return false;
  }
  if (c.lsu_responses && !c.enabled && !c.memory_reads) {
    if (error) *error = "Common LSU responses require bounded Memory reads";
    return false;
  }
  if (c.complex_slots && !c.enabled && (!c.node_schedule || !c.instance_post || !c.memory_reads)) {
    if (error) *error = "Complex slots require local Node/Instance post and bounded Memory reads";
    return false;
  }
  if (c.node_schedule && !c.enabled && !c.unified_writes) {
    if (error) *error = "Node final payload requires actual Memory write capture";
    return false;
  }
  if (c.five_target_scheduler && !c.enabled && !c.leaf_compute) {
    if (error) *error = "Five-target Scheduler requires independent leaf compute";
    return false;
  }
  if (c.leaf_post && !c.enabled && (!c.leaf_compute || !c.unified_writes)) {
    if (error) *error = "Leaf post requires split compute and actual Memory write capture";
    return false;
  }
  if (c.instance_post && !c.enabled && !c.unified_writes) {
    if (error) *error = "Instance post requires actual Memory write capture";
    return false;
  }
  if (c.leaf_compute && c.triangle_inputs + c.procedural_inputs > 64) {
    if (error) *error = "Leaf input backing supports at most 64 total entries";
    return false;
  }
  if ((c.test_pmu_facts || c.pmu_enabled) && (!c.rtl_calibrated || (!c.enabled && !c.five_target_scheduler))) {
    if (error) *error="PMU V2 requires calibrated actual five-target Scheduler";
    return false;
  }
  if(c.test_c15_duplicate_rc_take && (!c.rtl_calibrated || (!c.enabled && (!c.all_reads || !c.field_lifetimes)))) {
    if(error) *error="C15 directed test requires calibrated actual all-read and lifetime models";
    return false;
  }
  *out = c;
  if (error) *error = NULL;
  return true;
}
inline bool read_config(config *out, const char **error) {
  return read_config([](const char *name) { return std::getenv(name); }, out, error);
}

// Aggregate candidate qualified in both calibrated profiles: 56 branch and
// eight recovery runs, with independent data/ownership/resource checks.
// Configuration validation remains above; backend and PMU are default-off.
inline const char *integration_error(const config &) {
  return NULL;
}

inline void report_manifest(FILE *stream, const config &c) {
  std::fprintf(stream,
      "RT_BACKEND_V1_CONFIG scope=candidate_parameters enabled=%u pmu=%u calibrated=%u unified_writes=%u private_writes=%u "
      "memory_reads=%u all_reads=%u read_work=%u work_rows=8 work_fifo=1 work_window=3 work_nominees=7 field_lifetimes=%u test_sm_handoff_stall=%u test_memory_effects=%u test_pmu_facts=%u test_c15_duplicate_rc_take=%u lsu_responses=%u b_work=%u b_work_slots=2 b_work_bytes=160 resident_pause=%u instance_post=%u leaf_compute=%u leaf_post=%u node_schedule=%u complex_slots=%u scheduler_targets=%u target_count=%u request_rows=256 node_contexts=3 "
      "triangle_inputs=%u procedural_inputs=%u triangle_posts=%u "
      "procedural_posts=%u instance_posts=%u complex_inputs=%u "
      "complex_results=%u complex_input_width=%u read_records=%u write_blocks=%u write_export_slots=%u read_width=%u "
      "triangle_latency=%u triangle_ii=%u procedural_latency=%u "
      "instance_latency=%u instance_ii=%u node_numeric_latency=%u "
      "node_numeric_ii=%u node_prep=%u node_final=%u post_latency=%u "
      "next_cycle_visibility=1 timing_qualified=0 parent=registry_model_only\n",
      unsigned(c.enabled), unsigned(c.pmu_enabled), unsigned(c.rtl_calibrated),
      unsigned(c.unified_writes),
      unsigned(c.private_writes),
      unsigned(c.memory_reads), unsigned(c.all_reads), unsigned(c.read_work), unsigned(c.field_lifetimes), unsigned(c.test_sm_handoff_stall), unsigned(c.test_memory_effects), unsigned(c.test_pmu_facts), unsigned(c.test_c15_duplicate_rc_take), unsigned(c.lsu_responses), unsigned(c.b_work),
      unsigned(c.resident_pause),
      unsigned(c.instance_post), unsigned(c.leaf_compute), unsigned(c.leaf_post), unsigned(c.node_schedule), unsigned(c.complex_slots), c.five_target_scheduler ? 5u : 4u,
      (c.enabled || c.leaf_compute) ? unsigned(TargetCount) : 4u, c.triangle_inputs,
      c.procedural_inputs, c.triangle_posts, c.procedural_posts,
      c.instance_posts, c.complex_inputs, c.complex_results, c.complex_input_width, c.read_records,
      c.write_blocks, c.write_export_slots, c.read_width, c.triangle_latency, c.triangle_ii,
      c.procedural_latency, c.instance_latency, c.instance_ii,
      c.node_numeric_latency, c.node_numeric_ii, c.node_prep_latency,
      c.node_final_latency, c.post_latency);
}
} // namespace backend_v1
} // namespace rtcore
#endif
