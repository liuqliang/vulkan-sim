#include "host_multi_sm_causal_window.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "icnt_wrapper.h"

namespace host_multi_sm_causal_window {
namespace {

bool read_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool g_configured = false;
uint64_t g_protocol_ticks = 0;

}  // namespace

const bool g_enabled = read_enabled_once();

void configure(unsigned network_mode, unsigned subnet_count,
               unsigned cores_per_cluster, unsigned rop_latency,
               bool perfect_memory, bool rt_perfect_memory,
               bool unified_texture, bool icnt_descriptors,
               bool full_core_overlap, bool owner_local_execution) {
  if (!enabled()) return;
  const bool qualified =
      network_mode == LOCAL_XBAR && subnet_count == 2 &&
      cores_per_cluster == 1 && rop_latency > 0 && !perfect_memory &&
      !rt_perfect_memory && unified_texture && icnt_descriptors &&
      full_core_overlap && owner_local_execution;
  if (!qualified) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL_CANDIDATE "
            "requires Local XBar with two subnets, one SM per cluster, "
            "non-perfect memory, unified Texture, ICNT descriptors, full "
            "core overlap, and owner-local execution\n");
    abort();
  }
  g_configured = true;
}

void reset() {
  if (!enabled()) return;
  g_protocol_ticks = 0;
}

void record_protocol_tick() {
  if (enabled()) ++g_protocol_ticks;
}

void report(FILE *output) {
  if (!enabled() || output == NULL) return;
  fprintf(output,
          "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL schema=1 "
          "mode=exact_window_1 configured=%u horizon=1 ticks=%" PRIu64
          " request_reply_subnets_split=1 behavior_changed=0\n",
          g_configured ? 1u : 0u, g_protocol_ticks);
}

}  // namespace host_multi_sm_causal_window
