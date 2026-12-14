// Copyright (c) 2009-2011, Tor M. Aamodt
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "mem_fetch.h"
#include <cstring>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include "gpu-sim.h"
#include "host_multi_sm_shadow.h"
#include "mem_latency_stat.h"
#include "shader.h"
#include "sm_pipeline_candidates.h"
#include "visualizer.h"

// Memory leak debugging
// std::set<unsigned> allocated_mf_set;

unsigned mem_fetch::sm_next_mf_request_uid = 1;
std::atomic<unsigned> mem_fetch::sm_next_mf_relaxed_uid(1);

namespace {

bool read_host_multi_sm_relaxed_uid_candidate_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_RELAXED_UID_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

const bool g_host_multi_sm_relaxed_uid_candidate =
    read_host_multi_sm_relaxed_uid_candidate_once();
std::atomic<uint64_t> g_host_multi_sm_relaxed_uid_allocations(0);
std::atomic<uint64_t> g_host_multi_sm_relaxed_uid_descents(0);
std::atomic<uint64_t> g_host_multi_sm_relaxed_uid_zero_errors(0);

unsigned permute_mem_fetch_uid(unsigned logical_uid) {
  // Multiplication by an odd constant is a bijection modulo 2^32.  It keeps
  // zero reserved, preserves uniqueness, and deliberately destroys numeric
  // allocation order so the candidate can test whether UID magnitude leaks
  // into modeled behavior.
  return logical_uid * UINT32_C(2654435761);
}

}  // namespace

bool mem_fetch::host_multi_sm_relaxed_uid_enabled() {
  return g_host_multi_sm_relaxed_uid_candidate;
}

void mem_fetch::report_host_multi_sm_relaxed_uid(FILE *output) {
  if (!g_host_multi_sm_relaxed_uid_candidate || output == NULL) return;
  fprintf(output,
          "VULKAN_SIM_HOST_MULTI_SM_RELAXED_UID schema=1 "
          "mode=identity_only_permutation allocations=%llu descents=%llu "
          "zero_uid_errors=%llu allocator=atomic_fetch_add "
          "permutation=odd_multiply_0x9e3779b1\n",
          static_cast<unsigned long long>(
              g_host_multi_sm_relaxed_uid_allocations.load(
                  std::memory_order_relaxed)),
          static_cast<unsigned long long>(
              g_host_multi_sm_relaxed_uid_descents.load(
                  std::memory_order_relaxed)),
          static_cast<unsigned long long>(
              g_host_multi_sm_relaxed_uid_zero_errors.load(
                  std::memory_order_relaxed)));
}

mem_fetch::mem_fetch(const mem_access_t &access, const warp_inst_t *inst,
                     unsigned ctrl_size, unsigned wid, unsigned sid,
                     unsigned tpc, const memory_config *config,
                     unsigned long long cycle, mem_fetch *m_original_mf,
                     mem_fetch *m_original_wr_mf)
    : m_access(access)

{
  if (g_host_multi_sm_relaxed_uid_candidate) {
    const unsigned logical_uid =
        sm_next_mf_relaxed_uid.fetch_add(1, std::memory_order_relaxed);
    m_request_uid = permute_mem_fetch_uid(logical_uid);
    g_host_multi_sm_relaxed_uid_allocations.fetch_add(
        1, std::memory_order_relaxed);
    if (logical_uid == 0 || m_request_uid == 0) {
      g_host_multi_sm_relaxed_uid_zero_errors.fetch_add(
          1, std::memory_order_relaxed);
      fprintf(stderr,
              "VULKAN_SIM_HOST_MULTI_SM_RELAXED_UID exhausted nonzero UID "
              "space\n");
      abort();
    }
    if (logical_uid > 1 &&
        m_request_uid < permute_mem_fetch_uid(logical_uid - 1)) {
      g_host_multi_sm_relaxed_uid_descents.fetch_add(
          1, std::memory_order_relaxed);
    }
  } else {
    m_request_uid = sm_next_mf_request_uid++;
  }
  // allocated_mf_set.insert(m_request_uid);
  m_access = access;
  if (inst) {
    m_inst = *inst;
    assert(wid == m_inst.warp_id());
  }
  m_data_size = access.get_size();
  m_ctrl_size = ctrl_size;
  m_sid = sid;
  m_tpc = tpc;
  m_wid = wid;
  config->m_address_mapping.addrdec_tlx(access.get_addr(), &m_raw_addr);
  m_partition_addr =
      config->m_address_mapping.partition_address(access.get_addr());
  m_type = m_access.is_write() ? WRITE_REQUEST : READ_REQUEST;
  m_timestamp = cycle;
  m_timestamp2 = 0;
  m_host_multi_sm_causal_window_injection_valid = false;
  m_host_multi_sm_causal_window_injection_cycle = 0;
  m_host_multi_sm_causal_window_source = 0;
  m_host_multi_sm_causal_window_source_sequence = 0;
  m_status = MEM_FETCH_INITIALIZED;
  m_status_change = cycle;
  m_mem_config = config;
  icnt_flit_size = config->icnt_flit_size;
  original_mf = m_original_mf;
  original_wr_mf = m_original_wr_mf;
  if (m_original_mf) {
    m_raw_addr.chip = m_original_mf->get_tlx_addr().chip;
    m_raw_addr.sub_partition = m_original_mf->get_tlx_addr().sub_partition;
    if (m_original_mf->has_host_multi_sm_causal_window_injection()) {
      set_host_multi_sm_causal_window_injection(
          m_original_mf->get_host_multi_sm_causal_window_injection_cycle(),
          m_original_mf->get_host_multi_sm_causal_window_source(),
          m_original_mf
              ->get_host_multi_sm_causal_window_source_sequence());
    }
  }
  m_israytrace = false;
  m_rtcore_v05_storage_traffic_class_set = 0;
  m_rtcore_v05_semantic_tag_set = 0;
  m_rtcore_v05_handoff_chunk = 0xffu;
  m_rtcore_v05_handoff_cache_policy_tag_set = 0;
  m_rtcore_v05_handoff_cache_policy_chunk = 0xffu;
  m_rtcore_v05_handoff_cache_policy_eligible = false;
  m_rtcore_v05_handoff_shared_backend = false;
  if (m_original_mf) {
    m_rtcore_v05_storage_traffic_class_set |=
        m_original_mf->get_rtcore_v05_storage_traffic_class_set();
    m_rtcore_v05_semantic_tag_set |=
        m_original_mf->get_rtcore_v05_semantic_tag_set();
    if (m_original_mf->has_rtcore_v05_handoff_chunk()) {
      m_rtcore_v05_handoff_chunk = static_cast<uint8_t>(
          m_original_mf->get_rtcore_v05_handoff_chunk());
    }
  }
  if (m_original_wr_mf) {
    m_rtcore_v05_storage_traffic_class_set |=
        m_original_wr_mf->get_rtcore_v05_storage_traffic_class_set();
    m_rtcore_v05_semantic_tag_set |=
        m_original_wr_mf->get_rtcore_v05_semantic_tag_set();
    if (m_original_wr_mf->has_rtcore_v05_handoff_chunk()) {
      assert(m_rtcore_v05_handoff_chunk == 0xffu ||
             m_rtcore_v05_handoff_chunk ==
                 m_original_wr_mf->get_rtcore_v05_handoff_chunk());
      m_rtcore_v05_handoff_chunk = static_cast<uint8_t>(
          m_original_wr_mf->get_rtcore_v05_handoff_chunk());
    }
  }
  m_rtcore_v05_dram_service_started = false;
  m_rtcore_v05_dram_service_completed = false;
  m_rtcore_v05_dram_service_start_cycle = 0;
  memset(&m_rtcore_v05_publication_ticket, 0,
         sizeof(m_rtcore_v05_publication_ticket));
  m_rtcore_v05_publication_ticket_valid = false;
  memset(&m_rtcore_v05_publication_preaccept, 0,
         sizeof(m_rtcore_v05_publication_preaccept));
  m_rtcore_v05_publication_preaccept_valid = false;
  memset(&m_rtcore_v05_live_access_preaccept, 0,
         sizeof(m_rtcore_v05_live_access_preaccept));
  m_rtcore_v05_live_access_preaccept_valid = false;
  if (host_multi_sm_shadow::enabled())
    host_multi_sm_shadow::record_mem_fetch_uid(
        m_request_uid, m_sid, m_wid,
        static_cast<unsigned>(m_access.get_type()),
        static_cast<uint64_t>(m_access.get_addr()));
}

void mem_fetch::set_rtcore_v05_storage_traffic_class(
    unsigned traffic_class) {
  assert(traffic_class > RTCORE_V04_STORAGE_TRAFFIC_INVALID &&
         traffic_class < RTCORE_V04_STORAGE_TRAFFIC_COUNT);
  const uint32_t class_bit = uint32_t{1} << (traffic_class - 1u);
  assert(m_rtcore_v05_storage_traffic_class_set == 0 ||
         m_rtcore_v05_storage_traffic_class_set == class_bit);
  m_rtcore_v05_storage_traffic_class_set = class_bit;
}

void mem_fetch::merge_rtcore_v05_storage_traffic_class_set(
    uint32_t class_set) {
  const uint32_t valid_mask =
      (uint32_t{1} << (RTCORE_V04_STORAGE_TRAFFIC_COUNT - 1u)) - 1u;
  assert(class_set != 0 && (class_set & ~valid_mask) == 0);
  m_rtcore_v05_storage_traffic_class_set |= class_set;
}

void mem_fetch::ensure_rtcore_v05_storage_traffic_class() {
  if (has_rtcore_v05_storage_traffic_class()) return;
  if (israytrace()) {
    set_rtcore_v05_storage_traffic_class(
        get_is_write() ? RTCORE_V04_STORAGE_TRAFFIC_LEGACY_RT_RESULT
                       : RTCORE_V04_STORAGE_TRAFFIC_LEGACY_BVH);
    return;
  }
  switch (get_access_type()) {
    case GLOBAL_ACC_R:
    case GLOBAL_ACC_W:
    case LOCAL_ACC_R:
    case LOCAL_ACC_W:
      set_rtcore_v05_storage_traffic_class(
          RTCORE_V04_STORAGE_TRAFFIC_ORDINARY_LSU);
      return;
    case L1_WRBK_ACC:
    case L2_WRBK_ACC:
    case L1_WR_ALLOC_R:
    case L2_WR_ALLOC_R:
      set_rtcore_v05_storage_traffic_class(
          RTCORE_V04_STORAGE_TRAFFIC_CACHE_INTERNAL);
      return;
    default:
      set_rtcore_v05_storage_traffic_class(
          RTCORE_V04_STORAGE_TRAFFIC_OTHER_GPU);
      return;
  }
}

void mem_fetch::set_rtcore_v05_semantic_tag_set(uint32_t tag_set) {
  assert(tag_set != 0);
  assert(m_rtcore_v05_semantic_tag_set == 0 ||
         m_rtcore_v05_semantic_tag_set == tag_set);
  m_rtcore_v05_semantic_tag_set = tag_set;
  set_rtcore_v05_storage_traffic_class(
      RTCORE_V04_STORAGE_TRAFFIC_V04_STORAGE);
}

void mem_fetch::merge_rtcore_v05_semantic_tag_set(uint32_t tag_set) {
  assert(tag_set != 0);
  assert(!m_rtcore_v05_dram_service_started);
  m_rtcore_v05_semantic_tag_set |= tag_set;
  merge_rtcore_v05_storage_traffic_class_set(
      uint32_t{1}
      << (RTCORE_V04_STORAGE_TRAFFIC_V04_STORAGE - 1u));
}

void mem_fetch::set_rtcore_v05_handoff_chunk(unsigned chunk) {
  assert(chunk < 4u);
  assert(m_rtcore_v05_handoff_chunk == 0xffu ||
         m_rtcore_v05_handoff_chunk == chunk);
  m_rtcore_v05_handoff_chunk = static_cast<uint8_t>(chunk);
}

void mem_fetch::merge_rtcore_v05_handoff_chunk(unsigned chunk) {
  assert(chunk < 4u);
  assert(m_rtcore_v05_handoff_chunk < 4u);
  assert(m_rtcore_v05_handoff_chunk == chunk);
}

void mem_fetch::set_rtcore_v05_handoff_cache_policy_eligibility(
    uint32_t tag_set, unsigned chunk) {
  using rtcore::v05::handoff_cache_policy::request_eligible;
  assert(request_eligible(tag_set, chunk, get_is_write()));
  assert(!m_rtcore_v05_handoff_cache_policy_eligible ||
         (m_rtcore_v05_handoff_cache_policy_tag_set == tag_set &&
          m_rtcore_v05_handoff_cache_policy_chunk == chunk));
  m_rtcore_v05_handoff_cache_policy_tag_set = tag_set;
  m_rtcore_v05_handoff_cache_policy_chunk = static_cast<uint8_t>(chunk);
  m_rtcore_v05_handoff_cache_policy_eligible = true;
}

void mem_fetch::begin_rtcore_v05_dram_service(unsigned long long cycle) {
  assert(has_rtcore_v05_semantic_tag_set() ||
         has_rtcore_v05_storage_traffic_class());
  assert(!m_rtcore_v05_dram_service_started &&
         !m_rtcore_v05_dram_service_completed);
  m_rtcore_v05_dram_service_started = true;
  m_rtcore_v05_dram_service_start_cycle = cycle;
}

unsigned long long mem_fetch::complete_rtcore_v05_dram_service(
    unsigned long long cycle) {
  assert(has_rtcore_v05_semantic_tag_set() ||
         has_rtcore_v05_storage_traffic_class());
  assert(m_rtcore_v05_dram_service_started &&
         !m_rtcore_v05_dram_service_completed);
  assert(cycle >= m_rtcore_v05_dram_service_start_cycle);
  m_rtcore_v05_dram_service_completed = true;
  return cycle - m_rtcore_v05_dram_service_start_cycle;
}

mem_fetch::~mem_fetch() {
  if (m_rtcore_v05_publication_ticket_valid ||
      m_rtcore_v05_publication_preaccept_valid ||
      m_rtcore_v05_live_access_preaccept_valid) {
    fprintf(stderr,
            "GPGPU-Sim: deleting mem_fetch with live Global384 "
            "publication metadata, request_uid=%u ticket=%u "
            "publication_preaccept=%u live_access_preaccept=%u "
            "is_write=%u access_type=%u address=0x%llx inst_empty=%u "
            "inst_load=%u inst_store=%u status=%u original_mf=%u "
            "original_wr_mf=%u\n",
            m_request_uid,
            m_rtcore_v05_publication_ticket_valid ? 1u : 0u,
            m_rtcore_v05_publication_preaccept_valid ? 1u : 0u,
            m_rtcore_v05_live_access_preaccept_valid ? 1u : 0u,
            get_is_write() ? 1u : 0u,
            static_cast<unsigned>(get_access_type()),
            static_cast<unsigned long long>(get_addr()),
            m_inst.empty() ? 1u : 0u,
            !m_inst.empty() && m_inst.is_load() ? 1u : 0u,
            !m_inst.empty() && m_inst.is_store() ? 1u : 0u,
            static_cast<unsigned>(m_status),
            original_mf != NULL ? 1u : 0u,
            original_wr_mf != NULL ? 1u : 0u);
    fflush(stderr);
    abort();
  }
  m_status = MEM_FETCH_DELETED; 
  // allocated_mf_set.erase(m_request_uid);
}

#define MF_TUP_BEGIN(X) static const char *Status_str[] = {
#define MF_TUP(X) #X
#define MF_TUP_END(X) \
  }                   \
  ;
#include "mem_fetch_status.tup"
#undef MF_TUP_BEGIN
#undef MF_TUP
#undef MF_TUP_END

void mem_fetch::print(FILE *fp, bool print_inst) const {
  if (this == NULL) {
    fprintf(fp, " <NULL mem_fetch pointer>\n");
    return;
  }
  fprintf(fp, "  mf: uid=%6u, sid%02u:w%02u, part=%u, ", m_request_uid, m_sid,
          m_wid, m_raw_addr.chip);
  m_access.print(fp);
  if ((unsigned)m_status < NUM_MEM_REQ_STAT)
    fprintf(fp, " status = %s (%llu), ", Status_str[m_status], m_status_change);
  else
    fprintf(fp, " status = %u??? (%llu), ", m_status, m_status_change);
  if (!m_inst.empty() && print_inst)
    m_inst.print(fp);
  else
    fprintf(fp, "\n");
}

void mem_fetch::set_status(enum mem_fetch_status status,
                           unsigned long long cycle) {
  m_status = status;
  m_status_change = cycle;
  static const bool trace_reads =
      sm_pipeline_candidates::selected("VULKAN_SIM_SM_5060_MEMORY_TRACE");
  if (trace_reads && get_access_type() == GLOBAL_ACC_R && !israytrace() &&
      !isatomic() && (unsigned)status < NUM_MEM_REQ_STAT) {
    printf("SM5060_READ sid=%u warp=%u inst=%u mf=%u addr=0x%llx stage=%s cycle=%llu\n",
           m_sid, m_wid, m_inst.empty() ? 0 : m_inst.get_uid(), m_request_uid,
           (unsigned long long)get_addr(), Status_str[status], cycle);
  }
  if (israytrace()) time_vector_update(m_request_uid, status, cycle, m_type);
}

bool mem_fetch::isatomic() const {
  if (m_inst.empty()) return false;
  return m_inst.isatomic();
}

void mem_fetch::do_atomic() { m_inst.do_atomic(m_access.get_warp_mask()); }

bool mem_fetch::istexture() const {
  if (m_inst.empty()) return false;
  return m_inst.space.get_type() == tex_space;
}

bool mem_fetch::isconst() const {
  if (m_inst.empty()) return false;
  return (m_inst.space.get_type() == const_space) ||
         (m_inst.space.get_type() == param_space_kernel);
}

bool mem_fetch::attach_rtcore_v05_publication_ticket(
    const rtcore::v05::pre_submit_publication::
        publication_ticket_v0 &token) {
  if (m_rtcore_v05_publication_ticket_valid ||
      m_rtcore_v05_publication_preaccept_valid ||
      m_rtcore_v05_live_access_preaccept_valid ||
      token.transaction_id == 0 || token.record_id == 0) {
    return false;
  }
  m_rtcore_v05_publication_ticket = token;
  m_rtcore_v05_publication_ticket_valid = true;
  return true;
}

bool mem_fetch::take_rtcore_v05_publication_ticket(
    rtcore::v05::pre_submit_publication::
        publication_ticket_v0 *token) {
  if (!m_rtcore_v05_publication_ticket_valid || token == NULL) {
    return false;
  }
  *token = m_rtcore_v05_publication_ticket;
  memset(&m_rtcore_v05_publication_ticket, 0,
         sizeof(m_rtcore_v05_publication_ticket));
  m_rtcore_v05_publication_ticket_valid = false;
  return true;
}

bool mem_fetch::attach_rtcore_v05_publication_preaccept(
    const rtcore::v05::pre_submit_publication::
        publication_store_v0 &store) {
  if (m_rtcore_v05_publication_preaccept_valid ||
      m_rtcore_v05_live_access_preaccept_valid ||
      m_rtcore_v05_publication_ticket_valid ||
      store.aligned_32b_address == 0 || store.byte_mask == 0) {
    return false;
  }
  m_rtcore_v05_publication_preaccept = store;
  m_rtcore_v05_publication_preaccept_valid = true;
  return true;
}

bool mem_fetch::take_rtcore_v05_publication_preaccept(
    rtcore::v05::pre_submit_publication::
        publication_store_v0 *store) {
  if (!m_rtcore_v05_publication_preaccept_valid || store == NULL) {
    return false;
  }
  *store = m_rtcore_v05_publication_preaccept;
  memset(&m_rtcore_v05_publication_preaccept, 0,
         sizeof(m_rtcore_v05_publication_preaccept));
  m_rtcore_v05_publication_preaccept_valid = false;
  return true;
}

bool mem_fetch::attach_rtcore_v05_live_access_preaccept(
    const rtcore::v05::pre_submit_publication::live_access_v0 &access) {
  if (m_rtcore_v05_live_access_preaccept_valid ||
      m_rtcore_v05_publication_preaccept_valid ||
      m_rtcore_v05_publication_ticket_valid ||
      access.aligned_32b_address == 0 || access.byte_mask == 0) {
    return false;
  }
  m_rtcore_v05_live_access_preaccept = access;
  m_rtcore_v05_live_access_preaccept_valid = true;
  return true;
}

bool mem_fetch::take_rtcore_v05_live_access_preaccept(
    rtcore::v05::pre_submit_publication::live_access_v0 *access) {
  if (!m_rtcore_v05_live_access_preaccept_valid || access == NULL) {
    return false;
  }
  *access = m_rtcore_v05_live_access_preaccept;
  memset(&m_rtcore_v05_live_access_preaccept, 0,
         sizeof(m_rtcore_v05_live_access_preaccept));
  m_rtcore_v05_live_access_preaccept_valid = false;
  return true;
}

/// Returns number of flits traversing interconnect. simt_to_mem specifies the
/// direction
unsigned mem_fetch::get_num_flits(bool simt_to_mem) {
  unsigned sz = 0;
  // If atomic, write going to memory, or read coming back from memory, size =
  // ctrl + data. Else, only ctrl
  if (isatomic() || (simt_to_mem && get_is_write()) ||
      !(simt_to_mem || get_is_write()))
    sz = size();
  else
    sz = get_ctrl_size();

  return (sz / icnt_flit_size) + ((sz % icnt_flit_size) ? 1 : 0);
}
