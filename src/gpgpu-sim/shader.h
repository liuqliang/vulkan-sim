// Copyright (c) 2009-2011, Tor M. Aamodt, Wilson W.L. Fung, Andrew Turner,
// Ali Bakhoda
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

#ifndef SHADER_H
#define SHADER_H

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <bitset>
#include <deque>
#include <list>
#include <map>
#include <set>
#include <utility>
#include <vector>

//#include "../cuda-sim/ptx.tab.h"

#include "../abstract_hardware_model.h"
#include "delayqueue.h"
#include "dram.h"
#include "gpu-cache.h"
#include "mem_fetch.h"
#include "scoreboard.h"
#include "stack.h"
#include "stats.h"
#include "traffic_breakdown.h"
#include "ray_coherency_engine.h"
#include "../cuda-sim/rtcore_simulator_profile.h"
#include "../cuda-sim/rtcore_continuation_cf_protocol.h"
#include "../cuda-sim/rtcore_continuation_handoff.h"
#include "../cuda-sim/rtcore_continuation_resources.h"

#define NO_OP_FLAG 0xFF

/* READ_PACKET_SIZE:
   bytes: 6 address (flit can specify chanel so this gives up to ~2GB/channel,
   so good for now), 2 bytes   [shaderid + mshrid](14 bits) + req_size(0-2 bits
   if req_size variable) - so up to 2^14 = 16384 mshr total
 */

#define READ_PACKET_SIZE 8

// WRITE_PACKET_SIZE: bytes: 6 address, 2 miscelaneous.
#define WRITE_PACKET_SIZE 8

#define WRITE_MASK_SIZE 8

void rtcore_v05_record_l2_service_access(
    mem_fetch *mf, const cache_access_observation &observation,
    enum cache_request_status status, const std::list<cache_event> &events,
    unsigned long long cycle);
void rtcore_v05_record_dram_service_request(mem_fetch *mf,
                                             unsigned long long cycle);
void rtcore_v05_record_dram_service_response(mem_fetch *mf,
                                              unsigned long long cycle);
bool rtcore_v05_storage_attribution_enabled();
void rtcore_v05_record_storage_l1_access(
    mem_fetch *mf, uint32_t class_set,
    const cache_access_observation &observation,
    enum cache_request_status status, const std::list<cache_event> &events,
    unsigned long long cycle);

class gpgpu_context;

enum exec_unit_type_t {
  NONE = 0,
  SP = 1,
  SFU = 2,
  MEM = 3,
  DP = 4,
  INT = 5,
  TENSOR = 6,
  SPECIALIZED = 7,
  RT = 8,
  CONTINUATION_CF = 9
};

class thread_ctx_t {
 public:
  unsigned m_cta_id;  // hardware CTA this thread belongs

  // per thread stats (ac stands for accumulative).
  unsigned n_insn;
  unsigned n_insn_ac;
  unsigned n_l1_mis_ac;
  unsigned n_l1_mrghit_ac;
  unsigned n_l1_access_ac;

  bool m_active;
};

class shd_warp_t {
 public:
  shd_warp_t(class shader_core_ctx *shader, unsigned warp_size)
      : m_shader(shader), m_warp_size(warp_size) {
    m_stores_outstanding = 0;
    m_inst_in_pipeline = 0;
    reset();
  }
  void reset() {
    assert(m_stores_outstanding == 0);
    assert(m_inst_in_pipeline == 0);
    m_imiss_pending = false;
    m_warp_id = (unsigned)-1;
    m_dynamic_warp_id = (unsigned)-1;
    n_completed = m_warp_size;
    m_n_atomic = 0;
    m_membar = false;
    m_rtcore_v05_initial_publication_fence_pc = 0;
    m_rtcore_v05_initial_publication_fence_pc_valid = false;
    m_rtcore_v05_initial_publication_membar = false;
    m_rtcore_v05_live_publication_membar = false;
    m_rtcore_v05_live_publication_round = {};
    m_done_exit = true;
    m_last_fetch = 0;
    m_next = 0;

    // Jin: cdp support
    m_cdp_latency = 0;
    m_cdp_dummy = false;
  }
  void init(address_type start_pc, unsigned cta_id, unsigned wid,
            const std::bitset<MAX_WARP_SIZE> &active,
            unsigned dynamic_warp_id) {
    m_cta_id = cta_id;
    m_warp_id = wid;
    m_dynamic_warp_id = dynamic_warp_id;
    m_next_pc = start_pc;
    assert(n_completed >= active.count());
    assert(n_completed <= m_warp_size);
    n_completed -= active.count();  // active threads are not yet completed
    m_active_threads = active;
    m_done_exit = false;

    // Jin: cdp support
    m_cdp_latency = 0;
    m_cdp_dummy = false;
  }

  bool functional_done() const;
  bool waiting();  // not const due to membar
  bool hardware_done() const;

  bool virtualized();
  bool pending_reconvergence();
  bool blocked();
  bool valid();
  bool done_exit() const { return m_done_exit; }
  void set_done_exit() { m_done_exit = true; }

  void print(FILE *fout) const;
  void print_ibuffer(FILE *fout) const;

  unsigned get_n_completed() const { return n_completed; }
  void set_completed(unsigned lane) {
    assert(m_active_threads.test(lane));
    m_active_threads.reset(lane);
    n_completed++;
  }

  void set_last_fetch(unsigned long long sim_cycle) {
    m_last_fetch = sim_cycle;
  }

  unsigned get_n_atomic() const { return m_n_atomic; }
  void inc_n_atomic() { m_n_atomic++; }
  void dec_n_atomic(unsigned n) { m_n_atomic -= n; }

  void arm_rtcore_v05_initial_publication_fence(address_type pc) {
    m_rtcore_v05_initial_publication_fence_pc = pc;
    m_rtcore_v05_initial_publication_fence_pc_valid = true;
  }
  bool claim_rtcore_v05_initial_publication_fence(address_type pc) {
    if (!m_rtcore_v05_initial_publication_fence_pc_valid ||
        m_rtcore_v05_initial_publication_fence_pc != pc) {
      return false;
    }
    m_rtcore_v05_initial_publication_fence_pc_valid = false;
    return true;
  }
  void set_membar(
      bool rtcore_v05_initial_publication = false,
      const rtcore::v05::pre_submit_publication::
          live_publication_round_request_v0 *live_round = NULL) {
    m_membar = true;
    m_rtcore_v05_initial_publication_membar =
        rtcore_v05_initial_publication;
    m_rtcore_v05_live_publication_membar = live_round != NULL;
    if (live_round != NULL) m_rtcore_v05_live_publication_round = *live_round;
  }
  void clear_membar() {
    m_membar = false;
    m_rtcore_v05_initial_publication_membar = false;
    m_rtcore_v05_live_publication_membar = false;
    m_rtcore_v05_live_publication_round = {};
  }
  bool get_membar() const { return m_membar; }
  bool get_rtcore_v05_initial_publication_membar() const {
    return m_rtcore_v05_initial_publication_membar;
  }
  bool get_rtcore_v05_live_publication_membar() const {
    return m_rtcore_v05_live_publication_membar;
  }
  const rtcore::v05::pre_submit_publication::
      live_publication_round_request_v0 &
  get_rtcore_v05_live_publication_round() const {
    return m_rtcore_v05_live_publication_round;
  }
  virtual address_type get_pc() const { return m_next_pc; }
  void set_next_pc(address_type pc) { m_next_pc = pc; }

  void store_info_of_last_inst_at_barrier(const warp_inst_t *pI) {
    m_inst_at_barrier = *pI;
  }
  warp_inst_t *restore_info_of_last_inst_at_barrier() {
    return &m_inst_at_barrier;
  }

  void ibuffer_fill(unsigned slot, const warp_inst_t *pI) {
    assert(slot < IBUFFER_SIZE);
    m_ibuffer[slot].m_inst = pI;
    m_ibuffer[slot].m_valid = true;
    m_next = 0;
  }
  bool ibuffer_empty() const {
    for (unsigned i = 0; i < IBUFFER_SIZE; i++)
      if (m_ibuffer[i].m_valid) return false;
    return true;
  }
  void ibuffer_flush() {
    for (unsigned i = 0; i < IBUFFER_SIZE; i++) {
      if (m_ibuffer[i].m_valid) dec_inst_in_pipeline();
      m_ibuffer[i].m_inst = NULL;
      m_ibuffer[i].m_valid = false;
    }
  }
  const warp_inst_t *ibuffer_next_inst() { return m_ibuffer[m_next].m_inst; }
  bool ibuffer_next_valid() { return m_ibuffer[m_next].m_valid; }
  void ibuffer_free() {
    m_ibuffer[m_next].m_inst = NULL;
    m_ibuffer[m_next].m_valid = false;
  }
  void ibuffer_step() { m_next = (m_next + 1) % IBUFFER_SIZE; }

  bool imiss_pending() const { return m_imiss_pending; }
  void set_imiss_pending() { m_imiss_pending = true; }
  void clear_imiss_pending() { m_imiss_pending = false; }

  bool stores_done() const { return m_stores_outstanding == 0; }
  void inc_store_req() { m_stores_outstanding++; }
  void dec_store_req() {
    assert(m_stores_outstanding > 0);
    m_stores_outstanding--;
  }

  unsigned num_inst_in_buffer() const {
    unsigned count = 0;
    for (unsigned i = 0; i < IBUFFER_SIZE; i++) {
      if (m_ibuffer[i].m_valid) count++;
    }
    return count;
  }
  unsigned num_inst_in_pipeline() const { return m_inst_in_pipeline; }
  unsigned num_issued_inst_in_pipeline() const {
    return (num_inst_in_pipeline() - num_inst_in_buffer());
  }
  bool inst_in_pipeline() const { return m_inst_in_pipeline > 0; }
  void inc_inst_in_pipeline() { m_inst_in_pipeline++; }
  void dec_inst_in_pipeline() {
    assert(m_inst_in_pipeline > 0);
    m_inst_in_pipeline--;
  }

  void check_time_out();

  unsigned get_cta_id() const { return m_cta_id; }

  unsigned get_dynamic_warp_id() const { return m_dynamic_warp_id; }
  unsigned get_warp_id() const { return m_warp_id; }

  class shader_core_ctx * get_shader() { return m_shader; }
 private:
  static const unsigned IBUFFER_SIZE = 2;
  class shader_core_ctx *m_shader;
  unsigned m_cta_id;
  unsigned m_warp_id;
  unsigned m_warp_size;
  unsigned m_dynamic_warp_id;

  address_type m_next_pc;
  unsigned n_completed;  // number of threads in warp completed
  std::bitset<MAX_WARP_SIZE> m_active_threads;

  bool m_imiss_pending;

  struct ibuffer_entry {
    ibuffer_entry() {
      m_valid = false;
      m_inst = NULL;
    }
    const warp_inst_t *m_inst;
    bool m_valid;
  };

  warp_inst_t m_inst_at_barrier;
  ibuffer_entry m_ibuffer[IBUFFER_SIZE];
  unsigned m_next;

  unsigned m_n_atomic;  // number of outstanding atomic operations
  bool m_membar;        // if true, warp is waiting at memory barrier
  address_type m_rtcore_v05_initial_publication_fence_pc;
  bool m_rtcore_v05_initial_publication_fence_pc_valid;
  bool m_rtcore_v05_initial_publication_membar;
  bool m_rtcore_v05_live_publication_membar;
  rtcore::v05::pre_submit_publication::live_publication_round_request_v0
      m_rtcore_v05_live_publication_round;

  bool m_done_exit;  // true once thread exit has been registered for threads in
                     // this warp

  unsigned long long m_last_fetch;

  unsigned m_stores_outstanding;  // number of store requests sent but not yet
                                  // acknowledged
  unsigned m_inst_in_pipeline;

  // Jin: cdp support
 public:
  unsigned int m_cdp_latency;
  bool m_cdp_dummy;
};

inline unsigned hw_tid_from_wid(unsigned wid, unsigned warp_size, unsigned i) {
  return wid * warp_size + i;
};
inline unsigned wid_from_hw_tid(unsigned tid, unsigned warp_size) {
  return tid / warp_size;
};

const unsigned WARP_PER_CTA_MAX = 64;
typedef std::bitset<WARP_PER_CTA_MAX> warp_set_t;

int register_bank(int regnum, int wid, unsigned num_banks,
                  unsigned bank_warp_shift, bool sub_core_model,
                  unsigned banks_per_sched, unsigned sched_id);

class shader_core_ctx;
class shader_core_config;
class shader_core_stats;

enum scheduler_prioritization_type {
  SCHEDULER_PRIORITIZATION_LRR = 0,   // Loose Round Robin
  SCHEDULER_PRIORITIZATION_SRR,       // Strict Round Robin
  SCHEDULER_PRIORITIZATION_GTO,       // Greedy Then Oldest
  SCHEDULER_PRIORITIZATION_GTLRR,     // Greedy Then Loose Round Robin
  SCHEDULER_PRIORITIZATION_GTY,       // Greedy Then Youngest
  SCHEDULER_PRIORITIZATION_OLDEST,    // Oldest First
  SCHEDULER_PRIORITIZATION_YOUNGEST,  // Youngest First
};

// Each of these corresponds to a string value in the gpgpsim.config file
// For example - to specify the LRR scheudler the config must contain lrr
enum concrete_scheduler {
  CONCRETE_SCHEDULER_LRR = 0,
  CONCRETE_SCHEDULER_GTO,
  CONCRETE_SCHEDULER_TWO_LEVEL_ACTIVE,
  CONCRETE_SCHEDULER_WARP_LIMITING,
  CONCRETE_SCHEDULER_OLDEST_FIRST,
  NUM_CONCRETE_SCHEDULERS
};

class scheduler_unit {  // this can be copied freely, so can be used in std
                        // containers.
 public:
  scheduler_unit(shader_core_stats *stats, shader_core_ctx *shader,
                 Scoreboard *scoreboard, simt_stack **simt,
                 simt_tables **simt_tb,
                 std::vector<shd_warp_t *> *warp, register_set *sp_out,
                 register_set *dp_out, register_set *sfu_out,
                 register_set *int_out, register_set *tensor_core_out,
                 register_set *rt_core_out,
                 std::vector<register_set *> &spec_cores_out,
                 register_set *mem_out, int id)
      : m_supervised_warps(),
        m_stats(stats),
        m_shader(shader),
        m_scoreboard(scoreboard),
        m_simt_stack(simt),
        m_simt_tables(simt_tb),
        /*m_pipeline_reg(pipe_regs),*/ m_warp(warp),
        m_sp_out(sp_out),
        m_dp_out(dp_out),
        m_sfu_out(sfu_out),
        m_int_out(int_out),
        m_tensor_core_out(tensor_core_out),
        m_rt_core_out(rt_core_out),
        m_spec_cores_out(spec_cores_out),
        m_mem_out(mem_out),
        m_id(id) {}
  virtual ~scheduler_unit() {}
  virtual void add_supervised_warp_id(int i) {
    m_supervised_warps.push_back(&warp(i));
  }
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.end();
  }

  // The core scheduler cycle method is meant to be common between
  // all the derived schedulers.  The scheduler's behaviour can be
  // modified by changing the contents of the m_next_cycle_prioritized_warps
  // list.
  void cycle();

  // These are some common ordering fucntions that the
  // higher order schedulers can take advantage of
  template <typename T>
  void order_lrr(
      typename std::vector<T> &result_list,
      const typename std::vector<T> &input_list,
      const typename std::vector<T>::const_iterator &last_issued_from_input,
      unsigned num_warps_to_add);

  enum OrderingType {
    // The item that issued last is prioritized first then the sorted result
    // of the priority_function
    ORDERING_GREEDY_THEN_PRIORITY_FUNC = 0,
    // No greedy scheduling based on last to issue. Only the priority function
    // determines priority
    ORDERED_PRIORITY_FUNC_ONLY,
    NUM_ORDERING,
  };
  template <typename U>
  void order_by_priority(
      std::vector<U> &result_list, const typename std::vector<U> &input_list,
      const typename std::vector<U>::const_iterator &last_issued_from_input,
      unsigned num_warps_to_add, OrderingType age_ordering,
      bool (*priority_func)(U lhs, U rhs));
  static bool sort_warps_by_oldest_dynamic_id(shd_warp_t *lhs, shd_warp_t *rhs);

  // Derived classes can override this function to populate
  // m_supervised_warps with their scheduling policies
  virtual void order_warps() = 0;

  int get_schd_id() const { return m_id; }

 protected:
  virtual void do_on_warp_issued(
      unsigned warp_id, unsigned num_issued,
      const std::vector<shd_warp_t *>::const_iterator &prioritized_iter);
  virtual void do_on_continuation_pseudo_op_issued(
      unsigned warp_id, unsigned num_issued,
      const std::vector<shd_warp_t *>::const_iterator &prioritized_iter);
  inline int get_sid() const;

 protected:
  shd_warp_t &warp(int i);

  // This is the prioritized warp list that is looped over each cycle to
  // determine which warp gets to issue.
  std::vector<shd_warp_t *> m_next_cycle_prioritized_warps;
  // The m_supervised_warps list is all the warps this scheduler is supposed to
  // arbitrate between.  This is useful in systems where there is more than
  // one warp scheduler. In a single scheduler system, this is simply all
  // the warps assigned to this core.
  std::vector<shd_warp_t *> m_supervised_warps;
  // This is the iterator pointer to the last supervised warp you issued
  std::vector<shd_warp_t *>::const_iterator m_last_supervised_issued;
  shader_core_stats *m_stats;
  shader_core_ctx *m_shader;
  // these things should become accessors: but would need a bigger rearchitect
  // of how shader_core_ctx interacts with its parts.
  Scoreboard *m_scoreboard;
  simt_stack **m_simt_stack;
  simt_tables **m_simt_tables;
  // warp_inst_t** m_pipeline_reg;
  std::vector<shd_warp_t *> *m_warp;
  register_set *m_sp_out;
  register_set *m_dp_out;
  register_set *m_sfu_out;
  register_set *m_int_out;
  register_set *m_tensor_core_out;
  register_set *m_rt_core_out;
  register_set *m_mem_out;
  std::vector<register_set *> &m_spec_cores_out;

  int m_id;
};

class lrr_scheduler : public scheduler_unit {
 public:
  lrr_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                Scoreboard *scoreboard, simt_stack **simt,
                simt_tables **simt_tb,
                std::vector<shd_warp_t *> *warp, register_set *sp_out,
                register_set *dp_out, register_set *sfu_out,
                register_set *int_out, register_set *tensor_core_out, register_set *rt_core_out,
                std::vector<register_set *> &spec_cores_out,
                register_set *mem_out, int id)
      : scheduler_unit(stats, shader, scoreboard, simt, simt_tb, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, rt_core_out, spec_cores_out,
                       mem_out, id) {}
  virtual ~lrr_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.end();
  }
};

class gto_scheduler : public scheduler_unit {
 public:
  gto_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                Scoreboard *scoreboard, simt_stack **simt,
                simt_tables **simt_tb,
                std::vector<shd_warp_t *> *warp, register_set *sp_out,
                register_set *dp_out, register_set *sfu_out,
                register_set *int_out, register_set *tensor_core_out, register_set *rt_core_out,
                std::vector<register_set *> &spec_cores_out,
                register_set *mem_out, int id)
      : scheduler_unit(stats, shader, scoreboard, simt, simt_tb, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, rt_core_out, spec_cores_out,
                       mem_out, id) {}
  virtual ~gto_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.begin();
  }
};

class oldest_scheduler : public scheduler_unit {
 public:
  oldest_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                   Scoreboard *scoreboard, simt_stack **simt,
                   simt_tables **simt_tb,
                   std::vector<shd_warp_t *> *warp, register_set *sp_out,
                   register_set *dp_out, register_set *sfu_out,
                   register_set *int_out, register_set *tensor_core_out, register_set *rt_core_out,
                   std::vector<register_set *> &spec_cores_out,
                   register_set *mem_out, int id)
      : scheduler_unit(stats, shader, scoreboard, simt, simt_tb, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, rt_core_out, spec_cores_out,
                       mem_out, id) {}
  virtual ~oldest_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.begin();
  }
};

class two_level_active_scheduler : public scheduler_unit {
 public:
  two_level_active_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                             Scoreboard *scoreboard, simt_stack **simt,
                             simt_tables **simt_tb,
                             std::vector<shd_warp_t *> *warp,
                             register_set *sp_out, register_set *dp_out,
                             register_set *sfu_out, register_set *int_out,
                             register_set *tensor_core_out, register_set *rt_core_out,
                             std::vector<register_set *> &spec_cores_out,
                             register_set *mem_out, int id, char *config_str)
      : scheduler_unit(stats, shader, scoreboard, simt, simt_tb, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, rt_core_out, spec_cores_out,
                       mem_out, id),
        m_pending_warps() {
    unsigned inner_level_readin;
    unsigned outer_level_readin;
    int ret =
        sscanf(config_str, "two_level_active:%d:%d:%d", &m_max_active_warps,
               &inner_level_readin, &outer_level_readin);
    assert(3 == ret);
    m_inner_level_prioritization =
        (scheduler_prioritization_type)inner_level_readin;
    m_outer_level_prioritization =
        (scheduler_prioritization_type)outer_level_readin;
  }
  virtual ~two_level_active_scheduler() {}
  virtual void order_warps();
  void add_supervised_warp_id(int i) {
    if (m_next_cycle_prioritized_warps.size() < m_max_active_warps) {
      m_next_cycle_prioritized_warps.push_back(&warp(i));
    } else {
      m_pending_warps.push_back(&warp(i));
    }
  }
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.begin();
  }

 protected:
  virtual void do_on_warp_issued(
      unsigned warp_id, unsigned num_issued,
      const std::vector<shd_warp_t *>::const_iterator &prioritized_iter);
  virtual void do_on_continuation_pseudo_op_issued(
      unsigned warp_id, unsigned num_issued,
      const std::vector<shd_warp_t *>::const_iterator &prioritized_iter);

 private:
  std::deque<shd_warp_t *> m_pending_warps;
  scheduler_prioritization_type m_inner_level_prioritization;
  scheduler_prioritization_type m_outer_level_prioritization;
  unsigned m_max_active_warps;
};

// Static Warp Limiting Scheduler
class swl_scheduler : public scheduler_unit {
 public:
  swl_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                Scoreboard *scoreboard, simt_stack **simt,
                simt_tables **simt_tb,
                std::vector<shd_warp_t *> *warp, register_set *sp_out,
                register_set *dp_out, register_set *sfu_out,
                register_set *int_out, register_set *tensor_core_out, register_set *rt_core_out,
                std::vector<register_set *> &spec_cores_out,
                register_set *mem_out, int id, char *config_string);
  virtual ~swl_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.begin();
  }

 protected:
  scheduler_prioritization_type m_prioritization;
  unsigned m_num_warps_to_limit;
};

class opndcoll_rfu_t {  // operand collector based register file unit
 public:
  // constructors
  opndcoll_rfu_t() {
    m_num_banks = 0;
    m_shader = NULL;
    m_initialized = false;
  }
  void add_cu_set(unsigned cu_set, unsigned num_cu, unsigned num_dispatch);
  typedef std::vector<register_set *> port_vector_t;
  typedef std::vector<unsigned int> uint_vector_t;
  void add_port(port_vector_t &input, port_vector_t &ouput,
                uint_vector_t cu_sets);
  void init(unsigned num_banks, shader_core_ctx *shader);

  // modifiers
  bool writeback(warp_inst_t &warp);

  void step() {
    dispatch_ready_cu();
    allocate_reads();
    for (unsigned p = 0; p < m_in_ports.size(); p++) allocate_cu(p);
    process_banks();
  }

  void dump(FILE *fp) const {
    fprintf(fp, "\n");
    fprintf(fp, "Operand Collector State:\n");
    for (unsigned n = 0; n < m_cu.size(); n++) {
      fprintf(fp, "   CU-%2u: ", n);
      m_cu[n]->dump(fp, m_shader);
    }
    m_arbiter.dump(fp);
  }

  shader_core_ctx *shader_core() { return m_shader; }

 private:
  void process_banks() { m_arbiter.reset_alloction(); }

  void dispatch_ready_cu();
  void allocate_cu(unsigned port);
  void allocate_reads();

  // types

  class collector_unit_t;

  class op_t {
   public:
    op_t() { m_valid = false; }
    op_t(collector_unit_t *cu, unsigned op, unsigned reg, unsigned num_banks,
         unsigned bank_warp_shift, bool sub_core_model,
         unsigned banks_per_sched, unsigned sched_id) {
      m_valid = true;
      m_warp = NULL;
      m_cu = cu;
      m_operand = op;
      m_register = reg;
      m_shced_id = sched_id;
      m_bank = register_bank(reg, cu->get_warp_id(), num_banks, bank_warp_shift,
                             sub_core_model, banks_per_sched, sched_id);
    }
    op_t(const warp_inst_t *warp, unsigned reg, unsigned num_banks,
         unsigned bank_warp_shift, bool sub_core_model,
         unsigned banks_per_sched, unsigned sched_id) {
      m_valid = true;
      m_warp = warp;
      m_register = reg;
      m_cu = NULL;
      m_operand = -1;
      m_shced_id = sched_id;
      m_bank = register_bank(reg, warp->warp_id(), num_banks, bank_warp_shift,
                             sub_core_model, banks_per_sched, sched_id);
    }

    // accessors
    bool valid() const { return m_valid; }
    unsigned get_reg() const {
      assert(m_valid);
      return m_register;
    }
    unsigned get_wid() const {
      if (m_warp)
        return m_warp->warp_id();
      else if (m_cu)
        return m_cu->get_warp_id();
      else
        abort();
    }
    unsigned get_sid() const { return m_shced_id; }
    unsigned get_active_count() const {
      if (m_warp)
        return m_warp->active_count();
      else if (m_cu)
        return m_cu->get_active_count();
      else
        abort();
    }
    const active_mask_t &get_active_mask() {
      if (m_warp)
        return m_warp->get_active_mask();
      else if (m_cu)
        return m_cu->get_active_mask();
      else
        abort();
    }
    unsigned get_sp_op() const {
      if (m_warp)
        return m_warp->sp_op;
      else if (m_cu)
        return m_cu->get_sp_op();
      else
        abort();
    }
    unsigned get_oc_id() const { return m_cu->get_id(); }
    unsigned get_bank() const { return m_bank; }
    unsigned get_operand() const { return m_operand; }
    void dump(FILE *fp) const {
      if (m_cu)
        fprintf(fp, " <R%u, CU:%u, w:%02u> ", m_register, m_cu->get_id(),
                m_cu->get_warp_id());
      else if (!m_warp->empty())
        fprintf(fp, " <R%u, wid:%02u> ", m_register, m_warp->warp_id());
    }
    std::string get_reg_string() const {
      char buffer[64];
      snprintf(buffer, 64, "R%u", m_register);
      return std::string(buffer);
    }

    // modifiers
    void reset() { m_valid = false; }

   private:
    bool m_valid;
    collector_unit_t *m_cu;
    const warp_inst_t *m_warp;
    unsigned m_operand;  // operand offset in instruction. e.g., add r1,r2,r3;
                         // r2 is oprd 0, r3 is 1 (r1 is dst)
    unsigned m_register;
    unsigned m_bank;
    unsigned m_shced_id;  // scheduler id that has issued this inst
  };

  enum alloc_t {
    NO_ALLOC,
    READ_ALLOC,
    WRITE_ALLOC,
  };

  class allocation_t {
   public:
    allocation_t() { m_allocation = NO_ALLOC; }
    bool is_read() const { return m_allocation == READ_ALLOC; }
    bool is_write() const { return m_allocation == WRITE_ALLOC; }
    bool is_free() const { return m_allocation == NO_ALLOC; }
    void dump(FILE *fp) const {
      if (m_allocation == NO_ALLOC) {
        fprintf(fp, "<free>");
      } else if (m_allocation == READ_ALLOC) {
        fprintf(fp, "rd: ");
        m_op.dump(fp);
      } else if (m_allocation == WRITE_ALLOC) {
        fprintf(fp, "wr: ");
        m_op.dump(fp);
      }
      fprintf(fp, "\n");
    }
    void alloc_read(const op_t &op) {
      assert(is_free());
      m_allocation = READ_ALLOC;
      m_op = op;
    }
    void alloc_write(const op_t &op) {
      assert(is_free());
      m_allocation = WRITE_ALLOC;
      m_op = op;
    }
    void reset() { m_allocation = NO_ALLOC; }

   private:
    enum alloc_t m_allocation;
    op_t m_op;
  };

  class arbiter_t {
   public:
    // constructors
    arbiter_t() {
      m_queue = NULL;
      m_allocated_bank = NULL;
      m_allocator_rr_head = NULL;
      _inmatch = NULL;
      _outmatch = NULL;
      _request = NULL;
      m_last_cu = 0;
    }
    void init(unsigned num_cu, unsigned num_banks) {
      assert(num_cu > 0);
      assert(num_banks > 0);
      m_num_collectors = num_cu;
      m_num_banks = num_banks;
      _inmatch = new int[m_num_banks];
      _outmatch = new int[m_num_collectors];
      _request = new int *[m_num_banks];
      for (unsigned i = 0; i < m_num_banks; i++)
        _request[i] = new int[m_num_collectors];
      m_queue = new std::list<op_t>[num_banks];
      m_allocated_bank = new allocation_t[num_banks];
      m_allocator_rr_head = new unsigned[num_cu];
      for (unsigned n = 0; n < num_cu; n++)
        m_allocator_rr_head[n] = n % num_banks;
      reset_alloction();
    }

    // accessors
    void dump(FILE *fp) const {
      fprintf(fp, "\n");
      fprintf(fp, "  Arbiter State:\n");
      fprintf(fp, "  requests:\n");
      for (unsigned b = 0; b < m_num_banks; b++) {
        fprintf(fp, "    bank %u : ", b);
        std::list<op_t>::const_iterator o = m_queue[b].begin();
        for (; o != m_queue[b].end(); o++) {
          o->dump(fp);
        }
        fprintf(fp, "\n");
      }
      fprintf(fp, "  grants:\n");
      for (unsigned b = 0; b < m_num_banks; b++) {
        fprintf(fp, "    bank %u : ", b);
        m_allocated_bank[b].dump(fp);
      }
      fprintf(fp, "\n");
    }

    // modifiers
    std::list<op_t> allocate_reads();

    void add_read_requests(collector_unit_t *cu) {
      const op_t *src = cu->get_operands();
      for (unsigned i = 0; i < MAX_REG_OPERANDS * 2; i++) {
        const op_t &op = src[i];
        if (op.valid()) {
          unsigned bank = op.get_bank();
          m_queue[bank].push_back(op);
        }
      }
    }
    bool bank_idle(unsigned bank) const {
      return m_allocated_bank[bank].is_free();
    }
    void allocate_bank_for_write(unsigned bank, const op_t &op) {
      assert(bank < m_num_banks);
      m_allocated_bank[bank].alloc_write(op);
    }
    void allocate_for_read(unsigned bank, const op_t &op) {
      assert(bank < m_num_banks);
      m_allocated_bank[bank].alloc_read(op);
    }
    void reset_alloction() {
      for (unsigned b = 0; b < m_num_banks; b++) m_allocated_bank[b].reset();
    }

   private:
    unsigned m_num_banks;
    unsigned m_num_collectors;

    allocation_t *m_allocated_bank;  // bank # -> register that wins
    std::list<op_t> *m_queue;

    unsigned *
        m_allocator_rr_head;  // cu # -> next bank to check for request (rr-arb)
    unsigned m_last_cu;       // first cu to check while arb-ing banks (rr)

    int *_inmatch;
    int *_outmatch;
    int **_request;
  };

  class input_port_t {
   public:
    input_port_t(port_vector_t &input, port_vector_t &output,
                 uint_vector_t cu_sets)
        : m_in(input), m_out(output), m_cu_sets(cu_sets) {
      assert(input.size() == output.size());
      assert(not m_cu_sets.empty());
    }
    // private:
    port_vector_t m_in, m_out;
    uint_vector_t m_cu_sets;
  };

  class collector_unit_t {
   public:
    // constructors
    collector_unit_t() {
      m_free = true;
      m_warp = NULL;
      m_output_register = NULL;
      m_src_op = new op_t[MAX_REG_OPERANDS * 2];
      m_not_ready.reset();
      m_warp_id = -1;
      m_num_banks = 0;
      m_bank_warp_shift = 0;
    }
    // accessors
    bool ready() const;
    const op_t *get_operands() const { return m_src_op; }
    void dump(FILE *fp, const shader_core_ctx *shader) const;

    unsigned get_warp_id() const { return m_warp_id; }
    unsigned get_active_count() const { return m_warp->active_count(); }
    const active_mask_t &get_active_mask() const {
      return m_warp->get_active_mask();
    }
    unsigned get_sp_op() const { return m_warp->sp_op; }
    unsigned get_id() const { return m_cuid; }  // returns CU hw id

    // modifiers
    void init(unsigned n, unsigned num_banks, unsigned log2_warp_size,
              const core_config *config, opndcoll_rfu_t *rfu,
              bool m_sub_core_model, unsigned num_banks_per_sched);
    bool allocate(register_set *pipeline_reg, register_set *output_reg);

    void collect_operand(unsigned op) { m_not_ready.reset(op); }
    unsigned get_num_operands() const { return m_warp->get_num_operands(); }
    unsigned get_num_regs() const { return m_warp->get_num_regs(); }
    void dispatch();
    bool is_free() { return m_free; }

   private:
    bool m_free;
    unsigned m_cuid;  // collector unit hw id
    unsigned m_warp_id;
    warp_inst_t *m_warp;
    register_set
        *m_output_register;  // pipeline register to issue to when ready
    op_t *m_src_op;
    std::bitset<MAX_REG_OPERANDS * 2> m_not_ready;
    unsigned m_num_banks;
    unsigned m_bank_warp_shift;
    opndcoll_rfu_t *m_rfu;

    unsigned m_num_banks_per_sched;
    bool m_sub_core_model;
  };

  class dispatch_unit_t {
   public:
    dispatch_unit_t(std::vector<collector_unit_t> *cus) {
      m_last_cu = 0;
      m_collector_units = cus;
      m_num_collectors = (*cus).size();
      m_next_cu = 0;
    }

    collector_unit_t *find_ready() {
      for (unsigned n = 0; n < m_num_collectors; n++) {
        unsigned c = (m_last_cu + n + 1) % m_num_collectors;
        if ((*m_collector_units)[c].ready()) {
          m_last_cu = c;
          return &((*m_collector_units)[c]);
        }
      }
      return NULL;
    }

   private:
    unsigned m_num_collectors;
    std::vector<collector_unit_t> *m_collector_units;
    unsigned m_last_cu;  // dispatch ready cu's rr
    unsigned m_next_cu;  // for initialization
  };

  // opndcoll_rfu_t data members
  bool m_initialized;

  unsigned m_num_collector_sets;
  // unsigned m_num_collectors;
  unsigned m_num_banks;
  unsigned m_bank_warp_shift;
  unsigned m_warp_size;
  std::vector<collector_unit_t *> m_cu;
  arbiter_t m_arbiter;

  unsigned m_num_banks_per_sched;
  unsigned m_num_warp_sceds;
  bool sub_core_model;

  // unsigned m_num_ports;
  // std::vector<warp_inst_t**> m_input;
  // std::vector<warp_inst_t**> m_output;
  // std::vector<unsigned> m_num_collector_units;
  // warp_inst_t **m_alu_port;

  std::vector<input_port_t> m_in_ports;
  typedef std::map<unsigned /* collector set */,
                   std::vector<collector_unit_t> /*collector sets*/>
      cu_sets_t;
  cu_sets_t m_cus;
  std::vector<dispatch_unit_t> m_dispatch_units;

  // typedef std::map<warp_inst_t**/*port*/,dispatch_unit_t> port_to_du_t;
  // port_to_du_t                     m_dispatch_units;
  // std::map<warp_inst_t**,std::list<collector_unit_t*> > m_free_cu;
  shader_core_ctx *m_shader;
};

class barrier_set_t {
 public:
  barrier_set_t(shader_core_ctx *shader, unsigned max_warps_per_core,
                unsigned max_cta_per_core, unsigned max_barriers_per_cta,
                unsigned warp_size);

  // during cta allocation
  void allocate_barrier(unsigned cta_id, warp_set_t warps);

  // during cta deallocation
  void deallocate_barrier(unsigned cta_id);

  typedef std::map<unsigned, warp_set_t> cta_to_warp_t;
  typedef std::map<unsigned, warp_set_t>
      bar_id_to_warp_t; /*set of warps reached a specific barrier id*/

  // individual warp hits barrier
  void warp_reaches_barrier(unsigned cta_id, unsigned warp_id,
                            warp_inst_t *inst);
  void warp_reaches_barrier(unsigned cta_id, unsigned warp_id);

  // warp reaches exit
  void warp_exit(unsigned warp_id);

  // assertions
  bool warp_waiting_at_barrier(unsigned warp_id) const;

  unsigned warps_count_at_barrier(int cta_id) {
    warp_set_t t = m_cta_to_warps[cta_id] & m_warp_at_barrier;
    return t.count();
  }

  // debug
  void dump();

 private:
  unsigned m_max_cta_per_core;
  unsigned m_max_warps_per_core;
  unsigned m_max_barriers_per_cta;
  unsigned m_warp_size;
  cta_to_warp_t m_cta_to_warps;
  bar_id_to_warp_t m_bar_id_to_warps;
  warp_set_t m_warp_active;
  warp_set_t m_warp_at_barrier;
  shader_core_ctx *m_shader;
};

struct insn_latency_info {
  unsigned pc;
  unsigned long latency;
};

struct ifetch_buffer_t {
  ifetch_buffer_t() { m_valid = false; }

  ifetch_buffer_t(address_type pc, unsigned nbytes, unsigned warp_id,
                  unsigned dynamic_warp_id) {
    m_valid = true;
    m_pc = pc;
    m_nbytes = nbytes;
    m_warp_id = warp_id;
    m_dynamic_warp_id = dynamic_warp_id;
  }

  bool m_valid;
  address_type m_pc;
  unsigned m_nbytes;
  unsigned m_warp_id;
  unsigned m_dynamic_warp_id;
};

class shader_core_config;

class simd_function_unit {
 public:
  simd_function_unit(const shader_core_config *config);
  ~simd_function_unit() { delete m_dispatch_reg; }

  // modifiers
  virtual void issue(register_set &source_reg) {
    source_reg.move_out_to(m_dispatch_reg);
    occupied.set(m_dispatch_reg->latency);
  }
  virtual void cycle() = 0;
  virtual void active_lanes_in_pipeline() = 0;
  virtual unsigned active_warps() { return 0; }

  // accessors
  virtual unsigned clock_multiplier() const { return 1; }
  virtual bool can_issue(const warp_inst_t &inst) const {
    return m_dispatch_reg->empty() && !occupied.test(inst.latency);
  }
  virtual bool stallable() const = 0;
  virtual void print(FILE *fp) const {
    fprintf(fp, "%s dispatch= ", m_name.c_str());
    m_dispatch_reg->print(fp);
  }
  const char *get_name() { return m_name.c_str(); }

 protected:
  std::string m_name;
  const shader_core_config *m_config;
  warp_inst_t *m_dispatch_reg;
  static const unsigned MAX_ALU_LATENCY = 512;
  std::bitset<MAX_ALU_LATENCY> occupied;
};

class pipelined_simd_unit : public simd_function_unit {
 public:
  pipelined_simd_unit(register_set *result_port,
                      const shader_core_config *config, unsigned max_latency,
                      shader_core_ctx *core);

  // modifiers
  virtual void cycle();
  virtual void issue(register_set &source_reg);
  virtual unsigned get_active_lanes_in_pipeline();

  virtual void active_lanes_in_pipeline() = 0;
  /*
      virtual void issue( register_set& source_reg )
      {
          //move_warp(m_dispatch_reg,source_reg);
          //source_reg.move_out_to(m_dispatch_reg);
          simd_function_unit::issue(source_reg);
      }
  */
  // accessors
  virtual bool stallable() const { return false; }
  virtual bool can_issue(const warp_inst_t &inst) const {
    return simd_function_unit::can_issue(inst);
  }
  virtual void print(FILE *fp) const {
    simd_function_unit::print(fp);
    for (int s = m_pipeline_depth - 1; s >= 0; s--) {
      if (!m_pipeline_reg[s]->empty()) {
        fprintf(fp, "      %s[%2d] ", m_name.c_str(), s);
        m_pipeline_reg[s]->print(fp);
      }
    }
  }

 protected:
  unsigned m_pipeline_depth;
  warp_inst_t **m_pipeline_reg;
  register_set *m_result_port;
  class shader_core_ctx *m_core;

  unsigned active_insts_in_pipeline;
};

class sfu : public pipelined_simd_unit {
 public:
  sfu(register_set *result_port, const shader_core_config *config,
      shader_core_ctx *core);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case SFU_OP:
        break;
      case ALU_SFU_OP:
        break;
      case DP_OP:
        break;  // for compute <= 29 (i..e Fermi and GT200)
      default:
        return false;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
};

class dp_unit : public pipelined_simd_unit {
 public:
  dp_unit(register_set *result_port, const shader_core_config *config,
          shader_core_ctx *core);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case DP_OP:
        break;
      default:
        return false;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
};

class tensor_core : public pipelined_simd_unit {
 public:
  tensor_core(register_set *result_port, const shader_core_config *config,
              shader_core_ctx *core);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case TENSOR_CORE_OP:
        break;
      default:
        return false;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
};

class int_unit : public pipelined_simd_unit {
 public:
  int_unit(register_set *result_port, const shader_core_config *config,
           shader_core_ctx *core);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case SFU_OP:
        return false;
      case LOAD_OP:
        return false;
      case TENSOR_CORE_LOAD_OP:
        return false;
      case RT_CORE_OP:
        return false;
      case STORE_OP:
        return false;
      case TENSOR_CORE_STORE_OP:
        return false;
      case MEMORY_BARRIER_OP:
        return false;
      case SP_OP:
        return false;
      case DP_OP:
        return false;
      default:
        break;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
};

class sp_unit : public pipelined_simd_unit {
 public:
  sp_unit(register_set *result_port, const shader_core_config *config,
          shader_core_ctx *core);
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case SFU_OP:
        return false;
      case LOAD_OP:
        return false;
      case TENSOR_CORE_LOAD_OP:
        return false;
      case RT_CORE_OP:
        return false;
      case STORE_OP:
        return false;
      case TENSOR_CORE_STORE_OP:
        return false;
      case MEMORY_BARRIER_OP:
        return false;
      case DP_OP:
        return false;
      default:
        break;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);
};

class specialized_unit : public pipelined_simd_unit {
 public:
  specialized_unit(register_set *result_port, const shader_core_config *config,
                   shader_core_ctx *core, unsigned supported_op,
                   char *unit_name, unsigned latency);
  virtual bool can_issue(const warp_inst_t &inst) const {
    if (inst.op != m_supported_op) {
      return false;
    }
    return pipelined_simd_unit::can_issue(inst);
  }
  virtual void active_lanes_in_pipeline();
  virtual void issue(register_set &source_reg);

 private:
  unsigned m_supported_op;
};

// One SM-side continuation-control execution unit. It uses the ordinary
// scheduler/operand-collector ingress but owns a distinct, shared 32B/cycle
// control-store port rather than consuming RT traversal execution capacity.
class continuation_cf_unit : public simd_function_unit {
 public:
  continuation_cf_unit(register_set *result_port,
                       const shader_core_config *config,
                       shader_core_ctx *core);
  virtual bool can_issue(const warp_inst_t &inst) const;
  virtual void issue(register_set &source_reg);
  virtual void cycle();
  virtual void active_lanes_in_pipeline();
  virtual bool stallable() const { return true; }

 private:
  register_set *m_result_port;
  shader_core_ctx *m_core;
  rtcore::continuation::CfControlPort m_control_port;
};

class simt_core_cluster;
class shader_memory_interface;
class shader_core_mem_fetch_allocator;
class cache_t;

struct rtcore_adapter_completion_claim_snapshot {
  rtcore_adapter_completion_claim_snapshot()
      : found(false),
        metadata_match(false),
        lanes_complete(false),
        accepted(false),
        active_mask(0),
        completed_lane_mask(0),
        static_inst_uid(0),
        max_node_visits(0),
        max_primitive_tests(0),
        provider_backend_input_claim_annotation_valid(false),
        provider_backend_input_claim_observed_lane_mask(0),
        provider_backend_input_claim_all_completed_lanes_observed(false),
        provider_backend_input_claim_aggregate_mismatch(false),
        provider_payload_consumption_enabled(false),
        backend_input_snapshot_required(false),
        has_provider_payload_backend_input_snapshot(false),
        provider_payload_backend_input_snapshot_valid(false),
        provider_payload_backend_input_snapshot_accepted(false),
        has_provider_materialized_traversal_input_snapshot(false),
        provider_materialized_traversal_input_snapshot_valid(false),
        provider_materialized_traversal_input_snapshot_source("unavailable"),
        provider_materialized_traversal_input_actual_abi_snapshot_admitted(
            false),
        provider_materialized_traversal_input_decoded_value_record_valid(
            false),
        provider_materialized_traversal_input_decoded_value_record_source(
            "unavailable"),
        provider_materialized_traversal_input_decoded_value_record_consumed(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason(
            "unavailable"),
        provider_backend_input_claim_authority_pre_call_guard_required(false),
        provider_backend_input_claim_authority_pre_call_guard_ready(false),
        reject_reason("missing_record") {}

  bool found;
  bool metadata_match;
  bool lanes_complete;
  bool accepted;
  unsigned active_mask;
  unsigned completed_lane_mask;
  unsigned static_inst_uid;
  unsigned max_node_visits;
  unsigned max_primitive_tests;
  bool provider_backend_input_claim_annotation_valid;
  unsigned provider_backend_input_claim_observed_lane_mask;
  bool provider_backend_input_claim_all_completed_lanes_observed;
  bool provider_backend_input_claim_aggregate_mismatch;
  bool provider_payload_consumption_enabled;
  bool backend_input_snapshot_required;
  bool has_provider_payload_backend_input_snapshot;
  bool provider_payload_backend_input_snapshot_valid;
  bool provider_payload_backend_input_snapshot_accepted;
  bool has_provider_materialized_traversal_input_snapshot;
  bool provider_materialized_traversal_input_snapshot_valid;
  const char *provider_materialized_traversal_input_snapshot_source;
  bool provider_materialized_traversal_input_actual_abi_snapshot_admitted;
  bool provider_materialized_traversal_input_decoded_value_record_valid;
  const char *provider_materialized_traversal_input_decoded_value_record_source;
  bool provider_materialized_traversal_input_decoded_value_record_consumed;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed;
  const char
      *provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason;
  bool provider_backend_input_claim_authority_pre_call_guard_required;
  bool provider_backend_input_claim_authority_pre_call_guard_ready;
  const char *reject_reason;
};

struct rtcore_scheduler_credit_ledger_readiness_snapshot {
  rtcore_scheduler_credit_ledger_readiness_snapshot()
      : hook_enabled(false),
        ready(true),
        owner_hw_sid(0),
        warp_id(0),
        static_inst_pc(0),
        issued_active_mask(0),
        readiness_reason("noop_ready") {}

  bool hook_enabled;
  bool ready;
  unsigned owner_hw_sid;
  unsigned warp_id;
  unsigned long long static_inst_pc;
  unsigned issued_active_mask;
  const char *readiness_reason;
};

enum rtcore_scheduler_credit_ledger_reservation_state {
  RTCORE_SCHEDULER_CREDIT_LEDGER_RESERVATION_EMPTY,
  RTCORE_SCHEDULER_CREDIT_LEDGER_RESERVATION_RESERVED_PRE_ISSUE,
  RTCORE_SCHEDULER_CREDIT_LEDGER_RESERVATION_CANCELLED_FAIL_CLOSED,
  RTCORE_SCHEDULER_CREDIT_LEDGER_RESERVATION_DUPLICATE_OR_STALE_REJECTED
};

struct rtcore_scheduler_credit_ledger_reservation_snapshot {
  rtcore_scheduler_credit_ledger_reservation_snapshot()
      : enabled(false),
        state(RTCORE_SCHEDULER_CREDIT_LEDGER_RESERVATION_EMPTY),
        ready(true),
        capacity_mutated(false),
        owner_hw_sid(0),
        warp_id(0),
        static_inst_pc(0),
        issued_active_mask(0),
        state_name("empty"),
        transition_reason("reservation_skeleton_default_off") {}

  bool enabled;
  rtcore_scheduler_credit_ledger_reservation_state state;
  bool ready;
  bool capacity_mutated;
  unsigned owner_hw_sid;
  unsigned warp_id;
  unsigned long long static_inst_pc;
  unsigned issued_active_mask;
  const char *state_name;
  const char *transition_reason;
};

struct rtcore_scheduler_credit_ledger_shadow_table_snapshot {
  rtcore_scheduler_credit_ledger_shadow_table_snapshot()
      : table_enabled(false),
        lookup_attempted(false),
        entry_found(false),
        insert_attempted(false),
        would_insert(false),
        live_count_attempted(false),
        accounting_attempted(false),
        would_account_capacity(false),
        would_reserve_owner_tuple(false),
        owner_tuple_reserved(false),
        capacity_mutated(false),
        owner_hw_sid(0),
        warp_uid(0),
        warp_id(0),
        static_inst_pc(0),
        issued_active_mask(0),
        table_entries_observed(0),
        live_entries_observed(0),
        capacity_limit(0),
        capacity_available(true),
        lookup_result("shadow_table_skeleton_default_off"),
        insert_result("shadow_table_insert_skeleton_default_off"),
        live_count_result("shadow_table_live_count_skeleton_default_off"),
        accounting_result("shadow_table_accounting_skeleton_default_off"),
        transition_reason("shadow_table_skeleton_default_off") {}

  bool table_enabled;
  bool lookup_attempted;
  bool entry_found;
  bool insert_attempted;
  bool would_insert;
  bool live_count_attempted;
  bool accounting_attempted;
  bool would_account_capacity;
  bool would_reserve_owner_tuple;
  bool owner_tuple_reserved;
  bool capacity_mutated;
  unsigned owner_hw_sid;
  unsigned warp_uid;
  unsigned warp_id;
  unsigned long long static_inst_pc;
  unsigned issued_active_mask;
  unsigned table_entries_observed;
  unsigned live_entries_observed;
  unsigned capacity_limit;
  bool capacity_available;
  const char *lookup_result;
  const char *insert_result;
  const char *live_count_result;
  const char *accounting_result;
  const char *transition_reason;
};

struct rtcore_resident_warp_demand_snapshot {
  rtcore_resident_warp_demand_snapshot()
      : live_rt_unit_warps(0),
        dispatch_pending_warps(0),
        rt_core_out_pending_warps(0),
        resident_live_warps(0),
        resident_rt_warp_capacity(0),
        resident_live_plus_demand_warps(0),
        zero_capacity_fail_closed(false),
        capacity_available(true) {}

  unsigned live_rt_unit_warps;
  unsigned dispatch_pending_warps;
  unsigned rt_core_out_pending_warps;
  unsigned resident_live_warps;
  unsigned resident_rt_warp_capacity;
  unsigned resident_live_plus_demand_warps;
  bool zero_capacity_fail_closed;
  bool capacity_available;
};

struct rtcore_resident_gate_materialized_input_provenance_snapshot {
  rtcore_resident_gate_materialized_input_provenance_snapshot()
      : available(false),
        has_provider_materialized_traversal_input_snapshot(false),
        provider_materialized_traversal_input_snapshot_valid(false),
        provider_materialized_traversal_input_snapshot_source("unavailable"),
        provider_materialized_traversal_input_actual_abi_snapshot_admitted(
            false),
        provider_materialized_traversal_input_decoded_value_record_valid(
            false),
        provider_materialized_traversal_input_decoded_value_record_source(
            "unavailable"),
        provider_materialized_traversal_input_decoded_value_record_consumed(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason(
            "unavailable") {}

  bool available;
  bool has_provider_materialized_traversal_input_snapshot;
  bool provider_materialized_traversal_input_snapshot_valid;
  const char *provider_materialized_traversal_input_snapshot_source;
  bool provider_materialized_traversal_input_actual_abi_snapshot_admitted;
  bool provider_materialized_traversal_input_decoded_value_record_valid;
  const char *provider_materialized_traversal_input_decoded_value_record_source;
  bool provider_materialized_traversal_input_decoded_value_record_consumed;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed;
  const char
      *provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason;
};

struct rtcore_warp_completion_entry_gate_materialized_input_provenance_snapshot {
  rtcore_warp_completion_entry_gate_materialized_input_provenance_snapshot()
      : available(false),
        has_provider_materialized_traversal_input_snapshot(false),
        provider_materialized_traversal_input_snapshot_valid(false),
        provider_materialized_traversal_input_snapshot_source("unavailable"),
        provider_materialized_traversal_input_actual_abi_snapshot_admitted(
            false),
        provider_materialized_traversal_input_decoded_value_record_valid(
            false),
        provider_materialized_traversal_input_decoded_value_record_source(
            "unavailable"),
        provider_materialized_traversal_input_decoded_value_record_consumed(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed(
            false),
        provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason(
            "unavailable") {}

  bool available;
  bool has_provider_materialized_traversal_input_snapshot;
  bool provider_materialized_traversal_input_snapshot_valid;
  const char *provider_materialized_traversal_input_snapshot_source;
  bool provider_materialized_traversal_input_actual_abi_snapshot_admitted;
  bool provider_materialized_traversal_input_decoded_value_record_valid;
  const char *provider_materialized_traversal_input_decoded_value_record_source;
  bool provider_materialized_traversal_input_decoded_value_record_consumed;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted;
  bool
      provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed;
  const char
      *provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason;
};

struct rtcore_replay_warp_completion_entry_snapshot;

enum rtcore_shared_l1d_request_client {
  RTCORE_SHARED_L1D_REQUEST_CLIENT_LSU = 0,
  RTCORE_SHARED_L1D_REQUEST_CLIENT_RT = 1,
};

class rt_unit : public pipelined_simd_unit {
    public:
        rt_unit(mem_fetch_interface *icnt,
                shader_core_mem_fetch_allocator *mf_allocator,
                shader_core_ctx *core,
                opndcoll_rfu_t *operand_collector,
                Scoreboard *scoreboard, 
                const shader_core_config *config,
                shader_core_stats *stats,
                unsigned sid, unsigned tpc);
                
        virtual bool can_issue(const warp_inst_t &inst) const;
        virtual void active_lanes_in_pipeline();
        virtual void issue(register_set &source_reg);
        virtual void cycle();
        void print(FILE *fout) const;
        virtual bool stallable() const { return true; }
        
        void fill(mem_fetch *mf);
        // void flush();
        // void invalidate();
        void writeback();
        
        void get_L0C_sub_stats(struct cache_sub_stats &css) const;

        unsigned active_warps();
        unsigned common_l1d_request_demand() const;
        rtcore_resident_warp_demand_snapshot
        rtcore_make_resident_warp_demand_snapshot(
            unsigned rt_core_out_pending_warps) const;
        bool rtcore_resident_warp_capacity_available(
            const warp_inst_t &inst, unsigned warp_id,
            unsigned owner_hw_sid, unsigned long long static_inst_pc,
            const rtcore_resident_warp_demand_snapshot &snapshot,
            const rtcore_resident_gate_materialized_input_provenance_snapshot
                &materialized_input_provenance) const;
        bool rtcore_warp_completion_entry_reserve_issue_slot(
            const warp_inst_t &inst, unsigned warp_id,
            unsigned owner_hw_sid, unsigned long long static_inst_pc,
            unsigned issued_active_mask,
            const rtcore_warp_completion_entry_gate_materialized_input_provenance_snapshot
                &materialized_input_provenance) const;
        
    protected:
      void process_memory_response(mem_fetch* mf, warp_inst_t &pipe_reg);
      mem_fetch* process_memory_stores();
      mem_fetch* process_memory_chunks(warp_inst_t &inst);
      mem_fetch* process_memory_access_queue(warp_inst_t &inst);
      void schedule_next_warp(warp_inst_t &inst);
      void memory_cycle(warp_inst_t &inst);
      enum rtcore_warp_completion_entry_action {
        RTCORE_WARP_COMPLETION_ENTRY_ACTION_CAPACITY_CHECK,
        RTCORE_WARP_COMPLETION_ENTRY_ACTION_RESERVE,
        RTCORE_WARP_COMPLETION_ENTRY_ACTION_ENQUEUE,
        RTCORE_WARP_COMPLETION_ENTRY_ACTION_RETIRE
      };
      enum rtcore_synthetic_release_action {
        RTCORE_SYNTHETIC_RELEASE_ACTION_RELEASE
      };
      struct rtcore_warp_completion_entry_state_snapshot {
        rtcore_warp_completion_entry_state_snapshot()
            : action(RTCORE_WARP_COMPLETION_ENTRY_ACTION_CAPACITY_CHECK),
              submit(false),
              capacity_enabled(false),
              capacity_available(true),
              capacity(0),
              inflight(0),
              reserved(0),
              live_plus_reserved(0),
              has_reservation(false),
              owner_hw_sid(0),
              warp_uid(0),
              warp_id(0),
              static_inst_pc(0),
              issued_active_mask(0) {}

        rtcore_warp_completion_entry_action action;
        bool submit;
        bool capacity_enabled;
        bool capacity_available;
        unsigned capacity;
        unsigned inflight;
        unsigned reserved;
        unsigned live_plus_reserved;
        bool has_reservation;
        unsigned owner_hw_sid;
        unsigned warp_uid;
        unsigned warp_id;
        unsigned long long static_inst_pc;
        unsigned issued_active_mask;
      };
      struct rtcore_synthetic_completion_event {
        unsigned warp_uid;
        unsigned warp_id;
        rt_core_subop_t rt_subop;
        unsigned issued_active_mask;
        bool adapter_completion_ready;
        bool adapter_completion_claimed;
        bool adapter_completion_issue_mask_match;
        bool adapter_completion_issued_lanes_complete;
        unsigned adapter_active_mask;
        unsigned adapter_completed_lane_mask;
        unsigned adapter_static_inst_uid;
        unsigned adapter_max_node_visits;
        unsigned adapter_max_primitive_tests;
        bool has_provider_materialized_traversal_input_snapshot;
        bool provider_materialized_traversal_input_snapshot_valid;
        const char *provider_materialized_traversal_input_snapshot_source;
        bool provider_materialized_traversal_input_actual_abi_snapshot_admitted;
        bool provider_materialized_traversal_input_decoded_value_record_valid;
        const char
            *provider_materialized_traversal_input_decoded_value_record_source;
        bool provider_materialized_traversal_input_decoded_value_record_consumed;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed;
        const char
            *provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason;
        bool provider_backend_input_authority_pre_call_guard_required;
        bool provider_backend_input_authority_pre_call_guard_ready;
	        unsigned long long enqueue_cycle;
	        unsigned long long ready_cycle;
	        unsigned completion_latency;
	        bool waiting_rtcore_pending;
	        bool scoreboard_blocked_logged;
	        bool scoreboard_packet_acquired;
	        unsigned long long waiting_rtcore_enqueue_cycle;
	        unsigned long long scoreboard_wakeup_cycle;
	        bool shader_continuation_loop_decision_logged;
	        unsigned shader_continuation_next_active_mask;
	        unsigned shader_continuation_final_like_mask;
	        unsigned shader_continuation_missing_resume_handoff_mask;
	        unsigned shader_continuation_handoff_consume_mask;
	        unsigned shader_continuation_resume_handoff_publish_mask;
	        unsigned long long shader_continuation_decision_cycle;
	        bool detached_task;
	        uint8_t detached_boundary_slot;
	        uint8_t detached_admission_header;
	      };
      struct rtcore_retire_transaction {
        rtcore_retire_transaction()
            : owner_hw_sid(0), warp_uid(0), warp_id(0), active_mask(0),
              resident_generation(0), bound_lane_mask(0),
              pending_release_mask(0), already_released_lane_mask(0),
              retired_lane_mask(0),
              release_budget(32), resident_occupancy_at_begin(0),
              resident_occupancy_before_commit(0),
              resident_occupancy_after_commit(0), enqueue_cycle(0),
              last_lane_release_cycle(0), commit_ready_cycle(0),
              lifecycle_commit_cycle(0), lifecycle_committed(false),
              ack_ready(false) {}

        unsigned owner_hw_sid;
        unsigned warp_uid;
        unsigned warp_id;
        unsigned active_mask;
        unsigned resident_generation;
        unsigned bound_lane_mask;
        unsigned pending_release_mask;
        unsigned already_released_lane_mask;
        unsigned retired_lane_mask;
        unsigned release_budget;
        unsigned resident_occupancy_at_begin;
        unsigned resident_occupancy_before_commit;
        unsigned resident_occupancy_after_commit;
        unsigned long long enqueue_cycle;
        unsigned long long last_lane_release_cycle;
        unsigned long long commit_ready_cycle;
        unsigned long long lifecycle_commit_cycle;
        bool lifecycle_committed;
        bool ack_ready;
      };
      struct rtcore_replay_release_identity_join_snapshot {
        rtcore_replay_release_identity_join_snapshot()
            : enabled(false),
              identity_valid(false),
              progressed(false),
              memory_progressed(false),
              ready_progressed(false),
              identity_has_warp_metadata(false),
              owner_sid_match(false),
              lane_in_range(false),
              identity_warp_uid_match(false),
              identity_warp_id_match(false),
              issued_lane_active(false),
              completion_event_found(false),
              joined(false),
              warp_completion_entry_enabled(false),
              warp_completion_entry_found(false),
              warp_completion_all_active_lanes_complete(false),
              warp_completion_scoreboard_handoff_ready(false),
              warp_completion_scoreboard_handoff_delivered(false),
              warp_completion_scoreboard_handoff_cycle(0),
              owner_hw_sid(0),
              cycle(0),
              identity_owner_hw_sid(0),
              identity_thread_uid(0),
              identity_lane_id(0),
              identity_warp_uid(0),
              identity_warp_id(0),
              identity_active_mask(0),
              identity_static_inst_uid(0),
              joined_warp_uid(0),
              joined_warp_id(0),
              joined_static_inst_pc(0),
              joined_issued_active_mask(0),
              warp_completion_active_mask(0),
              warp_completion_admitted_lane_mask(0),
              warp_completion_completed_lane_mask(0),
              warp_completion_completed_lane_count(0) {}

        bool enabled;
        bool identity_valid;
        bool progressed;
        bool memory_progressed;
        bool ready_progressed;
        bool identity_has_warp_metadata;
        bool owner_sid_match;
        bool lane_in_range;
        bool identity_warp_uid_match;
        bool identity_warp_id_match;
        bool issued_lane_active;
        bool completion_event_found;
        bool joined;
        bool warp_completion_entry_enabled;
        bool warp_completion_entry_found;
        bool warp_completion_all_active_lanes_complete;
        bool warp_completion_scoreboard_handoff_ready;
        bool warp_completion_scoreboard_handoff_delivered;
        unsigned long long warp_completion_scoreboard_handoff_cycle;
        unsigned owner_hw_sid;
        unsigned long long cycle;
        unsigned identity_owner_hw_sid;
        unsigned identity_thread_uid;
        unsigned identity_lane_id;
        unsigned identity_warp_uid;
        unsigned identity_warp_id;
        unsigned identity_active_mask;
        unsigned identity_static_inst_uid;
        unsigned joined_warp_uid;
        unsigned joined_warp_id;
        unsigned long long joined_static_inst_pc;
        unsigned joined_issued_active_mask;
        unsigned warp_completion_active_mask;
        unsigned warp_completion_admitted_lane_mask;
        unsigned warp_completion_completed_lane_mask;
        unsigned warp_completion_completed_lane_count;
      };
      struct rtcore_synthetic_release_snapshot {
        rtcore_synthetic_release_snapshot()
            : action(RTCORE_SYNTHETIC_RELEASE_ACTION_RELEASE),
              submit(false),
              warp_uid(0),
              warp_id(0),
              owner_hw_sid(0),
              static_inst_pc(0),
              issued_active_mask(0),
              adapter_active_mask(0),
              adapter_completed_lane_mask(0),
              adapter_max_node_visits(0),
              adapter_max_primitive_tests(0),
              has_provider_materialized_traversal_input_snapshot(false),
              provider_materialized_traversal_input_snapshot_valid(false),
              provider_materialized_traversal_input_snapshot_source(
                  "unavailable"),
              provider_materialized_traversal_input_actual_abi_snapshot_admitted(
                  false),
              provider_materialized_traversal_input_decoded_value_record_valid(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source(
                  "unavailable"),
              provider_materialized_traversal_input_decoded_value_record_consumed(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason(
                  "unavailable"),
              provider_backend_input_authority_pre_call_guard_required(false),
              provider_backend_input_authority_pre_call_guard_ready(false),
              enqueue_cycle(0),
              ready_cycle(0),
              current_cycle(0) {}

        rtcore_synthetic_release_action action;
        bool submit;
        unsigned warp_uid;
        unsigned warp_id;
        unsigned owner_hw_sid;
        unsigned long long static_inst_pc;
        unsigned issued_active_mask;
        unsigned adapter_active_mask;
        unsigned adapter_completed_lane_mask;
        unsigned adapter_max_node_visits;
        unsigned adapter_max_primitive_tests;
        bool has_provider_materialized_traversal_input_snapshot;
        bool provider_materialized_traversal_input_snapshot_valid;
        const char *provider_materialized_traversal_input_snapshot_source;
        bool provider_materialized_traversal_input_actual_abi_snapshot_admitted;
        bool provider_materialized_traversal_input_decoded_value_record_valid;
        const char
            *provider_materialized_traversal_input_decoded_value_record_source;
        bool provider_materialized_traversal_input_decoded_value_record_consumed;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed;
        const char
            *provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason;
        bool provider_backend_input_authority_pre_call_guard_required;
        bool provider_backend_input_authority_pre_call_guard_ready;
        unsigned long long enqueue_cycle;
        unsigned long long ready_cycle;
        unsigned long long current_cycle;
      };
      struct rtcore_shadow_table_release_snapshot {
        rtcore_shadow_table_release_snapshot()
            : enabled(false),
              submit(false),
              release_attempted(false),
              entry_found(false),
              would_release_owner_tuple(false),
              owner_tuple_released(false),
              would_reclaim_capacity(false),
              capacity_reclaimed(false),
              capacity_mutated(false),
              reusable_slot_published(false),
              owner_hw_sid(0),
              warp_uid(0),
              warp_id(0),
              static_inst_pc(0),
              issued_active_mask(0),
              has_provider_materialized_traversal_input_snapshot(false),
              provider_materialized_traversal_input_snapshot_valid(false),
              provider_materialized_traversal_input_snapshot_source(
                  "unavailable"),
              provider_materialized_traversal_input_actual_abi_snapshot_admitted(
                  false),
              provider_materialized_traversal_input_decoded_value_record_valid(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source(
                  "unavailable"),
              provider_materialized_traversal_input_decoded_value_record_consumed(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason(
                  "unavailable"),
              provider_backend_input_authority_pre_call_guard_required(false),
              provider_backend_input_authority_pre_call_guard_ready(false),
              release_result("shadow_table_release_skeleton_default_off"),
              transition_reason("shadow_table_release_skeleton_default_off") {}

        bool enabled;
        bool submit;
        bool release_attempted;
        bool entry_found;
        bool would_release_owner_tuple;
        bool owner_tuple_released;
        bool would_reclaim_capacity;
        bool capacity_reclaimed;
        bool capacity_mutated;
        bool reusable_slot_published;
        unsigned owner_hw_sid;
        unsigned warp_uid;
        unsigned warp_id;
        unsigned long long static_inst_pc;
        unsigned issued_active_mask;
        bool has_provider_materialized_traversal_input_snapshot;
        bool provider_materialized_traversal_input_snapshot_valid;
        const char *provider_materialized_traversal_input_snapshot_source;
        bool provider_materialized_traversal_input_actual_abi_snapshot_admitted;
        bool provider_materialized_traversal_input_decoded_value_record_valid;
        const char
            *provider_materialized_traversal_input_decoded_value_record_source;
        bool provider_materialized_traversal_input_decoded_value_record_consumed;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed;
        const char
            *provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason;
        bool provider_backend_input_authority_pre_call_guard_required;
        bool provider_backend_input_authority_pre_call_guard_ready;
        const char *release_result;
        const char *transition_reason;
      };
      struct rtcore_adapter_readiness_snapshot {
        rtcore_adapter_readiness_snapshot()
            : claim_accepted(false),
              issue_mask_match(false),
              issued_lanes_complete(false),
              adapter_ready(false),
              adapter_active_mask(0),
              adapter_completed_lane_mask(0),
              adapter_static_inst_uid(0),
              adapter_max_node_visits(0),
              adapter_max_primitive_tests(0),
              has_provider_materialized_traversal_input_snapshot(false),
              provider_materialized_traversal_input_snapshot_valid(false),
              provider_materialized_traversal_input_snapshot_source(
                  "unavailable"),
              provider_materialized_traversal_input_actual_abi_snapshot_admitted(
                  false),
              provider_materialized_traversal_input_decoded_value_record_valid(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source(
                  "unavailable"),
              provider_materialized_traversal_input_decoded_value_record_consumed(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed(
                  false),
              provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason(
                  "unavailable"),
              provider_backend_input_authority_pre_call_guard_required(false),
              provider_backend_input_authority_pre_call_guard_ready(false) {}

        bool claim_accepted;
        bool issue_mask_match;
        bool issued_lanes_complete;
        bool adapter_ready;
        unsigned adapter_active_mask;
        unsigned adapter_completed_lane_mask;
        unsigned adapter_static_inst_uid;
        unsigned adapter_max_node_visits;
        unsigned adapter_max_primitive_tests;
        bool has_provider_materialized_traversal_input_snapshot;
        bool provider_materialized_traversal_input_snapshot_valid;
        const char *provider_materialized_traversal_input_snapshot_source;
        bool provider_materialized_traversal_input_actual_abi_snapshot_admitted;
        bool provider_materialized_traversal_input_decoded_value_record_valid;
        const char
            *provider_materialized_traversal_input_decoded_value_record_source;
        bool provider_materialized_traversal_input_decoded_value_record_consumed;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_valid;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_admitted;
        bool
            provider_materialized_traversal_input_decoded_value_record_source_snapshot_consumed;
        const char
            *provider_materialized_traversal_input_decoded_value_record_source_snapshot_block_reason;
        bool provider_backend_input_authority_pre_call_guard_required;
        bool provider_backend_input_authority_pre_call_guard_ready;
      };
      struct rtcore_completion_timing_snapshot {
        rtcore_completion_timing_snapshot()
            : stats_mode(false),
              fixed_latency(0),
              node_cost(0),
              primitive_cost(0),
              adapter_max_node_visits(0),
              adapter_max_primitive_tests(0),
              active_lane_count(0),
              traversal_stack_entries_per_active_lane_demand(0),
              traversal_stack_entries_per_warp_demand(0),
              completion_latency(0),
              enqueue_cycle(0),
              ready_cycle(0) {}

        bool stats_mode;
        unsigned fixed_latency;
        unsigned node_cost;
        unsigned primitive_cost;
        unsigned adapter_max_node_visits;
        unsigned adapter_max_primitive_tests;
        unsigned active_lane_count;
        unsigned traversal_stack_entries_per_active_lane_demand;
        unsigned traversal_stack_entries_per_warp_demand;
        unsigned completion_latency;
        unsigned long long enqueue_cycle;
        unsigned long long ready_cycle;
      };
      struct rtcore_hardware_model_boundary_snapshot {
        rtcore_hardware_model_boundary_snapshot()
            : snapshot_source("unavailable"),
              traversal_component_source("unavailable"),
              intersection_component_source("unavailable"),
              memory_cache_component_source("unavailable"),
              stack_component_source("unavailable"),
              completion_component_source("unavailable"),
              backpressure_component_source("unavailable"),
              warp_completion_entry_state_source("unavailable"),
              custom_abi_input_authority_admitted(false),
              uses_reused_traversal_backend(true),
              claims_new_hardware_bvh_engine(false),
              warp_completion_entry_capacity_enabled(false),
              warp_completion_entry_capacity_available(true),
              warp_completion_entry_backpressure_observed(false),
              adapter_max_node_visits(0),
              adapter_max_primitive_tests(0),
              traversal_stack_entries_per_warp_demand(0),
              warp_completion_entry_capacity(0),
              warp_completion_entry_inflight(0),
              warp_completion_entry_reserved(0),
              warp_completion_entry_live_plus_reserved(0),
              completion_latency(0) {}

        const char *snapshot_source;
        const char *traversal_component_source;
        const char *intersection_component_source;
        const char *memory_cache_component_source;
        const char *stack_component_source;
        const char *completion_component_source;
        const char *backpressure_component_source;
        const char *warp_completion_entry_state_source;
        bool custom_abi_input_authority_admitted;
        bool uses_reused_traversal_backend;
        bool claims_new_hardware_bvh_engine;
        bool warp_completion_entry_capacity_enabled;
        bool warp_completion_entry_capacity_available;
        bool warp_completion_entry_backpressure_observed;
        unsigned adapter_max_node_visits;
        unsigned adapter_max_primitive_tests;
        unsigned traversal_stack_entries_per_warp_demand;
        unsigned warp_completion_entry_capacity;
        unsigned warp_completion_entry_inflight;
        unsigned warp_completion_entry_reserved;
        unsigned warp_completion_entry_live_plus_reserved;
        unsigned completion_latency;
      };
      unsigned rtcore_synthetic_completion_latency() const;
      unsigned rtcore_warp_completion_entry_capacity() const;
      unsigned rtcore_warp_completion_entry_inflight() const;
      rtcore_warp_completion_entry_state_snapshot
      rtcore_make_warp_completion_entry_state_snapshot(
          const warp_inst_t &inst,
          rtcore_warp_completion_entry_action action) const;
      void rtcore_apply_warp_completion_entry_state_snapshot(
          const rtcore_warp_completion_entry_state_snapshot &snapshot);
      void rtcore_record_warp_completion_entry_enqueue(const warp_inst_t &inst);
      void rtcore_record_warp_completion_entry_retire(const warp_inst_t &inst);
      bool rtcore_warp_completion_entry_has_capacity(const warp_inst_t &inst) const;
      static const char *rtcore_shadow_table_release_skeleton_env_name() {
        return "VULKAN_SIM_RTCORE_SCHEDULER_CREDIT_LEDGER_SHADOW_TABLE_RELEASE_SKELETON";
      }
      bool rtcore_shadow_table_release_enabled() const;
      bool rtcore_existing_backend_latency_resource_binding_enabled() const;
      bool rtcore_stats_completion_latency_enabled() const;
      unsigned rtcore_stats_latency_base() const;
      unsigned rtcore_stats_node_cost() const;
      unsigned rtcore_stats_primitive_cost() const;
      unsigned rtcore_effective_completion_latency(
          const rtcore_synthetic_completion_event &event) const;
      rtcore_adapter_readiness_snapshot rtcore_make_adapter_readiness_snapshot(
          const rtcore_adapter_completion_claim_snapshot &claim_snapshot,
          unsigned issued_active_mask) const;
      void rtcore_apply_adapter_readiness_snapshot(
          rtcore_synthetic_completion_event *event,
          const rtcore_adapter_readiness_snapshot &snapshot) const;
      rtcore_completion_timing_snapshot rtcore_make_completion_timing_snapshot(
          const rtcore_synthetic_completion_event &event) const;
      void rtcore_apply_completion_timing_snapshot(
          rtcore_synthetic_completion_event *event,
          const rtcore_completion_timing_snapshot &snapshot) const;
      rtcore_hardware_model_boundary_snapshot
      rtcore_make_hardware_model_boundary_snapshot(
          const rtcore_synthetic_completion_event &event,
          const rtcore_completion_timing_snapshot &timing_snapshot) const;
      void rtcore_log_hardware_model_boundary_snapshot(
          const rtcore_hardware_model_boundary_snapshot &snapshot) const;
      rtcore_synthetic_release_snapshot rtcore_make_synthetic_release_snapshot(
          const warp_inst_t &inst,
          const rtcore_synthetic_completion_event &event,
          unsigned long long current_cycle) const;
	      rtcore_replay_release_identity_join_snapshot
	      rtcore_make_replay_release_identity_join_snapshot(
	          bool identity_valid, bool progressed, bool memory_progressed,
	          bool ready_progressed, unsigned identity_owner_hw_sid,
	          unsigned identity_thread_uid, unsigned identity_lane_id,
	          bool identity_has_warp_metadata, unsigned identity_warp_uid,
	          unsigned identity_warp_id, unsigned identity_active_mask,
	          unsigned identity_static_inst_uid,
	          unsigned long long cycle, warp_inst_t &inst) const;
	      void rtcore_record_submit_pending_ownership(
	          const warp_inst_t &inst,
	          const rtcore_synthetic_completion_event &event,
	          unsigned long long current_cycle) const;
	      void rtcore_record_completion_ready_but_scoreboard_blocked(
	          const warp_inst_t &inst, rtcore_synthetic_completion_event *event,
	          unsigned packet_schema_version, unsigned completion_valid_mask,
	          unsigned terminal_lane_mask, unsigned continuation_lane_mask,
	          unsigned long long current_cycle);
	      void rtcore_record_resident_warp_wakeup(
	          const warp_inst_t &inst, rtcore_synthetic_completion_event *event,
	          unsigned packet_schema_version, unsigned completion_valid_mask,
	          unsigned terminal_lane_mask, unsigned continuation_lane_mask,
	          unsigned long long current_cycle) const;
	      void rtcore_materialize_scoreboard_v_result(
	          const warp_inst_t &inst,
	          const rtcore_replay_warp_completion_entry_snapshot
	              &candidate_completion,
	          unsigned long long current_cycle) const;
	      void rtcore_record_shader_continuation_loop_decision(
	          const warp_inst_t &inst, rtcore_synthetic_completion_event *event,
	          unsigned packet_schema_version, unsigned completion_valid_mask,
	          unsigned terminal_lane_mask, unsigned continuation_lane_mask,
	          unsigned unsupported_reason_mask,
	          unsigned handoff_resume_group_valid_mask,
	          unsigned reason_oracle_anyhit_mask,
	          unsigned reason_oracle_intersection_mask,
	          unsigned reason_synthetic_split_mask,
	          unsigned target_selector_ready_mask,
	          unsigned target_selector_missing_dispatch_mask,
	          unsigned target_selector_missing_hit_mask,
	          unsigned target_selector_fallback_reason_mask,
	          unsigned target_selector_cohort_count,
	          unsigned raw_fact_ray_sbt_inputs_ready_mask,
	          unsigned raw_fact_geometry_primitive_ready_mask,
	          unsigned raw_fact_instance_sbt_contribution_ready_mask,
	          unsigned raw_fact_hit_record_selector_formula_ready_mask,
	          unsigned raw_fact_hit_record_selector_formula_cohort_count,
	          unsigned sbt_address_ready_mask,
	          unsigned sbt_address_missing_mask,
	          unsigned sbt_address_cohort_count,
	          unsigned long long current_cycle) const;
	      void rtcore_apply_synthetic_release_snapshot(
	          const rtcore_synthetic_release_snapshot &snapshot) const;
      rtcore_shadow_table_release_snapshot
      rtcore_make_shadow_table_release_snapshot(
          const rtcore_synthetic_release_snapshot &release_snapshot) const;
      void rtcore_apply_shadow_table_release_snapshot(
          const rtcore_shadow_table_release_snapshot &snapshot) const;
      bool claim_adapter_completion_for_issue(
          rtcore_synthetic_completion_event *event);
      void enqueue_synthetic_completion(const warp_inst_t &inst,
                                        unsigned long long current_cycle);
      bool synthetic_completion_ready(const warp_inst_t &inst,
                                      unsigned long long current_cycle);
      void retire_synthetic_completion(const warp_inst_t &inst);
      void enqueue_retire_transaction(const warp_inst_t &inst,
                                      unsigned long long current_cycle);
      void service_retire_transaction(unsigned long long current_cycle);
      bool retire_ack_ready(const warp_inst_t &inst) const;
                          
      virtual void process_cache_access(
            baseline_cache *cache, warp_inst_t &inst, mem_fetch *mf);
            
      mem_access_t create_mem_access(new_addr_type addr);
      
      const memory_config *m_memory_config;
      class mem_fetch_interface *m_icnt;
      shader_core_mem_fetch_allocator *m_mf_allocator;
      class shader_core_ctx *m_core;
      
      unsigned m_sid;
      unsigned m_tpc;
      bool mem_chunk;
      
      shader_core_stats *m_stats;

      ray_coherence_engine *m_ray_coherence_engine;
      
      // FILE * m_cache_reuse_log_file;
      
      read_only_cache *m_L0_complet;
      read_only_cache *m_L0_tri;
      l1_cache *L1D;

      opndcoll_rfu_t *m_operand_collector;
      Scoreboard *m_scoreboard;

      std::deque<std::pair<unsigned, new_addr_type> > mem_store_q;
      
      std::deque<new_addr_type> mem_access_q;
      unsigned mem_access_q_warp_uid;
      new_addr_type mem_access_q_base_addr;
      int mem_access_q_type;
      
      std::map<unsigned /*warp_id*/,
           std::map<unsigned /*regnum*/, unsigned /*count*/>>
           m_pending_writes;
      std::list<mem_fetch *> m_response_fifo;
      enum mem_stage_stall_type m_mem_rc;
      
      // {warp id, warp instruction}
      std::map<unsigned, warp_inst_t> m_current_warps;
      std::map<unsigned, rtcore_synthetic_completion_event>
          m_synthetic_warp_completion_entries;
      std::map<unsigned, rtcore_retire_transaction> m_retire_transactions;
      unsigned n_warps;

      unsigned cacheline_count;
};

class ldst_unit : public pipelined_simd_unit {
 public:
  ldst_unit(mem_fetch_interface *icnt,
            shader_core_mem_fetch_allocator *mf_allocator,
            shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
            Scoreboard *scoreboard, const shader_core_config *config,
            const memory_config *mem_config, class shader_core_stats *stats,
            unsigned sid, unsigned tpc);

  // modifiers
  virtual void issue(register_set &inst);
  virtual void cycle();

  void fill(mem_fetch *mf);
  void flush();
  void invalidate();
  void writeback();

  // accessors
  virtual unsigned clock_multiplier() const;
  
  l1_cache * get_l1d() { return m_L1D; }
  
  virtual bool can_issue(const warp_inst_t &inst) const {
    switch (inst.op) {
      case LOAD_OP:
        break;
      case TENSOR_CORE_LOAD_OP:
        break;
      case STORE_OP:
        break;
      case TENSOR_CORE_STORE_OP:
        break;
      case MEMORY_BARRIER_OP:
        break;
      default:
        return false;
    }
    return m_dispatch_reg->empty();
  }

  void release_virtual_entries(warp_inst_t &inst);
  virtual void active_lanes_in_pipeline();
  virtual bool stallable() const { return true; }
  bool response_buffer_full() const;
  void print(FILE *fout) const;
  void print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                         unsigned &dl1_misses);
  void get_cache_stats(unsigned &read_accesses, unsigned &write_accesses,
                       unsigned &read_misses, unsigned &write_misses,
                       unsigned cache_type);
  void get_cache_stats(cache_stats &cs);

  void get_L1D_sub_stats(struct cache_sub_stats &css) const;
  void get_L1C_sub_stats(struct cache_sub_stats &css) const;
  void get_L1T_sub_stats(struct cache_sub_stats &css) const;
  unsigned common_l1d_request_demand() const;
  unsigned common_l1d_continuation_frame_demand(unsigned phase) const;
  uint32_t rtcore_ordinary_shared_bank_mask() const;

  bool shared_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                    mem_stage_access_type &fail_type);
  bool constant_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                      mem_stage_access_type &fail_type);
  bool texture_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                     mem_stage_access_type &fail_type);
  bool memory_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail,
                    mem_stage_access_type &fail_type);

 protected:
  ldst_unit(mem_fetch_interface *icnt,
            shader_core_mem_fetch_allocator *mf_allocator,
            shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
            Scoreboard *scoreboard, const shader_core_config *config,
            const memory_config *mem_config, shader_core_stats *stats,
            unsigned sid, unsigned tpc, l1_cache *new_l1d_cache);
  void init(mem_fetch_interface *icnt,
            shader_core_mem_fetch_allocator *mf_allocator,
            shader_core_ctx *core, opndcoll_rfu_t *operand_collector,
            Scoreboard *scoreboard, const shader_core_config *config,
            const memory_config *mem_config, shader_core_stats *stats,
            unsigned sid, unsigned tpc);
                              
 protected:

  virtual mem_stage_stall_type process_cache_access(
      cache_t *cache, new_addr_type address, warp_inst_t &inst,
      std::list<cache_event> &events, mem_fetch *mf,
      enum cache_request_status status);
  mem_stage_stall_type process_memory_access_queue(cache_t *cache,
                                                   warp_inst_t &inst);
  mem_stage_stall_type process_memory_access_queue_l1cache(l1_cache *cache,
                                                           warp_inst_t &inst);

  const memory_config *m_memory_config;
  class mem_fetch_interface *m_icnt;
  shader_core_mem_fetch_allocator *m_mf_allocator;
  class shader_core_ctx *m_core;
  unsigned m_sid;
  unsigned m_tpc;

  tex_cache *m_L1T;        // texture cache
  read_only_cache *m_L1C;  // constant cache
  l1_cache *m_L1D;         // data cache
  std::map<unsigned /*warp_id*/,
           std::map<unsigned /*regnum*/, unsigned /*count*/>>
      m_pending_writes;
  std::list<mem_fetch *> m_response_fifo;
  opndcoll_rfu_t *m_operand_collector;
  Scoreboard *m_scoreboard;

  mem_fetch *m_next_global;
  warp_inst_t m_next_wb;
  unsigned m_writeback_arb;  // round-robin arbiter for writeback contention
                             // between L1T, L1C, shared
  unsigned m_num_writeback_clients;

  enum mem_stage_stall_type m_mem_rc;

  shader_core_stats *m_stats;

  // for debugging
  unsigned long long m_last_inst_gpu_sim_cycle;
  unsigned long long m_last_inst_gpu_tot_sim_cycle;

  std::vector<std::deque<mem_fetch *>> l1_latency_queue;
  void L1_latency_queue_cycle();
};

enum pipeline_stage_name_t {
  ID_OC_SP = 0,
  ID_OC_DP,
  ID_OC_INT,
  ID_OC_SFU,
  ID_OC_MEM,
  OC_EX_SP,
  OC_EX_DP,
  OC_EX_INT,
  OC_EX_SFU,
  OC_EX_MEM,
  EX_WB,
  ID_OC_TENSOR_CORE,
  OC_EX_TENSOR_CORE,
  ID_OC_RT,
  OC_EX_RT,
  N_PIPELINE_STAGES
};

const char *const pipeline_stage_name_decode[] = {
    "ID_OC_SP",          "ID_OC_DP",         "ID_OC_INT", "ID_OC_SFU",
    "ID_OC_MEM",         "OC_EX_SP",         "OC_EX_DP",  "OC_EX_INT",
    "OC_EX_SFU",         "OC_EX_MEM",        "EX_WB",     "ID_OC_TENSOR_CORE",
    "OC_EX_TENSOR_CORE", "ID_OC_RT", "OC_EX_RT", "N_PIPELINE_STAGES"};

struct specialized_unit_params {
  unsigned latency;
  unsigned num_units;
  unsigned id_oc_spec_reg_width;
  unsigned oc_ex_spec_reg_width;
  char name[20];
  unsigned ID_OC_SPEC_ID;
  unsigned OC_EX_SPEC_ID;
};

class shader_core_config : public core_config {
 public:
  shader_core_config(gpgpu_context *ctx) : core_config(ctx) {
    pipeline_widths_string = NULL;
    gpgpu_ctx = ctx;
  }

  void init() {
    int ntok = sscanf(gpgpu_shader_core_pipeline_opt, "%d:%d",
                      &n_thread_per_shader, &warp_size);
    if (ntok != 2) {
      printf(
          "GPGPU-Sim uArch: error while parsing configuration string "
          "gpgpu_shader_core_pipeline_opt\n");
      abort();
    }

    char *toks = new char[100];
    char *tokd = toks;
    strcpy(toks, pipeline_widths_string);

    toks = strtok(toks, ",");

    /*	Removing the tensorcore pipeline while reading the config files if the
       tensor core is not available. If we won't remove it, old regression will
       be broken. So to support the legacy config files it's best to handle in
       this way.
     */
    int num_config_to_read = N_PIPELINE_STAGES - 2 * (!gpgpu_tensor_core_avail);

    for (int i = 0; i < num_config_to_read; i++) {
      assert(toks);
      ntok = sscanf(toks, "%d", &pipe_widths[i]);
      assert(ntok == 1);
      toks = strtok(NULL, ",");
    }

    delete[] tokd;

    if (n_thread_per_shader > MAX_THREAD_PER_SM) {
      printf(
          "GPGPU-Sim uArch: Error ** increase MAX_THREAD_PER_SM in "
          "abstract_hardware_model.h from %u to %u\n",
          MAX_THREAD_PER_SM, n_thread_per_shader);
      abort();
    }
    max_warps_per_shader = n_thread_per_shader / warp_size;
    assert(!(n_thread_per_shader % warp_size));
    if (!rtcore::simulator_profile::production_configuration_valid()) {
      fprintf(stderr,
              "GPGPU-Sim uArch: Error ** invalid required bundle for "
              "Simulator V0.5 production profile\n");
      abort();
    }
    if (max_warps_per_shader < rtcore::simulator_profile::kSmResidentWarps) {
      fprintf(stderr,
              "GPGPU-Sim uArch: Error ** Simulator V0.5 requires at "
              "least %u physical warps/SM (configured %u)\n",
              rtcore::simulator_profile::kSmResidentWarps,
              max_warps_per_shader);
      abort();
    }
    max_warps_per_shader = rtcore::simulator_profile::kSmResidentWarps;
    m_rt_max_warps =
        rtcore::simulator_profile::kSubmittedResidentHeaders;
    m_rt_ccs_rows_per_sm = rtcore::simulator_profile::kCcsRowsPerSm;
    if (m_rt_ccs_rows_per_sm == 0 ||
        m_rt_ccs_rows_per_sm > max_warps_per_shader) {
      fprintf(stderr,
              "GPGPU-Sim uArch: Error ** -gpgpu_rt_ccs_rows_per_sm must "
              "be in [1, %u] (got %u)\n",
              max_warps_per_shader, m_rt_ccs_rows_per_sm);
      abort();
    }

    set_pipeline_latency();

    m_L1I_config.init(m_L1I_config.m_config_string, FuncCachePreferNone);
    m_L1T_config.init(m_L1T_config.m_config_string, FuncCachePreferNone);
    m_L1C_config.init(m_L1C_config.m_config_string, FuncCachePreferNone);
    m_L0C_config.init(m_L0C_config.m_config_string, FuncCachePreferNone);
    m_L1D_config.init(m_L1D_config.m_config_string, FuncCachePreferNone);
    gpgpu_cache_texl1_linesize = m_L1T_config.get_line_sz();
    gpgpu_cache_constl1_linesize = m_L1C_config.get_line_sz();
    m_valid = true;

    m_specialized_unit_num = 0;
    // parse the specialized units
    for (unsigned i = 0; i < SPECIALIZED_UNIT_NUM; ++i) {
      unsigned enabled;
      specialized_unit_params sparam;
      sscanf(specialized_unit_string[i], "%u,%u,%u,%u,%u,%s", &enabled,
             &sparam.num_units, &sparam.latency, &sparam.id_oc_spec_reg_width,
             &sparam.oc_ex_spec_reg_width, sparam.name);

      if (enabled) {
        m_specialized_unit.push_back(sparam);
        strncpy(m_specialized_unit.back().name, sparam.name,
                sizeof(m_specialized_unit.back().name));
        m_specialized_unit_num += sparam.num_units;
      } else
        break;  // we only accept continuous specialized_units, i.e., 1,2,3,4
    }
    
    // Initialize RT unit latency delays
    sscanf(m_rt_intersection_latency_str, "%u,%u,%u,%u,%u,%u,%u", 
      &m_rt_intersection_latency[TransactionType::BVH_STRUCTURE],
      &m_rt_intersection_latency[TransactionType::BVH_INTERNAL_NODE],
      &m_rt_intersection_latency[TransactionType::BVH_INSTANCE_LEAF],
      &m_rt_intersection_latency[TransactionType::BVH_PRIMITIVE_LEAF_DESCRIPTOR],
      &m_rt_intersection_latency[TransactionType::BVH_QUAD_LEAF],
      &m_rt_intersection_latency[TransactionType::BVH_QUAD_LEAF_HIT],
      &m_rt_intersection_latency[TransactionType::BVH_PROCEDURAL_LEAF]);
    m_rt_intersection_latency[TransactionType::Intersection_Table_Load] = 1;
    
    sscanf(m_rt_coherence_engine_config_str, "%u,%u,%u,%c,%u,%u,%u,%f", 
      &m_rt_coherence_engine_config.max_cycles,
      &m_rt_coherence_engine_config.min_rays,
      &m_rt_coherence_engine_config.max_packets,
      &m_rt_coherence_engine_config.hash,
      &m_rt_coherence_engine_config.hash_francois_bits,
      &m_rt_coherence_engine_config.hash_grid_bits,
      &m_rt_coherence_engine_config.hash_sphere_bits,
      &m_rt_coherence_engine_config.hash_two_point_est_length_ratio);

    // Print options into output for readability:
    printf("GPGPU-Sim: Ray Coherence Engine Settings:\n");
    printf("\tEnabled: %s\n", m_rt_coherence_engine ? "Yes" : "No");
    printf("\tMax cycles: %d\n", m_rt_coherence_engine_config.max_cycles);
    printf("\tMax packets: %d\n", m_rt_coherence_engine_config.max_packets);
    printf("\tSorting hash: ");
    switch (m_rt_coherence_engine_config.hash) {
      case 'd': 
        printf("direction-only\n");
        printf("\tBits: %d\n", m_rt_coherence_engine_config.hash_sphere_bits);
        break;
      case 'f':
        printf("francois\n");
        printf("\tBits: %d\n", m_rt_coherence_engine_config.hash_francois_bits);
        break;
      case 'g':
        printf("grid-spherical\n");
        printf("\tBits: %d-%d\n", m_rt_coherence_engine_config.hash_grid_bits, m_rt_coherence_engine_config.hash_sphere_bits);
        break;
      case 't':
        printf("two-point\n");
        printf("\tBits: %d (%f)\n", m_rt_coherence_engine_config.hash_grid_bits, m_rt_coherence_engine_config.hash_two_point_est_length_ratio);
      default:
        printf("unknown\n");
    }
  }

  void reg_options(class OptionParser *opp);
  unsigned max_cta(const kernel_info_t &k) const;
  unsigned num_shader() const {
    return n_simt_clusters * n_simt_cores_per_cluster;
  }
  unsigned sid_to_cluster(unsigned sid) const {
    return sid / n_simt_cores_per_cluster;
  }
  unsigned sid_to_cid(unsigned sid) const {
    return sid % n_simt_cores_per_cluster;
  }
  unsigned cid_to_sid(unsigned cid, unsigned cluster_id) const {
    return cluster_id * n_simt_cores_per_cluster + cid;
  }
  void set_pipeline_latency();

  // backward pointer
  class gpgpu_context *gpgpu_ctx;
  // data
  char *gpgpu_shader_core_pipeline_opt;
  bool gpgpu_perfect_mem;
  bool gpgpu_clock_gated_reg_file;
  bool gpgpu_clock_gated_lanes;
  enum divergence_support_t model;
  enum splits_replacement_policy_t st_replacement;
  enum reconvergence_replacement_policy_t rec_replacement;
  unsigned rec_time_out;
  unsigned num_rec_entries;
  unsigned num_st_entries;
  unsigned n_thread_per_shader;
  unsigned n_regfile_gating_group;
  unsigned max_warps_per_shader;
  unsigned
      max_cta_per_core;  // Limit on number of concurrent CTAs in shader core
  unsigned max_barriers_per_cta;
  char *gpgpu_scheduler_string;
  unsigned gpgpu_shmem_per_block;
  unsigned gpgpu_registers_per_block;
  char *pipeline_widths_string;
  int pipe_widths[N_PIPELINE_STAGES];

  mutable cache_config m_L1I_config;
  mutable cache_config m_L1T_config;
  mutable cache_config m_L1C_config;
  mutable cache_config m_L0C_config;
  mutable l1d_cache_config m_L1D_config;

  bool gpgpu_dwf_reg_bankconflict;

  unsigned gpgpu_num_sched_per_core;
  int gpgpu_max_insn_issue_per_warp;
  bool gpgpu_dual_issue_diff_exec_units;

  // op collector
  bool enable_specialized_operand_collector;
  int gpgpu_operand_collector_num_units_sp;
  int gpgpu_operand_collector_num_units_dp;
  int gpgpu_operand_collector_num_units_sfu;
  int gpgpu_operand_collector_num_units_tensor_core;
  int gpgpu_operand_collector_num_units_mem;
  int gpgpu_operand_collector_num_units_gen;
  int gpgpu_operand_collector_num_units_int;

  unsigned int gpgpu_operand_collector_num_in_ports_sp;
  unsigned int gpgpu_operand_collector_num_in_ports_dp;
  unsigned int gpgpu_operand_collector_num_in_ports_sfu;
  unsigned int gpgpu_operand_collector_num_in_ports_tensor_core;
  unsigned int gpgpu_operand_collector_num_in_ports_mem;
  unsigned int gpgpu_operand_collector_num_in_ports_gen;
  unsigned int gpgpu_operand_collector_num_in_ports_int;

  unsigned int gpgpu_operand_collector_num_out_ports_sp;
  unsigned int gpgpu_operand_collector_num_out_ports_dp;
  unsigned int gpgpu_operand_collector_num_out_ports_sfu;
  unsigned int gpgpu_operand_collector_num_out_ports_tensor_core;
  unsigned int gpgpu_operand_collector_num_out_ports_mem;
  unsigned int gpgpu_operand_collector_num_out_ports_gen;
  unsigned int gpgpu_operand_collector_num_out_ports_int;

  int gpgpu_num_sp_units;
  int gpgpu_tensor_core_avail;
  int gpgpu_num_dp_units;
  int gpgpu_num_sfu_units;
  int gpgpu_num_tensor_core_units;
  int gpgpu_num_rt_core_units;
  int gpgpu_num_mem_units;
  int gpgpu_num_int_units;

  // Shader core resources
  unsigned gpgpu_shader_registers;
  int gpgpu_warpdistro_shader;
  int gpgpu_warp_issue_shader;
  unsigned gpgpu_num_reg_banks;
  bool gpgpu_reg_bank_use_warp_id;
  bool gpgpu_local_mem_map;
  bool gpgpu_ignore_resources_limitation;
  bool sub_core_model;

  unsigned max_sp_latency;
  unsigned max_int_latency;
  unsigned max_sfu_latency;
  unsigned max_dp_latency;
  unsigned max_tensor_core_latency;

  unsigned n_simt_cores_per_cluster;
  unsigned n_simt_clusters;
  unsigned n_simt_ejection_buffer_size;
  unsigned ldst_unit_response_queue_size;

  int simt_core_sim_order;

  unsigned smem_latency;

  unsigned mem2device(unsigned memid) const { return memid + n_simt_clusters; }

  // Jin: concurrent kernel on sm
  bool gpgpu_concurrent_kernel_sm;

  bool perfect_inst_const_cache;
  unsigned inst_fetch_throughput;
  unsigned reg_file_port_throughput;

  // specialized unit config strings
  char *specialized_unit_string[SPECIALIZED_UNIT_NUM];
  mutable std::vector<specialized_unit_params> m_specialized_unit;
  unsigned m_specialized_unit_num;
  
  unsigned m_rt_bandwidth;
  unsigned m_rt_max_warps;
  unsigned m_rt_ccs_rows_per_sm;
  unsigned m_rt_max_mshr_entries;
  bool m_rt_coalesce_warps;
  bool m_rt_use_l1d;
  bool m_rt_perfect_mem;
  bool m_rt_coherence_engine;
  char * m_rt_coherence_engine_config_str;
  ray_coherence_config m_rt_coherence_engine_config;
  bool bypassL0Complet;
  unsigned m_rt_intersection_table_type;
};

struct shader_core_stats_pod {
  void *
      shader_core_stats_pod_start[0];  // DO NOT MOVE FROM THE TOP - spaceless
                                       // pointer to the start of this structure
  unsigned long long *shader_cycles;
  unsigned *m_num_sim_insn;   // number of scalar thread instructions committed
                              // by this shader core
  unsigned *m_num_sim_winsn;  // number of warp instructions committed by this
                              // shader core
  unsigned *m_last_num_sim_insn;
  unsigned *m_last_num_sim_winsn;
  unsigned *
      m_num_decoded_insn;  // number of instructions decoded by this shader core
  float *m_pipeline_duty_cycle;
  unsigned *m_num_FPdecoded_insn;
  unsigned *m_num_INTdecoded_insn;
  unsigned *m_num_storequeued_insn;
  unsigned *m_num_loadqueued_insn;
  unsigned *m_num_ialu_acesses;
  unsigned *m_num_fp_acesses;
  unsigned *m_num_imul_acesses;
  unsigned *m_num_tex_inst;
  unsigned *m_num_fpmul_acesses;
  unsigned *m_num_idiv_acesses;
  unsigned *m_num_fpdiv_acesses;
  unsigned *m_num_sp_acesses;
  unsigned *m_num_sfu_acesses;
  unsigned *m_num_tensor_core_acesses;
  unsigned *m_num_trans_acesses;
  unsigned *m_num_mem_acesses;
  unsigned *m_num_sp_committed;
  unsigned *m_num_tlb_hits;
  unsigned *m_num_tlb_accesses;
  unsigned *m_num_sfu_committed;
  unsigned *m_num_tensor_core_committed;
  unsigned *m_num_mem_committed;
  unsigned *m_read_regfile_acesses;
  unsigned *m_write_regfile_acesses;
  unsigned *m_non_rf_operands;
  unsigned *m_num_imul24_acesses;
  unsigned *m_num_imul32_acesses;
  unsigned *m_active_sp_lanes;
  unsigned *m_active_sfu_lanes;
  unsigned *m_active_tensor_core_lanes;
  unsigned *m_active_fu_lanes;
  unsigned *m_active_fu_mem_lanes;
  unsigned *m_n_diverge;  // number of divergence occurring in this shader
  
  // AWARE aerialvision stats
  unsigned *aware_st_size;
  unsigned *aware_rt_size;

  unsigned *l1d_access;
  unsigned *l1d_miss;
  unsigned *l1d_res_fail;
  unsigned *l1d_hit_res;
  float *l1d_missrate;
  
  // Ray tracing aerialvision stats
  unsigned *rt_nwarps;
  unsigned *rt_nthreads;
  unsigned *rt_naccesses;
  unsigned *rt_nthreads_intersection;
  unsigned *rt_max_coalesce;
  unsigned *rt_mshr_size;
  unsigned rt_mshr_size_total;
  unsigned rt_mem_requests;
  
  unsigned gpgpu_n_local_load_insn;
  unsigned gpgpu_n_local_store_insn;
  unsigned gpgpu_n_global_load_insn;
  unsigned gpgpu_n_global_store_insn;
  unsigned gpgpu_n_shmem_insn;
  unsigned gpgpu_n_sstarr_insn;
  unsigned gpgpu_n_tex_insn;
  unsigned gpgpu_n_const_insn;
  unsigned gpgpu_n_param_insn;
  unsigned gpgpu_n_rt_insn;
  unsigned gpgpu_n_rt_access_insn;
  unsigned gpgpu_n_shmem_bkconflict;
  unsigned gpgpu_n_cache_bkconflict;
  int gpgpu_n_intrawarp_mshr_merge;
  unsigned gpgpu_n_cmem_portconflict;
  unsigned gpu_stall_shd_mem_breakdown[N_MEM_STAGE_ACCESS_TYPE][N_MEM_STAGE_STALL_TYPE];
  unsigned gpu_reg_bank_conflict_stalls;
  unsigned *shader_cycle_distro;
  unsigned *last_shader_cycle_distro;
  std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,std::map<unsigned/*# of entries*/,long long unsigned/*cycles*/> > >  st_size_distro;
  std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,std::map<unsigned/*# of entries*/,long long unsigned/*cycles*/> > >  rt_size_distro;

  std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,std::map<unsigned/*distance*/,long long unsigned/*cycles*/> > >  st_reuse_distro;
  std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,std::map<unsigned/*distance*/,unsigned/*# of updates*/> > >  st_reuse_updates_distro;

  std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,std::map<unsigned/*# of entries*/,long long unsigned/*cycles*/> > >  last_st_size_distro;
  std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,std::map<unsigned/*# of entries*/,long long unsigned/*cycles*/> > >  last_rt_size_distro;
  std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,unsigned/*last entry*/> > last_st_num_of_entries;
  std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,unsigned/*last entry*/> > last_rt_num_of_entries;

  unsigned *num_warps_issuable;
  unsigned gpgpu_n_stall_shd_mem;
  unsigned *single_issue_nums;
  unsigned *dual_issue_nums;

  unsigned ctas_completed;
  // memory access classification
  int gpgpu_n_mem_read_local;
  int gpgpu_n_mem_write_local;
  int gpgpu_n_mem_texture;
  int gpgpu_n_mem_const;
  int gpgpu_n_mem_read_global;
  int gpgpu_n_mem_write_global;
  int gpgpu_n_mem_read_inst;
  
  // Ray tracing memory access classification
  unsigned gpgpu_n_rt_mem[static_cast<int>(TransactionType::UNDEFINED)];
  
  // Other ray tracing stats
  unsigned long long rt_total_warp_latency;
  unsigned long long rt_total_thread_latency;
  double rt_total_simt_efficiency;
  double rt_total_warp_occupancy;
  unsigned rt_total_warps;
  unsigned long long *rt_total_cacheline_fetched;
  unsigned long long *rt_total_intersection_stages;
  unsigned long long *rt_total_cycles;
  unsigned long long rt_total_cycles_sum = 0;
  unsigned long long rt_writes;
  unsigned rt_max_store_q;
  unsigned *rt_mem_store_q_cycles;
  unsigned *rt_warp_dist;
  unsigned *empty_warp_dist;
  unsigned n_rt_warps;
  unsigned n_shd_warps;
  unsigned n_empty_warps;

  unsigned long long rt_latency_dist[warp_statuses][ray_statuses] = {};
  unsigned rt_latency_counter = 0;
  void add_rt_latency_dist(unsigned *update) {
    for (unsigned i=0; i<warp_statuses; i++) {
      for (unsigned j=0; j<ray_statuses; j++) {
        rt_latency_dist[i][j] += update[i*ray_statuses + j];
      }
    }
    rt_latency_counter++;
  }

  coherence_stats **rt_coherence_stats;

  int gpgpu_n_mem_l2_writeback;
  int gpgpu_n_mem_l1_write_allocate;
  int gpgpu_n_mem_l2_write_allocate;

  int gpgpu_n_mem_bru_st_fill;
  int gpgpu_n_mem_bru_st_spill;
  int gpgpu_n_mem_bru_rt_fill;
  int gpgpu_n_mem_bru_rt_spill;

  unsigned made_write_mfs;
  unsigned made_read_mfs;

  unsigned *gpgpu_n_shmem_bank_access;
  long *n_simt_to_mem;  // Interconnect power stats
  long *n_mem_to_simt;
};

class shader_core_stats : public shader_core_stats_pod {
 public:
  shader_core_stats(const shader_core_config *config) {
    m_config = config;
    shader_core_stats_pod *pod = reinterpret_cast<shader_core_stats_pod *>(
        this->shader_core_stats_pod_start);
    memset(pod, 0, sizeof(shader_core_stats_pod));
    shader_cycles = (unsigned long long *)calloc(config->num_shader(),
                                                 sizeof(unsigned long long));
    m_num_sim_insn = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_sim_winsn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_last_num_sim_winsn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_last_num_sim_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_pipeline_duty_cycle =
        (float *)calloc(config->num_shader(), sizeof(float));
    m_num_decoded_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_FPdecoded_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_storequeued_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_loadqueued_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_INTdecoded_insn =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_ialu_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_fp_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tex_inst = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_imul_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_imul24_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_imul32_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_fpmul_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_idiv_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_fpdiv_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_sp_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_sfu_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tensor_core_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_trans_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_mem_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_sp_committed =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tlb_hits = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tlb_accesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_sp_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_sfu_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_tensor_core_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_fu_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_active_fu_mem_lanes =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_sfu_committed =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_tensor_core_committed =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_num_mem_committed =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_read_regfile_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_write_regfile_acesses =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_non_rf_operands =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    m_n_diverge = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    
    rt_mem_store_q_cycles = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    rt_total_cycles = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    rt_total_cacheline_fetched = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    rt_total_intersection_stages = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    rt_nwarps = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    rt_nthreads = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    rt_naccesses = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    rt_max_coalesce = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    rt_mshr_size = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    rt_nthreads_intersection = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    rt_warp_dist = (unsigned *)calloc(11, sizeof(unsigned));
    empty_warp_dist = (unsigned *)calloc(11, sizeof(unsigned));

    aware_st_size = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    aware_rt_size = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));

    l1d_access = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    l1d_miss = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    l1d_res_fail = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    l1d_hit_res = (unsigned *)calloc(config->num_shader(), sizeof(unsigned));
    l1d_missrate = (float *)calloc(config->num_shader(), sizeof(float));

    rt_coherence_stats = (coherence_stats **)calloc(config->num_shader(), sizeof(coherence_stats *));
    for (unsigned i=0; i<config->num_shader(); i++) {
      rt_coherence_stats[i] = new coherence_stats();
    }
    
    shader_cycle_distro =
        (unsigned *)calloc(config->warp_size + 3, sizeof(unsigned));
    last_shader_cycle_distro =
        (unsigned *)calloc(m_config->warp_size + 3, sizeof(unsigned));
    single_issue_nums =
        (unsigned *)calloc(config->gpgpu_num_sched_per_core, sizeof(unsigned));
    dual_issue_nums =
        (unsigned *)calloc(config->gpgpu_num_sched_per_core, sizeof(unsigned));

    ctas_completed = 0;
    n_simt_to_mem = (long *)calloc(config->num_shader(), sizeof(long));
    n_mem_to_simt = (long *)calloc(config->num_shader(), sizeof(long));

    m_outgoing_traffic_stats = new traffic_breakdown("coretomem");
    m_incoming_traffic_stats = new traffic_breakdown("memtocore");

    gpgpu_n_shmem_bank_access =
        (unsigned *)calloc(config->num_shader(), sizeof(unsigned));

    m_shader_dynamic_warp_issue_distro.resize(config->num_shader());
    m_shader_warp_slot_issue_distro.resize(config->num_shader());

    last_st_num_of_entries.clear();
    last_rt_num_of_entries.clear();
    st_size_distro.clear();
    rt_size_distro.clear();
    last_st_size_distro.clear();
    last_rt_size_distro.clear();
    st_reuse_distro.clear();
    st_reuse_updates_distro.clear();
  }

  ~shader_core_stats() {
    delete m_outgoing_traffic_stats;
    delete m_incoming_traffic_stats;
    free(m_num_sim_insn);
    free(m_num_sim_winsn);
    free(m_n_diverge);
    free(shader_cycle_distro);
    free(last_shader_cycle_distro);
  }

  void new_grid() {}

  void event_warp_issued(unsigned s_id, unsigned warp_id, unsigned num_issued,
                         unsigned dynamic_warp_id);

  void visualizer_print(gzFile visualizer_file);

  void print(FILE *fout) const;
  void print_roofline(FILE *fout) const;

  const std::vector<std::vector<unsigned>> &get_dynamic_warp_issue() const {
    return m_shader_dynamic_warp_issue_distro;
  }

  const std::vector<std::vector<unsigned>> &get_warp_slot_issue() const {
    return m_shader_warp_slot_issue_distro;
  }

  double compue_distribution_avg(std::map<unsigned/*sid*/,std::map<unsigned/*wid*/,std::map<unsigned/*# of entries*/,long long unsigned/*cycles*/>>> & dist);
  void print_reuse_distribution_avg();

 private:
  const shader_core_config *m_config;

  traffic_breakdown *m_outgoing_traffic_stats;  // core to memory partitions
  traffic_breakdown *m_incoming_traffic_stats;  // memory partition to core

  // Counts the instructions issued for each dynamic warp.
  std::vector<std::vector<unsigned>> m_shader_dynamic_warp_issue_distro;
  std::vector<unsigned> m_last_shader_dynamic_warp_issue_distro;
  std::vector<std::vector<unsigned>> m_shader_warp_slot_issue_distro;
  std::vector<unsigned> m_last_shader_warp_slot_issue_distro;

  friend class power_stat_t;
  friend class shader_core_ctx;
  friend class ldst_unit;
  friend class simt_core_cluster;
  friend class scheduler_unit;
  friend class TwoLevelScheduler;
  friend class LooseRoundRobbinScheduler;
};

class memory_config;
class shader_core_mem_fetch_allocator : public mem_fetch_allocator {
 public:
  shader_core_mem_fetch_allocator(unsigned core_id, unsigned cluster_id,
                                  const memory_config *config) {
    m_core_id = core_id;
    m_cluster_id = cluster_id;
    m_memory_config = config;
  }
  mem_fetch *alloc(new_addr_type addr, mem_access_type type, unsigned size,
                   bool wr, unsigned long long cycle) const;
  mem_fetch *alloc(const warp_inst_t &inst, const mem_access_t &access,
                   unsigned long long cycle) const {
    warp_inst_t inst_copy = inst;
    mem_fetch *mf = new mem_fetch(
        access, &inst_copy,
        access.is_write() ? WRITE_PACKET_SIZE : READ_PACKET_SIZE,
        inst.warp_id(), m_core_id, m_cluster_id, m_memory_config, cycle);
    return mf;
  }

 private:
  unsigned m_core_id;
  unsigned m_cluster_id;
  const memory_config *m_memory_config;
};

class shader_core_ctx : public core_t {
 public:
  // creator:
  shader_core_ctx(class gpgpu_sim *gpu, class simt_core_cluster *cluster,
                  unsigned shader_id, unsigned tpc_id,
                  const shader_core_config *config,
                  const memory_config *mem_config, shader_core_stats *stats);

  // used by simt_core_cluster:
  // modifiers
  void cycle();
  void reinit(unsigned start_thread, unsigned end_thread,
              bool reset_not_completed);
  void issue_block2core(class kernel_info_t &kernel);

  void cache_flush();
  void cache_invalidate();
  void accept_fetch_response(mem_fetch *mf);
  void accept_ldst_unit_response(class mem_fetch *mf);
  void broadcast_barrier_reduction(unsigned cta_id, unsigned bar_id,
                                   warp_set_t warps);
  void set_kernel(kernel_info_t *k) {
    assert(k);
    m_kernel = k;
    //        k->inc_running();
    printf("GPGPU-Sim uArch: Shader %d bind to kernel %u \'%s\'\n", m_sid,
           m_kernel->get_uid(), m_kernel->name().c_str());
  }

  // accessors
  bool fetch_unit_response_buffer_full() const;
  bool ldst_unit_response_buffer_full() const;
  bool memory_cycle(warp_inst_t &inst, mem_stage_stall_type &rc_fail, mem_stage_access_type &fail_type);
  unsigned get_not_completed() const { return m_not_completed; }
  bool continuation_has_live_task() const;
  unsigned continuation_detached_rt_inflight_count() const;
  unsigned get_n_active_cta() const { return m_n_active_cta; }
  unsigned isactive() const {
    if (m_n_active_cta > 0)
      return 1;
    else
      return 0;
  }
  kernel_info_t *get_kernel() { return m_kernel; }
  unsigned get_sid() const { return m_sid; }
  unsigned get_tpc() const { return m_tpc; }
  bool rtcore_launch_shader_continuation_cohort(
      unsigned warp_id, unsigned dispatch_lane_mask,
      unsigned cohort_lane_mask,
      function_info *target_func, unsigned long long handoff_window_base,
      const unsigned long long context_lane_ptrs[32],
      unsigned default_hit_result, bool requires_handoff_return,
      unsigned *return_pc,
      unsigned *return_rpc);
  bool rtcore_prepare_warp_phased_final_rendezvous(
      unsigned warp_id, unsigned call_mask, unsigned last_round_mask);
  bool rtcore_defer_partial_shader_return(
      unsigned warp_id, unsigned return_pc, unsigned returned_lane_mask,
      unsigned live_call_lane_mask);
  bool rtcore_reconverge_shader_return(
      unsigned warp_id, unsigned return_pc, unsigned cohort_lane_mask,
      bool *merged_paths);
  bool rtcore_warp_scoreboard_pending(unsigned warp_id) const;
  bool rtcore_retire_waiting_at_execute_input() const {
    return m_pipeline_reg[OC_EX_RT].count_ready_rt_subop(
               RT_CORE_SUBOP_RETIRE_CONTEXT) != 0;
  }

  // used by functional simulation:
  // modifiers
  virtual void warp_exit(unsigned warp_id);
  virtual void execute_continuation_cf(const ptx_instruction *pI,
                                       warp_inst_t &inst);
  bool service_continuation_cf(warp_inst_t &inst,
                               rtcore::continuation::CfControlPort *port,
                               unsigned long long cycle);
  bool continuation_cf_helper_active(unsigned warp_id) const;
  address_type continuation_cf_helper_pc(unsigned warp_id) const;
  const active_mask_t &continuation_cf_helper_mask(unsigned warp_id) const;
  void advance_continuation_cf_helper(unsigned warp_id,
                                      const warp_inst_t &inst);
  bool continuation_cf_begin_save_ready(unsigned warp_id) const;
  bool continuation_cf_issue_ready(unsigned warp_id) const;
  bool continuation_take_completed_callable_detach(unsigned warp_id);
  bool continuation_prepare_dispatch(kernel_info_t &kernel);
  bool continuation_root_slot_available(const kernel_info_t &kernel) const;
  unsigned continuation_bind_root_task(kernel_info_t &kernel,
                                       unsigned warp_id,
                                       unsigned logical_task,
                                       uint32_t member_mask,
                                       uint64_t context_base,
                                       uint64_t stack_base);
  bool continuation_accept_detached_trace(const warp_inst_t &inst,
                                          unsigned *boundary_slot,
                                          unsigned *admission_header);
  bool continuation_accept_detached_callable(const warp_inst_t &inst);
  bool continuation_accept_detached_return(const warp_inst_t &inst);
  function_info *continuation_current_function(unsigned warp_id,
                                               uint32_t active_mask) const;
  void continuation_retire_detached_submit(warp_inst_t &inst);
  bool continuation_old_segment_unbind_ready(unsigned warp_id);
  void continuation_service_detached_resources();
  void continuation_mark_detached_rt_backend_complete(
      warp_inst_t &inst,
      const rtcore_replay_warp_completion_entry_snapshot &completion);
  bool continuation_publish_detached_rt_return(const warp_inst_t &inst);
  bool continuation_warp_is_detached(unsigned warp_id) const;
  bool continuation_timing_identity_for_warp(
      unsigned warp_id, unsigned *boundary_slot) const;
  // Bit 0 denotes a continuation-frame save helper and bit 1 a restore
  // helper. One warp can only report one bit; different warps may overlap.
  unsigned continuation_frame_io_phase_for_warp(unsigned warp_id) const;
  // Services the finite READY->STARTING->SM handoff protocol and, when a
  // physical warp segment can be admitted, creates that segment without
  // consuming another logical CTA from the kernel launch grid.
  bool continuation_issue_ready_segment();
  bool continuation_detached_active() const {
    return m_continuation_handoff_table.active_rows() != 0 ||
           m_continuation_handoff_table.pending_reads() != 0 ||
           m_continuation_dispatch_table.active_rows() != 0 ||
           m_continuation_dispatch_table.pending_reads() != 0 ||
           m_continuation_admission.active_headers() != 0 ||
           m_continuation_admission.active_requests() != 0 ||
           m_continuation_private_store.pending_reads() != 0 ||
           m_continuation_recovery_protection.scanning();
  }
  void continuation_sample_detached_pmu();
  void print_continuation_detached_pmu(FILE *fout) const;

  // accessors
  virtual bool warp_waiting_at_barrier(unsigned warp_id) const;
  void get_pdom_stack_top_info(unsigned tid, unsigned *pc, unsigned *rpc) const;
  float get_current_occupancy(unsigned long long &active,
                              unsigned long long &total) const;

  // used by pipeline timing model components:
  // modifiers
  void mem_instruction_stats(const warp_inst_t &inst);
  void rt_mem_instruction_stats(const warp_inst_t &inst);
  void decrement_atomic_count(unsigned wid, unsigned n);
  void inc_store_req(unsigned warp_id) { m_warp[warp_id]->inc_store_req(); }
  void dec_inst_in_pipeline(unsigned warp_id) {
    m_warp[warp_id]->dec_inst_in_pipeline();
  }  // also used in writeback()
  void store_ack(class mem_fetch *mf);
  bool warp_waiting_at_mem_barrier(unsigned warp_id);
  void set_max_cta(const kernel_info_t &kernel);
  void warp_inst_complete(const warp_inst_t &inst);

  void warp_reaches_barrier(unsigned cta_id, unsigned warp_id);
  unsigned warp_count_at_barrier(unsigned cta_id);
  void release_splits_barrier(unsigned warp_id);
  int get_cta_id(unsigned warp_id);
  
  // accessors
  std::list<unsigned> get_regs_written(const inst_t &fvt) const;
  const shader_core_config *get_config() const { return m_config; }
  void print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                         unsigned &dl1_misses);

  void get_cache_stats(cache_stats &cs);
  void get_L1I_sub_stats(struct cache_sub_stats &css) const;
  void get_L1D_sub_stats(struct cache_sub_stats &css) const;
  void get_L1C_sub_stats(struct cache_sub_stats &css) const;
  void get_L1T_sub_stats(struct cache_sub_stats &css) const;
  void get_L0C_sub_stats(struct cache_sub_stats &css) const;
  l1_cache * get_l1d() { return m_ldst_unit->get_l1d(); }
  void prepare_rtcore_shared_l1d_request_arbiter(
      unsigned long long current_cycle);
  bool consume_rtcore_shared_l1d_request_grant(
      enum rtcore_shared_l1d_request_client client,
      unsigned continuation_frame_phase = 0);
  void record_rtcore_shared_l1d_cache_access(
      enum rtcore_shared_l1d_request_client client);
  
  void get_icnt_power_stats(long &n_simt_to_mem, long &n_mem_to_simt) const;

  // debug:
  void display_simt_state(FILE *fout, int mask) const;
  void display_pipeline(FILE *fout, int print_mem, int mask3bit) const;
  void display_rt_pipeline(FILE *fout, int mask) const;
  void check_time_out();

  void incload_stat() { m_stats->m_num_loadqueued_insn[m_sid]++; }
  void incstore_stat() { m_stats->m_num_storequeued_insn[m_sid]++; }
  void incialu_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_ialu_acesses[m_sid] =
          m_stats->m_num_ialu_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_ialu_acesses[m_sid] =
          m_stats->m_num_ialu_acesses[m_sid] + active_count * latency;
    }
  }
  void inctex_stat(unsigned active_count, double latency) {
    m_stats->m_num_tex_inst[m_sid] =
        m_stats->m_num_tex_inst[m_sid] + active_count * latency;
  }
  void incimul_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_imul_acesses[m_sid] =
          m_stats->m_num_imul_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_imul_acesses[m_sid] =
          m_stats->m_num_imul_acesses[m_sid] + active_count * latency;
    }
  }
  void incimul24_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_imul24_acesses[m_sid] =
          m_stats->m_num_imul24_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_imul24_acesses[m_sid] =
          m_stats->m_num_imul24_acesses[m_sid] + active_count * latency;
    }
  }
  void incimul32_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_imul32_acesses[m_sid] =
          m_stats->m_num_imul32_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_imul32_acesses[m_sid] =
          m_stats->m_num_imul32_acesses[m_sid] + active_count * latency;
    }
    // printf("Int_Mul -- Active_count: %d\n",active_count);
  }
  void incidiv_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_idiv_acesses[m_sid] =
          m_stats->m_num_idiv_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_idiv_acesses[m_sid] =
          m_stats->m_num_idiv_acesses[m_sid] + active_count * latency;
    }
  }
  void incfpalu_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_fp_acesses[m_sid] =
          m_stats->m_num_fp_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_fp_acesses[m_sid] =
          m_stats->m_num_fp_acesses[m_sid] + active_count * latency;
    }
  }
  void incfpmul_stat(unsigned active_count, double latency) {
    // printf("FP MUL stat increament\n");
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_fpmul_acesses[m_sid] =
          m_stats->m_num_fpmul_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_fpmul_acesses[m_sid] =
          m_stats->m_num_fpmul_acesses[m_sid] + active_count * latency;
    }
  }
  void incfpdiv_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_fpdiv_acesses[m_sid] =
          m_stats->m_num_fpdiv_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_fpdiv_acesses[m_sid] =
          m_stats->m_num_fpdiv_acesses[m_sid] + active_count * latency;
    }
  }
  void inctrans_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_trans_acesses[m_sid] =
          m_stats->m_num_trans_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_sfu(active_count, latency);
    } else {
      m_stats->m_num_trans_acesses[m_sid] =
          m_stats->m_num_trans_acesses[m_sid] + active_count * latency;
    }
  }

  void incsfu_stat(unsigned active_count, double latency) {
    m_stats->m_num_sfu_acesses[m_sid] =
        m_stats->m_num_sfu_acesses[m_sid] + active_count * latency;
  }
  void incsp_stat(unsigned active_count, double latency) {
    m_stats->m_num_sp_acesses[m_sid] =
        m_stats->m_num_sp_acesses[m_sid] + active_count * latency;
  }
  void incmem_stat(unsigned active_count, double latency) {
    if (m_config->gpgpu_clock_gated_lanes == false) {
      m_stats->m_num_mem_acesses[m_sid] =
          m_stats->m_num_mem_acesses[m_sid] + active_count * latency +
          inactive_lanes_accesses_nonsfu(active_count, latency);
    } else {
      m_stats->m_num_mem_acesses[m_sid] =
          m_stats->m_num_mem_acesses[m_sid] + active_count * latency;
    }
  }
  void incexecstat(warp_inst_t *&inst);

  void incregfile_reads(unsigned active_count) {
    m_stats->m_read_regfile_acesses[m_sid] =
        m_stats->m_read_regfile_acesses[m_sid] + active_count;
  }
  void incregfile_writes(unsigned active_count) {
    m_stats->m_write_regfile_acesses[m_sid] =
        m_stats->m_write_regfile_acesses[m_sid] + active_count;
  }
  void incnon_rf_operands(unsigned active_count) {
    m_stats->m_non_rf_operands[m_sid] =
        m_stats->m_non_rf_operands[m_sid] + active_count;
  }

  void incspactivelanes_stat(unsigned active_count) {
    m_stats->m_active_sp_lanes[m_sid] =
        m_stats->m_active_sp_lanes[m_sid] + active_count;
  }
  void incsfuactivelanes_stat(unsigned active_count) {
    m_stats->m_active_sfu_lanes[m_sid] =
        m_stats->m_active_sfu_lanes[m_sid] + active_count;
  }
  void incfuactivelanes_stat(unsigned active_count) {
    m_stats->m_active_fu_lanes[m_sid] =
        m_stats->m_active_fu_lanes[m_sid] + active_count;
  }
  void incfumemactivelanes_stat(unsigned active_count) {
    m_stats->m_active_fu_mem_lanes[m_sid] =
        m_stats->m_active_fu_mem_lanes[m_sid] + active_count;
  }

  void inc_simt_to_mem(unsigned n_flits) {
    m_stats->n_simt_to_mem[m_sid] += n_flits;
  }

  void update_st_size(unsigned st_size) {
    m_stats->aware_st_size[m_sid] = st_size;
  }
  void update_rt_size(unsigned st_size) {
    m_stats->aware_rt_size[m_sid] = st_size;
  }

  bool check_if_non_released_reduction_barrier(warp_inst_t &inst);

  bool push_to_st_response_fifo(unsigned wid, unsigned entry);
  bool push_to_rt_response_fifo(unsigned wid, unsigned entry);
  void update_table_stats(unsigned wid);
  void updateSIMTDivergenceStructuresInitialization();
  bool is_virtualized(unsigned warp_id);
  bool pending_reconvergence(unsigned wid);
  bool blocked(unsigned wid);
  bool valid(unsigned wid);
  
  simt_core_cluster * get_cluster() { return m_cluster; }

 protected:
  unsigned inactive_lanes_accesses_sfu(unsigned active_count, double latency) {
    return (((32 - active_count) >> 1) * latency) +
           (((32 - active_count) >> 3) * latency) +
           (((32 - active_count) >> 3) * latency);
  }
  unsigned inactive_lanes_accesses_nonsfu(unsigned active_count,
                                          double latency) {
    return (((32 - active_count) >> 1) * latency);
  }

  int test_res_bus(int latency);
  address_type next_pc(int tid) const;
  void fetch();
  void register_cta_thread_exit(unsigned cta_num, kernel_info_t *kernel);

  void decode();

  void issue();
  friend class scheduler_unit;  // this is needed to use private issue warp.
  friend class TwoLevelScheduler;
  friend class LooseRoundRobbinScheduler;
  virtual void issue_warp(register_set &warp, const warp_inst_t *pI,
                  const active_mask_t &active_mask, unsigned warp_id,
                  unsigned sch_id, unsigned reserved_uid = 0);
  bool rtcore_submit_resident_warp_capacity_available(
      const warp_inst_t &inst, unsigned warp_id,
      unsigned rt_core_out_pending_warps,
      const rtcore_resident_gate_materialized_input_provenance_snapshot
          &materialized_input_provenance) const;
  bool rtcore_retire_frontend_issue_available(
      const warp_inst_t &inst, unsigned warp_id) const;
  bool rtcore_submit_warp_admission_budget_available(
      const warp_inst_t &inst, unsigned warp_id,
      unsigned long long issue_cycle) const;
  void rtcore_submit_warp_admission_budget_consume(
      const warp_inst_t &inst, unsigned warp_id,
      unsigned long long issue_cycle) const;
  bool rtcore_submit_warp_completion_entry_reserve_issue_slot(
      const warp_inst_t &inst, unsigned warp_id,
      unsigned issued_active_mask,
      const rtcore_warp_completion_entry_gate_materialized_input_provenance_snapshot
          &materialized_input_provenance) const;

  void create_front_pipeline();
  void create_schedulers();
  void create_exec_pipeline();

  // pure virtual methods implemented based on the current execution mode
  // (execution-driven vs trace-driven)
  virtual void init_warps(unsigned cta_id, unsigned start_thread,
                          unsigned end_thread, unsigned ctaid, int cta_size,
                          kernel_info_t &kernel);
  virtual void checkExecutionStatusAndUpdate(warp_inst_t &inst, unsigned t,
                                             unsigned tid) = 0;
  virtual void func_exec_inst(warp_inst_t &inst) = 0;

  virtual unsigned sim_init_thread(kernel_info_t &kernel,
                                   ptx_thread_info **thread_info, int sid,
                                   unsigned tid, unsigned threads_left,
                                   unsigned num_threads, core_t *core,
                                   unsigned hw_cta_id, unsigned hw_warp_id,
                                   gpgpu_t *gpu) = 0;

  virtual void create_shd_warp() = 0;

  virtual const warp_inst_t *get_next_inst(unsigned warp_id,
                                           address_type pc) = 0;
  virtual void get_pdom_stack_top_info(unsigned warp_id, const warp_inst_t *pI,
                                       unsigned *pc, unsigned *rpc) = 0;
  virtual void update_splits_table(unsigned warp_id) = 0;
  virtual const active_mask_t &get_active_mask(unsigned warp_id,
                                               const warp_inst_t *pI) = 0;

  // Returns numbers of addresses in translated_addrs
  unsigned translate_local_memaddr(address_type localaddr, unsigned tid,
                                   unsigned num_shader, unsigned datasize,
                                   new_addr_type *translated_addrs);

  void read_operands();

  void execute();

  void writeback();

  // used in display_pipeline():
  void dump_warp_state(FILE *fout) const;
  void print_stage(unsigned int stage, FILE *fout) const;

  unsigned long long m_last_inst_gpu_sim_cycle;
  unsigned long long m_last_inst_gpu_tot_sim_cycle;

  // general information
  unsigned m_sid;  // shader id
  unsigned m_tpc;  // texture processor cluster id (aka, node id when using
                   // interconnect concentration)
  const shader_core_config *m_config;
  const memory_config *m_memory_config;
  class simt_core_cluster *m_cluster;

  // statistics
  shader_core_stats *m_stats;

  // CTA scheduling / hardware thread allocation
  unsigned m_n_active_cta;  // number of Cooperative Thread Arrays (blocks)
                            // currently running on this shader.
  unsigned m_cta_status[MAX_CTA_PER_SHADER];  // CTAs status
  unsigned m_not_completed;  // number of threads to be completed (==0 when all
                             // thread on this core completed)
  std::bitset<MAX_THREAD_PER_SM> m_active_threads;

  // thread contexts
  thread_ctx_t *m_threadState;

  // interconnect interface
  mem_fetch_interface *m_icnt;
  shader_core_mem_fetch_allocator *m_mem_fetch_allocator;

  // fetch
  read_only_cache *m_L1I;  // instruction cache
  int m_last_warp_fetched;

  // decode/dispatch
  std::vector<shd_warp_t *> m_warp;  // per warp information array
  barrier_set_t m_barriers;
  ifetch_buffer_t m_inst_fetch_buffer;
  std::vector<register_set> m_pipeline_reg;
  Scoreboard *m_scoreboard;
  opndcoll_rfu_t m_operand_collector;
  int m_active_warps;
  std::vector<register_set *> m_specilized_dispatch_reg;

  // schedule
  std::vector<scheduler_unit *> schedulers;

  // issue
  unsigned int Issue_Prio;

  // execute
  unsigned m_num_function_units;
  std::vector<unsigned> m_dispatch_port;
  std::vector<unsigned> m_issue_port;
  std::vector<simd_function_unit *>
      m_fu;  // stallable pipelines should be last in this array
  ldst_unit *m_ldst_unit;
  continuation_cf_unit *m_continuation_cf_unit;
  rt_unit *m_rt_unit;
  struct continuation_cf_warp_state {
    continuation_cf_warp_state()
        : control_valid_bytes(0), record_bound(0), pending_uid(0),
          restored_live_mask(0), restored_call_mask(0), helper_pc(0),
          frozen_user_pc(0), in_place_call_mask(0),
          cf_frame_kind(0),
          pending(false), service_complete(false),
          imported(false), continued_in_place(false),
          restore_in_place(false),
          detach_on_complete(false), detached_bound(false),
          boundary_slot(0),
          dispatch_slot(0), logical_task(0), context_base(0), stack_base(0),
          metadata_base(0), committed_top(0), return_resume_function(NULL) {
      helper_mask.reset();
    }

    rtcore::continuation::CfProtocol protocol;
    // Fixed shadow of the at-most-32-entry semantic SIMT allocation.  This is
    // charged as the destination/source SIMT resource, not hidden unbounded
    // host state and not part of the 64B CF auxiliary protocol record.
    std::array<uint8_t, 16 + 24 * 32> control_image;
    uint32_t control_valid_bytes;
    uint32_t record_bound;
    unsigned pending_uid;
    uint32_t restored_live_mask;
    uint32_t restored_call_mask;
    address_type helper_pc;
    address_type frozen_user_pc;
    uint32_t in_place_call_mask;
    uint8_t cf_frame_kind;
    active_mask_t helper_mask;
    bool pending;
    bool service_complete;
    bool imported;
    bool continued_in_place;
    bool restore_in_place;
    bool detach_on_complete;
    bool detached_bound;
    uint8_t boundary_slot;
    uint8_t dispatch_slot;
    uint32_t logical_task;
    uint64_t context_base;
    uint64_t stack_base;
    uint64_t metadata_base;
    uint32_t committed_top;
    function_info *return_resume_function;
  };
  std::vector<continuation_cf_warp_state> m_continuation_cf_warps;
  struct continuation_detached_task_state {
    continuation_detached_task_state()
        : live(false), rt_inflight(false), backend_complete(false),
          header_return_published(false), return_ready(false),
          reacquire_claimed(false), segment_exited(false), kernel(NULL),
          resume_function(NULL),
          logical_task(0), member_mask(0), context_base(0), stack_base(0),
          metadata_base(0), committed_top(0), dispatch_slot(0),
          admission_header(32), old_warp_id(0), entry_kind(0),
          cleanup_stage(0), top_update_pending(false), old_warp_uid(0),
          completion_valid_mask(0), terminal_mask(0),
          continuation_mask(0), output_stores_enqueued(false),
          initial_trace_submitted(false),
          initial_trace_segment_reacquired(false),
          initial_trace_restore_complete(false),
          rt_handoff_round(0), trace_save_round(0),
          trace_save_complete_round(0), rt_submit_ready_round(0),
          rt_boundary_round(0), rt_service_segment_round(0),
          shader_dispatch_round(0), trace_restore_complete_round(0),
          registers_per_lane(0), simt_entries(0),
          shared_bytes_per_segment(0) {}
    bool live;
    bool rt_inflight;
    bool backend_complete;
    bool header_return_published;
    bool return_ready;
    bool reacquire_claimed;
    bool segment_exited;
    kernel_info_t *kernel;
    function_info *resume_function;
    uint32_t logical_task;
    uint32_t member_mask;
    uint64_t context_base;
    uint64_t stack_base;
    uint64_t metadata_base;
    uint32_t committed_top;
    uint8_t dispatch_slot;
    uint8_t admission_header;
    uint8_t old_warp_id;
    uint8_t entry_kind;
    uint8_t cleanup_stage;
    bool top_update_pending;
    unsigned old_warp_uid;
    uint32_t completion_valid_mask;
    uint32_t terminal_mask;
    uint32_t continuation_mask;
    bool output_stores_enqueued;
    bool initial_trace_submitted;
    // Set after the first RT return has acquired its replacement SM segment.
    // Later ownership transfers are avoidable under a first-TraceRay-only
    // detach policy, even if the original caller frame is not restored yet.
    bool initial_trace_segment_reacquired;
    // Becomes true only after the original caller frame for the first
    // TraceRay has been restored.  PMU oracle accounting uses this boundary
    // to classify later frame save/restore costs as avoidable.
    bool initial_trace_restore_complete;
    // Fixed-size, observability-only event guards.  A round is one accepted
    // RT handoff, whether it starts a new TraceRay or resumes traversal after
    // an RT shader boundary.  Cycle values are emitted directly and are not
    // retained in the runtime task state.
    uint32_t rt_handoff_round;
    uint32_t trace_save_round;
    uint32_t trace_save_complete_round;
    uint32_t rt_submit_ready_round;
    uint32_t rt_boundary_round;
    uint32_t rt_service_segment_round;
    uint32_t shader_dispatch_round;
    uint32_t trace_restore_complete_round;
    uint16_t registers_per_lane;
    uint16_t simt_entries;
    uint32_t shared_bytes_per_segment;
  };
  std::array<continuation_detached_task_state, 64>
      m_continuation_detached_tasks;
  struct continuation_detached_pmu_state {
    continuation_detached_pmu_state()
        : logical_active_cycles(0), rt_demand_cycles(0),
          sm_segment_active_cycles(0), cf_save_cycles(0),
          cf_restore_cycles(0), cf_trace_save_cycles(0),
          cf_trace_restore_cycles(0), cf_callable_save_cycles(0),
          cf_callable_restore_cycles(0), rt_inflight_cycles(0),
          unbind_wait_cycles(0), reacquire_wait_cycles(0),
          protection_scan_cycles(0), root_tasks_bound(0), trace_handoffs(0),
          callable_handoffs(0), parent_return_handoffs(0),
          rt_returns_ready(0), segment_unbinds(0), segment_starts(0),
          logical_tasks_completed(0), cf_begin_save(0), cf_begin_restore(0),
          cf_begin_trace_save(0), cf_begin_trace_restore(0),
          cf_begin_callable_save(0), cf_begin_callable_restore(0),
          cf_reads(0), cf_writes(0), cf_resumes(0),
          frame_save_footprint_bytes(0), frame_restore_footprint_bytes(0),
          trace_frame_save_bytes(0), trace_frame_restore_bytes(0),
          callable_frame_save_bytes(0), callable_frame_restore_bytes(0),
          control_export_bytes(0), control_import_bytes(0),
          control_export_reserved_bytes(0),
          control_import_reserved_bytes(0),
          control_export_ceiling_bytes(0),
          control_import_ceiling_bytes(0),
          first_trace_only_cf_save_cycles(0),
          first_trace_only_cf_restore_cycles(0),
          first_trace_only_unbind_wait_cycles(0),
          first_trace_only_reacquire_wait_cycles(0),
          first_trace_only_overhead_union_cycles(0),
          first_trace_only_frame_save_bytes(0),
          first_trace_only_frame_restore_bytes(0),
          first_trace_only_trace_handoffs(0),
          first_trace_only_parent_return_handoffs(0),
          first_trace_only_segment_unbinds(0),
          first_trace_only_segment_starts(0),
          max_live_tasks(0), max_rt_headers(0), max_rt_requests(0),
          max_active_segments(0) {}

    uint64_t logical_active_cycles;
    uint64_t rt_demand_cycles;
    uint64_t sm_segment_active_cycles;
    uint64_t cf_save_cycles;
    uint64_t cf_restore_cycles;
    uint64_t cf_trace_save_cycles;
    uint64_t cf_trace_restore_cycles;
    uint64_t cf_callable_save_cycles;
    uint64_t cf_callable_restore_cycles;
    uint64_t rt_inflight_cycles;
    uint64_t unbind_wait_cycles;
    uint64_t reacquire_wait_cycles;
    uint64_t protection_scan_cycles;
    uint64_t root_tasks_bound;
    uint64_t trace_handoffs;
    uint64_t callable_handoffs;
    uint64_t parent_return_handoffs;
    uint64_t rt_returns_ready;
    uint64_t segment_unbinds;
    uint64_t segment_starts;
    uint64_t logical_tasks_completed;
    uint64_t cf_begin_save;
    uint64_t cf_begin_restore;
    uint64_t cf_begin_trace_save;
    uint64_t cf_begin_trace_restore;
    uint64_t cf_begin_callable_save;
    uint64_t cf_begin_callable_restore;
    uint64_t cf_reads;
    uint64_t cf_writes;
    uint64_t cf_resumes;
    uint64_t frame_save_footprint_bytes;
    uint64_t frame_restore_footprint_bytes;
    uint64_t trace_frame_save_bytes;
    uint64_t trace_frame_restore_bytes;
    uint64_t callable_frame_save_bytes;
    uint64_t callable_frame_restore_bytes;
    uint64_t control_export_bytes;
    uint64_t control_import_bytes;
    uint64_t control_export_reserved_bytes;
    uint64_t control_import_reserved_bytes;
    uint64_t control_export_ceiling_bytes;
    uint64_t control_import_ceiling_bytes;
    uint64_t first_trace_only_cf_save_cycles;
    uint64_t first_trace_only_cf_restore_cycles;
    uint64_t first_trace_only_unbind_wait_cycles;
    uint64_t first_trace_only_reacquire_wait_cycles;
    uint64_t first_trace_only_overhead_union_cycles;
    uint64_t first_trace_only_frame_save_bytes;
    uint64_t first_trace_only_frame_restore_bytes;
    uint64_t first_trace_only_trace_handoffs;
    uint64_t first_trace_only_parent_return_handoffs;
    uint64_t first_trace_only_segment_unbinds;
    uint64_t first_trace_only_segment_starts;
    uint64_t max_live_tasks;
    uint64_t max_rt_headers;
    uint64_t max_rt_requests;
    uint64_t max_active_segments;
  } m_continuation_detached_pmu;
  std::vector<bool> m_continuation_detach_unbind_pending;
  std::array<uint8_t, MAX_CTA_PER_SHADER>
      m_continuation_segment_boundary_slot;
  std::array<bool, MAX_CTA_PER_SHADER>
      m_continuation_segment_reacquired;
  unsigned m_continuation_ready_scan_slot;
  bool m_continuation_ready_read_inflight;
  uint8_t m_continuation_ready_read_slot;
  // Per-SM finite detached-continuation substrate.  It is separate from the
  // resident megakernel's historical host maps and is clocked even while no
  // CTA owns a physical warp, because accepted RT work may still return.
  rtcore::continuation::HandoffTable m_continuation_handoff_table;
  rtcore::continuation::DispatchTable m_continuation_dispatch_table;
  rtcore::continuation::RtAdmissionPool m_continuation_admission;
  rtcore::continuation::PrivateStateStore m_continuation_private_store;
  rtcore::continuation::RecoveryProtection m_continuation_recovery_protection;
  struct rtcore_shared_l1d_request_arbiter_state {
    rtcore_shared_l1d_request_arbiter_state()
        : prepared(false),
          cycle(0),
          lsu_demand(0),
          rt_demand(0),
          lsu_grants_remaining(0),
          rt_grants_remaining(0),
          unassigned_grants(0),
          rt_grants_assigned(0),
          frame_displacement_remaining(0),
          round_robin_next_client(RTCORE_SHARED_L1D_REQUEST_CLIENT_LSU) {}

    bool prepared;
    unsigned long long cycle;
    unsigned lsu_demand;
    unsigned rt_demand;
    unsigned lsu_grants_remaining;
    unsigned rt_grants_remaining;
    unsigned unassigned_grants;
    unsigned rt_grants_assigned;
    unsigned frame_displacement_remaining;
    enum rtcore_shared_l1d_request_client round_robin_next_client;
  } m_rtcore_shared_l1d_request_arbiter;
  static const unsigned MAX_ALU_LATENCY = 512;
  unsigned num_result_bus;
  std::vector<std::bitset<MAX_ALU_LATENCY> *> m_result_bus;

  // used for local address mapping with single kernel launch
  unsigned kernel_max_cta_per_shader;
  unsigned kernel_padded_threads_per_cta;
  // Used for handing out dynamic warp_ids to new warps.
  // the differnece between a warp_id and a dynamic_warp_id
  // is that the dynamic_warp_id is a running number unique to every warp
  // run on this shader, where the warp_id is the static warp slot.
  unsigned m_dynamic_warp_id;

  // Jin: concurrent kernels on a sm
 public:
  bool can_issue_1block(kernel_info_t &kernel);
  bool occupy_shader_resource_1block(kernel_info_t &kernel, bool occupy);
  void release_shader_resource_1block(unsigned hw_ctaid, kernel_info_t &kernel,
                                      bool continuation_segment = false);
  bool continuation_segment_resources_available(
      const continuation_detached_task_state &task) const;
  bool occupy_continuation_segment_resources(
      const continuation_detached_task_state &task, bool occupy);
  void release_continuation_segment_resources(
      unsigned hw_ctaid, const continuation_detached_task_state &task);
  int find_available_hwtid(unsigned int cta_size, bool occupy);
  bool rtcore_submit_handoff_shared_capacity_available(
      const warp_inst_t &inst, unsigned warp_id,
      unsigned active_mask) const;
  bool rtcore_handoff_shared_capacity_allows_cta(
      unsigned cta_shared_demand_bytes) const;

 private:
  unsigned int m_occupied_n_threads;
  unsigned int m_occupied_shmem;
  unsigned int m_occupied_regs;
  unsigned int m_occupied_ctas;
  unsigned int m_occupied_rtcore_ccs_rows;
  unsigned int m_occupied_rtcore_ccs_lane_depth_entries;
  unsigned int m_occupied_continuation_segment_threads;
  unsigned int m_occupied_continuation_segment_shmem;
  unsigned int m_occupied_continuation_segment_regs;
  std::bitset<MAX_THREAD_PER_SM> m_occupied_hwtid;
  std::map<unsigned int, unsigned int> m_occupied_cta_to_hwtid;
};

class exec_shader_core_ctx : public shader_core_ctx {
 public:
  exec_shader_core_ctx(class gpgpu_sim *gpu, class simt_core_cluster *cluster,
                       unsigned shader_id, unsigned tpc_id,
                       const shader_core_config *config,
                       const memory_config *mem_config,
                       shader_core_stats *stats)
      : shader_core_ctx(gpu, cluster, shader_id, tpc_id, config, mem_config,
                        stats) {
    create_front_pipeline();
    create_shd_warp();
    create_schedulers();
    create_exec_pipeline();
  }

  virtual void checkExecutionStatusAndUpdate(warp_inst_t &inst, unsigned t,
                                             unsigned tid);
  virtual void func_exec_inst(warp_inst_t &inst);
  virtual unsigned sim_init_thread(kernel_info_t &kernel,
                                   ptx_thread_info **thread_info, int sid,
                                   unsigned tid, unsigned threads_left,
                                   unsigned num_threads, core_t *core,
                                   unsigned hw_cta_id, unsigned hw_warp_id,
                                   gpgpu_t *gpu);
  virtual void create_shd_warp();
  virtual const warp_inst_t *get_next_inst(unsigned warp_id, address_type pc);
  virtual void get_pdom_stack_top_info(unsigned warp_id, const warp_inst_t *pI,
                                       unsigned *pc, unsigned *rpc);
  virtual void update_splits_table(unsigned warp_id);
  virtual const active_mask_t &get_active_mask(unsigned warp_id,
                                               const warp_inst_t *pI);
};

class simt_core_cluster {
 public:
  simt_core_cluster(class gpgpu_sim *gpu, unsigned cluster_id,
                    const shader_core_config *config,
                    const memory_config *mem_config, shader_core_stats *stats,
                    memory_stats_t *mstats);

  void core_cycle();
  void icnt_cycle();

  void reinit();
  unsigned issue_block2core();
  void cache_flush();
  void cache_invalidate();
  bool icnt_injection_buffer_full(unsigned size, bool write);
  void icnt_inject_request_packet(class mem_fetch *mf);

  // for perfect memory interface
  bool response_queue_full() {
    return (m_response_fifo.size() >= m_config->n_simt_ejection_buffer_size);
  }
  void push_response_fifo(class mem_fetch *mf) {
    m_response_fifo.push_back(mf);
  }

  void get_pdom_stack_top_info(unsigned sid, unsigned tid, unsigned *pc,
                               unsigned *rpc) const;
  unsigned max_cta(const kernel_info_t &kernel);
  unsigned get_not_completed() const;
  bool has_continuation_work() const;
  void print_continuation_detached_pmu(FILE *fp) const;
  void print_not_completed(FILE *fp) const;
  unsigned get_n_active_cta() const;
  unsigned get_n_active_sms() const;
  gpgpu_sim *get_gpu() { return m_gpu; }

  void display_pipeline(unsigned sid, FILE *fout, int print_mem, int mask);
  void display_rt_pipeline(unsigned sid, FILE *fout, int mask) const;
  void print_cache_stats(FILE *fp, unsigned &dl1_accesses,
                         unsigned &dl1_misses) const;

  void get_cache_stats(cache_stats &cs) const;
  void get_L1I_sub_stats(struct cache_sub_stats &css) const;
  void get_L1D_sub_stats(struct cache_sub_stats &css) const;
  void get_L1C_sub_stats(struct cache_sub_stats &css) const;
  void get_L1T_sub_stats(struct cache_sub_stats &css) const;
  void get_L0C_sub_stats(struct cache_sub_stats &css) const;

  void get_icnt_stats(long &n_simt_to_mem, long &n_mem_to_simt) const;
  float get_current_occupancy(unsigned long long &active,
                              unsigned long long &total) const;
  virtual void create_shader_core_ctx() = 0;

 protected:
  unsigned m_cluster_id;
  gpgpu_sim *m_gpu;
  const shader_core_config *m_config;
  shader_core_stats *m_stats;
  memory_stats_t *m_memory_stats;
  shader_core_ctx **m_core;
  const memory_config *m_mem_config;

  unsigned m_cta_issue_next_core;
  std::list<unsigned> m_core_sim_order;
  std::list<mem_fetch *> m_response_fifo;
};

class exec_simt_core_cluster : public simt_core_cluster {
 public:
  exec_simt_core_cluster(class gpgpu_sim *gpu, unsigned cluster_id,
                         const shader_core_config *config,
                         const memory_config *mem_config,
                         class shader_core_stats *stats,
                         class memory_stats_t *mstats)
      : simt_core_cluster(gpu, cluster_id, config, mem_config, stats, mstats) {
    create_shader_core_ctx();
  }

  virtual void create_shader_core_ctx();
};

class shader_memory_interface : public mem_fetch_interface {
 public:
  shader_memory_interface(shader_core_ctx *core, simt_core_cluster *cluster) {
    m_core = core;
    m_cluster = cluster;
  }
  virtual bool full(unsigned size, bool write) const {
    return m_cluster->icnt_injection_buffer_full(size, write);
  }
  virtual void push(mem_fetch *mf) {
    m_core->inc_simt_to_mem(mf->get_num_flits(true));
    m_cluster->icnt_inject_request_packet(mf);
  }

 private:
  shader_core_ctx *m_core;
  simt_core_cluster *m_cluster;
};

class perfect_memory_interface : public mem_fetch_interface {
 public:
  perfect_memory_interface(shader_core_ctx *core, simt_core_cluster *cluster) {
    m_core = core;
    m_cluster = cluster;
  }
  virtual bool full(unsigned size, bool write) const {
    return m_cluster->response_queue_full();
  }
  virtual void push(mem_fetch *mf) {
    if (mf && mf->isatomic())
      mf->do_atomic();  // execute atomic inside the "memory subsystem"
    m_core->inc_simt_to_mem(mf->get_num_flits(true));
    m_cluster->push_response_fifo(mf);
  }

 private:
  shader_core_ctx *m_core;
  simt_core_cluster *m_cluster;
};

inline int scheduler_unit::get_sid() const { return m_shader->get_sid(); }

#endif /* SHADER_H */
