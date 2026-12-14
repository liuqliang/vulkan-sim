#include "sm_pipeline_candidates.h"
// Copyright (c) 2009-2011, Tor M. Aamodt, Inderpreet Singh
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

#include "scoreboard.h"
#include "../cuda-sim/ptx_sim.h"
#include "shader.h"
#include "shader_trace.h"

// Constructor
Scoreboard::Scoreboard(unsigned sid, unsigned n_warps, class gpgpu_t* gpu)
    : longopregs() {
  m_sid = sid;
  // Initialize size of table
  reg_table.resize(n_warps);
  m_result_ready.resize(n_warps);
  if (sm_pipeline_candidates::int_5060()) {
    m_int_writers.resize(n_warps);
    m_int_limit = sm_pipeline_candidates::result_slots();
  }
  if (sm_pipeline_candidates::ffma_5060())
    m_previous_ffma_writer.resize(n_warps);
  longopregs.resize(n_warps);
  m_pending_rt_warps.resize(n_warps, false);

  m_gpu = gpu;
}

// Print scoreboard contents
void Scoreboard::printContents() const {
  printf("scoreboard contents (sid=%d): \n", m_sid);
  for (unsigned i = 0; i < reg_table.size(); i++) {
    if (reg_table[i].empty() && !m_pending_rt_warps[i]) continue;
    printf("  wid = %2d: ", i);
    std::set<unsigned>::const_iterator it;
    for (it = reg_table[i].begin(); it != reg_table[i].end(); it++)
      printf("%u ", *it);
    if (m_pending_rt_warps[i]) printf("rt_wait ");
    printf("\n");
  }
}

bool Scoreboard::isRtBlockingInstruction(const class inst_t* inst) const {
  return inst && inst->op == RT_CORE_OP &&
         (inst->rt_subop == RT_CORE_SUBOP_SUBMIT ||
          inst->rt_subop == RT_CORE_SUBOP_RETIRE_CONTEXT);
}

void Scoreboard::reserveRegister(unsigned wid, unsigned regnum) {
  if (!(reg_table[wid].find(regnum) == reg_table[wid].end())) {
    printf(
        "Error: trying to reserve an already reserved register (sid=%d, "
        "wid=%d, regnum=%d).",
        m_sid, wid, regnum);
    abort();
  }
  SHADER_DPRINTF(SCOREBOARD, "Reserved Register - warp:%d, reg: %d\n", wid,
                 regnum);
  assert(m_result_ready[wid].count(regnum) == 0);
  reg_table[wid].insert(regnum);
}

// Unmark register as write-pending
void Scoreboard::traceRegister(const char *event, unsigned wid, unsigned reg,
                              unsigned uid) const {
  static const bool enabled = sm_pipeline_candidates::selected("ISPASS_SM_RESULT_OBSERVER");
  if (!enabled) return;
  printf("SM_SCOREBOARD_EVENT {\"event\":\"%s\",\"sid\":%u,\"warp\":%u,"
         "\"reg\":%u,\"uid\":%u,\"cycle\":%llu}\n", event, m_sid, wid, reg, uid,
         (unsigned long long)(m_gpu->current_sim_cycle() + m_gpu->gpu_tot_sim_cycle));
}

void Scoreboard::releaseRegister(unsigned wid, unsigned regnum) {
  if (!(reg_table[wid].find(regnum) != reg_table[wid].end())) return;
  SHADER_DPRINTF(SCOREBOARD, "Release register - warp:%d, reg: %d\n", wid,
                 regnum);
  traceRegister("release", wid, regnum);
  reg_table[wid].erase(regnum);
  m_result_ready[wid].erase(regnum);
}

const bool Scoreboard::islongop(unsigned warp_id, unsigned regnum) {
  return longopregs[warp_id].find(regnum) != longopregs[warp_id].end();
}

void Scoreboard::reserveRegisters(const class warp_inst_t* inst) {
  for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
    if (inst->out[r] > 0) {
      const unsigned wid = inst->warp_id(), reg = inst->out[r];
      if (inst->sm_int != sm_int_op::none) {
        const bool handoff = reg_table[wid].count(reg);
        if (handoff) {
          assert(canWriteInteger(wid, reg, inst->get_active_mask()));
        } else {
          reserveRegister(wid, reg);
        }
        m_int_writers.at(wid)[reg].push_back(
            {inst->get_uid(), inst->get_active_mask(), inst->sm_int, 0, false});
        traceRegister(handoff ? "int_handoff" : "reserve", wid, reg, inst->get_uid());
      } else if (inst->sm_ffma_full_warp_handoff && reg_table[wid].count(reg)) {
        assert(canTakeFfmaDestination(wid, *inst, inst->get_active_mask(), reg));
        // Issue already captured the ready operand on the bounded bypass.
        // Transfer this register's pending bit without losing the older RF write.
        const auto ready = m_result_ready[wid].find(reg);
        m_previous_ffma_writer[wid].emplace(reg, ready->second.uid);
        m_result_ready[wid].erase(ready);
        traceRegister("ffma_handoff", wid, reg, inst->get_uid());
      } else {
        reserveRegister(wid, reg);
        traceRegister("reserve", wid, reg, inst->get_uid());
      }
      SHADER_DPRINTF(SCOREBOARD, "Reserved register - warp:%d, reg: %d\n",
                     inst->warp_id(), inst->out[r]);
    }
  }

  // Keep track of long operations
  if (inst->is_load() && (inst->space.get_type() == global_space ||
                          inst->space.get_type() == local_space ||
                          inst->space.get_type() == param_space_kernel ||
                          inst->space.get_type() == param_space_local ||
                          inst->space.get_type() == param_space_unclassified ||
                          inst->space.get_type() == tex_space)) {
    for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
      if (inst->out[r] > 0) {
        SHADER_DPRINTF(SCOREBOARD, "New longopreg marked - warp:%d, reg: %d\n",
                       inst->warp_id(), inst->out[r]);
        longopregs[inst->warp_id()].insert(inst->out[r]);
      }
    }
  }

  if (isRtBlockingInstruction(inst)) {
    assert(inst->warp_id() < m_pending_rt_warps.size());
    m_pending_rt_warps[inst->warp_id()] = true;
    SHADER_DPRINTF(SCOREBOARD, "RT wait marked - warp:%d\n",
                   inst->warp_id());
  }
}

// Release registers for an instruction
void Scoreboard::releaseRegisters(const class warp_inst_t* inst) {
  for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
    if (inst->out[r] > 0) {
      SHADER_DPRINTF(SCOREBOARD, "Register Released - warp:%d, reg: %d\n",
                     inst->warp_id(), inst->out[r]);
      if (inst->sm_int != sm_int_op::none) {
        auto &regs = m_int_writers.at(inst->warp_id());
        auto &writers = regs.at(inst->out[r]);
        assert(canCommitInteger(*inst) && writers.front().returned);
        writers.pop_front();
        if (!writers.empty()) {
          traceRegister("int_previous_committed", inst->warp_id(),
                        inst->out[r], inst->get_uid());
          continue;
        }
        regs.erase(inst->out[r]);
      }
      if (inst->sm_ffma_full_warp_handoff) {
        auto &previous = m_previous_ffma_writer[inst->warp_id()];
        const auto older = previous.find(inst->out[r]);
        if (older != previous.end()) {
          assert(older->second == inst->get_uid());
          previous.erase(older);
          traceRegister("ffma_previous_committed", inst->warp_id(),
                        inst->out[r], inst->get_uid());
          continue;  // The younger writer still owns the pending bit and readiness.
        }
      }
      releaseRegister(inst->warp_id(), inst->out[r]);
      longopregs[inst->warp_id()].erase(inst->out[r]);
    }
  }

  if (isRtBlockingInstruction(inst)) {
    assert(inst->warp_id() < m_pending_rt_warps.size());
    m_pending_rt_warps[inst->warp_id()] = false;
    SHADER_DPRINTF(SCOREBOARD, "RT wait released - warp:%d\n",
                   inst->warp_id());
  }
}

bool Scoreboard::canWriteInteger(unsigned wid, unsigned reg,
                                 const active_mask_t &mask) const {
  const auto &regs = m_int_writers.at(wid);
  const auto pos = regs.find(reg);
  // Never merge partially overlapping definitions or take a load/FFMA owner.
  return pos != regs.end() && pos->second.size() < m_int_limit &&
         mask.any() && pos->second.back().lanes == mask;
}

bool Scoreboard::canDispatchInteger(const warp_inst_t &inst) const {
  if (inst.sm_int == sm_int_op::none) return true;
  // A blind WAW may issue before the older writer has collected its
  // operands. Never let it occupy the older writer's execution/return slot.
  for (const auto &w : m_int_writers.at(inst.warp_id()).at(inst.out[0])) {
    if (w.uid == inst.get_uid()) return true;
    if (!w.bypass) return false;
  }
  assert(false && "missing INT writer");
  return false;
}

bool Scoreboard::canCommitInteger(const warp_inst_t &inst) const {
  return inst.sm_int == sm_int_op::none ||
         m_int_writers.at(inst.warp_id()).at(inst.out[0]).front().uid == inst.get_uid();
}

void Scoreboard::acceptInteger(const warp_inst_t &inst, unsigned long long cycle) {
  // Only reserve a forwarding opportunity once the actual unit and its
  // result credit have been granted. The measured distance is issue-to-issue.
  // Normal collection takes two cycles plus one if a register read is needed.
  // Extra collector, port or result-credit stalls shift eligibility equally.
  unsigned collection = 2;
  for (unsigned op = 0; op < MAX_REG_OPERANDS; ++op) {
    if (inst.arch_reg.src[op] >= 0 && !inst.sm_forwarded_sources.test(op)) {
      collection = 3;
      break;
    }
  }
  for (auto &w : m_int_writers.at(inst.warp_id()).at(inst.out[0])) {
    if (w.uid != inst.get_uid()) continue;
    assert(!w.bypass && !w.returned);
    w.bypass = std::max(inst.get_issue_cycle() + 4, cycle + 4 - collection);
    static const bool trace = sm_pipeline_candidates::selected("VULKAN_SIM_SM_5060_INT_TRACE");
    if (trace)
      printf("SM5060_INT sid=%u warp=%u scheduler=%u uid=%u op=%s issue=%llu "
             "accepted=%llu bypass=%llu mask=%lu forwarded=%llu\n",
             m_sid, inst.warp_id(), inst.get_schd_id(), w.uid,
             w.op == sm_int_op::imad ? "imad" : "add", inst.get_issue_cycle(),
             cycle, w.bypass, w.lanes.to_ulong(), inst.sm_forwarded_sources.to_ullong());
    return;
  }
  assert(false && "unreserved INT writer");
}

void Scoreboard::markResultReady(const warp_inst_t &inst) {
  assert(sm_pipeline_candidates::forwarding());
  const unsigned wid = inst.warp_id();
  if (inst.sm_int != sm_int_op::none) {
    for (auto &w : m_int_writers.at(wid).at(inst.out[0])) {
      if (w.uid != inst.get_uid()) continue;
      assert(w.bypass && !w.returned);
      w.returned = true;
      return;
    }
    assert(false && "missing returning INT writer");
    return;
  }
  for (unsigned i = 0; i < MAX_OUTPUT_VALUES; ++i) {
    const unsigned reg = inst.out[i];
    if (!reg) continue;
    assert(reg_table[wid].count(reg) && !m_result_ready[wid].count(reg));
    m_result_ready[wid][reg] = {inst.get_uid(), inst.get_active_mask(),
                                inst.sm_ffma_full_warp_handoff};
  }
}

unsigned Scoreboard::readyProducer(unsigned wid, unsigned reg,
                                  const active_mask_t &mask, sm_int_op consumer,
                                  unsigned long long cycle) const {
  if (!sm_pipeline_candidates::forwarding() || !reg_table[wid].count(reg)) return 0;
  if (!m_int_writers.empty()) {
    const auto pos = m_int_writers[wid].find(reg);
    if (pos != m_int_writers[wid].end()) {
      const auto &w = pos->second.back();
      if ((mask & ~w.lanes).any()) return 0;
      if (consumer == sm_int_op::none) return w.returned ? w.uid : 0;
      return w.bypass && cycle >= w.bypass + (consumer != w.op) ? w.uid : 0;
    }
  }
  const auto found = m_result_ready[wid].find(reg);
  if (found == m_result_ready[wid].end() ||
      (mask & ~found->second.lanes).any()) return 0;
  return found->second.uid;
}

bool Scoreboard::canTakeFfmaDestination(unsigned wid, const inst_t &inst,
                                        const active_mask_t &mask, unsigned reg) const {
  if (!inst.sm_ffma_full_warp_handoff || !mask.all() ||
      m_previous_ffma_writer[wid].count(reg)) return false;
  const auto ready = m_result_ready[wid].find(reg);
  if (ready == m_result_ready[wid].end() || !ready->second.ffma_handoff ||
      !ready->second.lanes.all()) return false;
  for (unsigned src : inst.in)
    if (src == reg) return true;
  return false;
}

bool Scoreboard::canCommitFfma(const warp_inst_t &inst) const {
  if (!inst.sm_ffma_full_warp_handoff) return true;
  const auto &previous = m_previous_ffma_writer[inst.warp_id()];
  const auto older = previous.find(inst.out[0]);
  return older == previous.end() || older->second == inst.get_uid();
}

bool Scoreboard::checkCollision(unsigned wid, const class inst_t* inst,
                               const active_mask_t *consumer_mask,
                               unsigned long long cycle) const {
  assert(wid < m_pending_rt_warps.size());
  if (m_pending_rt_warps[wid]) {
    return true;
  }

  if (sm_pipeline_candidates::forwarding() && consumer_mask != NULL) {
    for (unsigned reg : inst->out)
      if (reg && reg_table[wid].count(reg) &&
          !(inst->sm_int != sm_int_op::none &&
            canWriteInteger(wid, reg, *consumer_mask)) &&
          !canTakeFfmaDestination(wid, *inst, *consumer_mask, reg)) return true;
    const auto blocked = [&](unsigned reg) {
      return reg && reg_table[wid].count(reg) &&
             !readyProducer(wid, reg, *consumer_mask, inst->sm_int, cycle);
    };
    for (unsigned i = 0; i < MAX_INPUT_VALUES; ++i)
      if (blocked(inst->in[i])) return true;
    return blocked(inst->pred) || blocked(inst->ar1) || blocked(inst->ar2);
  }

  // Get list of all input and output registers
  std::set<int> inst_regs;

  for (unsigned iii = 0; iii < inst->outcount; iii++)
    inst_regs.insert(inst->out[iii]);

  for (unsigned jjj = 0; jjj < inst->incount; jjj++)
    inst_regs.insert(inst->in[jjj]);

  if (inst->pred > 0) inst_regs.insert(inst->pred);
  if (inst->ar1 > 0) inst_regs.insert(inst->ar1);
  if (inst->ar2 > 0) inst_regs.insert(inst->ar2);

  // Check for collision, get the intersection of reserved registers and
  // instruction registers
  std::set<int>::const_iterator it2;
  for (it2 = inst_regs.begin(); it2 != inst_regs.end(); it2++)
    if (reg_table[wid].find(*it2) != reg_table[wid].end()) {
      return true;
    }
  return false;
}

bool Scoreboard::pendingWrites(unsigned wid) const {
  return !reg_table[wid].empty() || m_pending_rt_warps[wid];
}

bool Scoreboard::isRtWarpPending(unsigned wid) const {
  assert(wid < m_pending_rt_warps.size());
  return m_pending_rt_warps[wid];
}
