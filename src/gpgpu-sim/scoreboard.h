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

#include <stdio.h>
#include <stdlib.h>
#include <set>
#include <deque>
#include <map>
#include <vector>
#include "assert.h"

#ifndef SCOREBOARD_H_
#define SCOREBOARD_H_

#include "../abstract_hardware_model.h"

class Scoreboard {
 public:
  Scoreboard(unsigned sid, unsigned n_warps, class gpgpu_t *gpu);

  void reserveRegisters(const warp_inst_t *inst);
  void releaseRegisters(const warp_inst_t *inst);
  void releaseRegister(unsigned wid, unsigned regnum);

  bool checkCollision(unsigned wid, const inst_t *inst,
                      const active_mask_t *consumer_mask = NULL,
                      unsigned long long cycle = 0) const;
  void markResultReady(const warp_inst_t &inst);
  bool canCommitFfma(const warp_inst_t &inst) const;
  unsigned readyProducer(unsigned wid, unsigned reg,
                         const active_mask_t &consumer_mask,
                         sm_int_op consumer = sm_int_op::none,
                         unsigned long long cycle = 0) const;
  void acceptInteger(const warp_inst_t &inst, unsigned long long cycle);
  bool canDispatchInteger(const warp_inst_t &inst) const;
  bool canCommitInteger(const warp_inst_t &inst) const;
  bool pendingWrites(unsigned wid) const;
  bool isRtWarpPending(unsigned wid) const;
  void printContents() const;
  const bool islongop(unsigned warp_id, unsigned regnum);

 private:
  void reserveRegister(unsigned wid, unsigned regnum);
  bool canTakeFfmaDestination(unsigned wid, const inst_t &inst,
                              const active_mask_t &mask, unsigned reg) const;
  void traceRegister(const char *event, unsigned wid, unsigned reg,
                     unsigned uid = 0) const;
  bool isRtBlockingInstruction(const inst_t *inst) const;
  int get_sid() const { return m_sid; }

  unsigned m_sid;

  // keeps track of pending writes to registers
  // indexed by warp id, reg_id => pending write count
  std::vector<std::set<unsigned> > reg_table;
  // Register that depend on a long operation (global, local or tex memory)
  std::vector<std::set<unsigned> > longopregs;
  std::vector<bool> m_pending_rt_warps;
  // H: readiness and covered lanes of the existing bounded result owner.
  // UID is V-only identity; it is not a new hardware generation/tag.
  struct ready_result { unsigned uid; active_mask_t lanes; bool ffma_handoff; };
  // At most one older outstanding RF write per destination after a handoff.
  // Its UID refers to the instruction's existing bounded result-path entry.
  std::vector<std::map<unsigned, unsigned> > m_previous_ffma_writer;
  std::vector<std::map<unsigned, ready_result> > m_result_ready;

  // In issue order per warp and register. Outstanding writes still occupy
  // their original pipeline/collector or bounded result-path slots.
  struct int_writer {
    unsigned uid;
    active_mask_t lanes;
    sm_int_op op;
    unsigned long long bypass;
    bool returned;
  };
  using int_writers = std::deque<int_writer>;
  std::vector<std::map<unsigned, int_writers>> m_int_writers;
  unsigned m_int_limit = 0;
  bool canWriteInteger(unsigned wid, unsigned reg, const active_mask_t &mask) const;

  class gpgpu_t *m_gpu;
};

#endif /* SCOREBOARD_H_ */
