// Exercise the production scoreboard and its interaction with the ordinary path.
#include "../../src/gpgpu-sim/scoreboard.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>

struct fixture : warp_inst_t {
  fixture(unsigned id, sm_int_op kind, unsigned src, unsigned dst,
          unsigned lanes, unsigned long long issued = 0) {
    sm_int = kind;
    op = INTP_OP;
    memory_op = no_memory_op;
    std::fill_n(in, MAX_INPUT_VALUES, 0);
    std::fill_n(out, MAX_OUTPUT_VALUES, 0);
    std::fill_n(arch_reg.src, MAX_REG_OPERANDS, -1);
    in[0] = src;
    arch_reg.src[0] = src;
    out[0] = dst;
    incount = outcount = 1;
    pred = ar1 = ar2 = 0;
    m_uid = id;
    m_warp_id = 0;
    m_warp_active_mask = lanes;
    issue_cycle = issued;
    m_empty = false;
  }
};

int main() {
  setenv("VULKAN_SIM_SM_5060_INT_CANDIDATE", "1", 1);
  setenv("VULKAN_SIM_SM_FORWARDING_CANDIDATE", "1", 1);
  setenv("VULKAN_SIM_SM_RESULT_SLOTS", "3", 1);
  unsetenv("ISPASS_SM_RESULT_OBSERVER");
  unsetenv("VULKAN_SIM_SM_5060_INT_TRACE");
  const active_mask_t full(~0u), partial(0x55555555), one(1), other(2);
  const auto m = sm_int_op::imad, a = sm_int_op::add;
  for (auto producer : {m, a}) {
    for (auto consumer : {m, a}) {
      for (auto mask : {full, partial, one}) {
        Scoreboard board(0, 1, nullptr);
        const unsigned bits = mask.to_ulong();
        fixture first(1, producer, 7, 7, bits, 10);
        fixture next(2, consumer, 7, 7, bits);
        fixture distinct(3, consumer, 7, 8, bits);
        fixture normal(4, sm_int_op::none, 7, 8, bits);
        board.reserveRegisters(&first);
        assert(board.checkCollision(0, &next, &mask, 100));  // no credit yet
        board.acceptInteger(first, 13);
        const unsigned t = producer == consumer ? 14 : 15;
        assert(board.checkCollision(0, &next, &mask, t-1));
        assert(board.checkCollision(0, &distinct, &mask, t-1));
        assert(!board.checkCollision(0, &next, &mask, t));
        assert(!board.checkCollision(0, &distinct, &one, t));
        assert(board.checkCollision(0, &normal, &mask, t));
        if (mask != full) {
          assert(board.checkCollision(0, &next, &full, t));
          assert(board.checkCollision(0, &distinct, &other, t));
        }
        if (mask != one) assert(board.checkCollision(0, &next, &one, t));
        board.markResultReady(first);
        assert(!board.checkCollision(0, &normal, &mask, t+10));
        board.releaseRegisters(&first);
        assert(!board.pendingWrites(0));
      }
    }
  }
  // Three blind writers to the same destination. The newest one shadows
  // older ready values even when its own execution has not been accepted.
  Scoreboard board(0, 1, nullptr);
  fixture first(1,m,8,7,~0u), next(2,m,8,7,~0u,2), third(3,m,8,7,~0u,4);
  fixture fourth(4,m,8,7,~0u,6), reader(5,m,7,9,~0u);
  board.reserveRegisters(&first);
  assert(!board.checkCollision(0,&next,&full,2));
  board.reserveRegisters(&next);
  assert(!board.canDispatchInteger(next));
  board.acceptInteger(first,3);
  assert(board.canDispatchInteger(next));
  board.acceptInteger(next,5);
  assert(board.readyProducer(0,7,full,m,6)==2);
  board.reserveRegisters(&third);
  assert(board.checkCollision(0,&fourth,&full,6));  // finite capacity
  board.markResultReady(first);
  assert(board.checkCollision(0,&reader,&full,10));
  board.acceptInteger(third,10);  // three extra stalls
  assert(board.checkCollision(0,&reader,&full,10));
  assert(board.readyProducer(0,7,full,m,11)==3);
  board.markResultReady(third);
  board.markResultReady(next);
  assert(board.canCommitInteger(first) && !board.canCommitInteger(next));
  board.releaseRegisters(&first);
  assert(board.canCommitInteger(next) && !board.canCommitInteger(third));
  assert(board.pendingWrites(0) && board.readyProducer(0,7,full)==3);
  board.releaseRegisters(&next);
  assert(board.pendingWrites(0) && board.canCommitInteger(third));
  board.releaseRegisters(&third);
  assert(!board.pendingWrites(0));
  fixture normal(6,sm_int_op::none,8,7,~0u);
  board.reserveRegisters(&normal);
  board.markResultReady(normal);
  assert(board.checkCollision(0,&next,&full,100));
  board.releaseRegisters(&normal);
  assert(!board.pendingWrites(0));
}
