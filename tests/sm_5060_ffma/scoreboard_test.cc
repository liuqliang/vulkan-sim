// Link against the built simulator to exercise its production scoreboard.
#include "../../src/gpgpu-sim/scoreboard.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>

class ffma_fixture : public warp_inst_t {
 public:
  ffma_fixture(unsigned uid, bool eligible = true, unsigned lanes = ~0u) {
    sm_ffma_full_warp_handoff = eligible;
    op = SP_OP;
    memory_op = no_memory_op;
    std::fill_n(in, MAX_INPUT_VALUES, 0);
    std::fill_n(out, MAX_OUTPUT_VALUES, 0);
    in[0] = out[0] = 7;
    incount = outcount = 1;
    pred = ar1 = ar2 = 0;
    m_uid = uid;
    m_warp_id = 0;
    m_warp_active_mask = lanes;
    m_empty = false;
  }
};

int main() {
  setenv("VULKAN_SIM_SM_5060_FFMA_CANDIDATE", "1", 1);
  setenv("VULKAN_SIM_SM_FORWARDING_CANDIDATE", "1", 1);
  unsetenv("ISPASS_SM_RESULT_OBSERVER");

  const active_mask_t full(~0u), partial(0x00ff00ffu);
  Scoreboard board(0, 1, nullptr);
  ffma_fixture old(1), younger(2), third(3);
  board.reserveRegisters(&old);
  assert(board.checkCollision(0, &younger, &full));
  board.markResultReady(old);
  assert(!board.checkCollision(0, &younger, &full));
  assert(board.checkCollision(0, &younger, &partial));

  ffma_fixture unrelated_writer(4);
  unrelated_writer.in[0] = 8;
  assert(board.checkCollision(0, &unrelated_writer, &full));  // WAW without RAW
  ffma_fixture other_or_predicated_op(5, false);
  assert(board.checkCollision(0, &other_or_predicated_op, &full));
  assert(board.readyProducer(0, 7, full) == 1);
  board.reserveRegisters(&younger);
  assert(board.readyProducer(0, 7, full) == 0);
  assert(board.canCommitFfma(old));
  assert(!board.canCommitFfma(younger));
  board.markResultReady(younger);  // RF backpressure: old has yet to commit.
  assert(board.readyProducer(0, 7, full) == 2);
  assert(board.checkCollision(0, &third, &full));
  board.releaseRegisters(&old);
  assert(board.pendingWrites(0) && board.readyProducer(0, 7, full) == 2);
  assert(board.canCommitFfma(younger));
  assert(!board.checkCollision(0, &third, &full));
  board.reserveRegisters(&third);
  board.releaseRegisters(&younger);
  assert(board.readyProducer(0, 7, full) == 0 && board.pendingWrites(0));
  board.markResultReady(third);
  board.releaseRegisters(&third);
  assert(!board.pendingWrites(0));

  for (const auto *producer : {&other_or_predicated_op, &unrelated_writer}) {
    board.reserveRegisters(producer);
    board.markResultReady(*producer);
    assert(board.checkCollision(0, &younger, &full) ==
           !producer->sm_ffma_full_warp_handoff);
    board.releaseRegisters(producer);
  }
  ffma_fixture partial_writer(6, true, 0xff);
  board.reserveRegisters(&partial_writer);
  board.markResultReady(partial_writer);
  assert(board.checkCollision(0, &younger, &full));
  board.releaseRegisters(&partial_writer);
  assert(!board.pendingWrites(0));
}
