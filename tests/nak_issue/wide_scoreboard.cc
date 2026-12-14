// Exercise the linked simulator's scoreboard with the decoded IDs from one store.
#include "gpgpu-sim/scoreboard.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv) {
  static_assert(MAX_INPUT_VALUES >= 25, "wide image store must fit");
  const unsigned sources = argc - 1;
  if (sources < 2 || sources > MAX_INPUT_VALUES) return 2;
  inst_t store;
  store.incount = sources;
  for (unsigned i = 0; i < sources; ++i) {
    char *end = nullptr;
    const unsigned long id = std::strtoul(argv[i + 1], &end, 10);
    if (*end || !id || id > 255) return 2;
    store.in[i] = id;
  }
  const unsigned last = store.in[sources - 1];
  warp_inst_t writer;
  writer.occupy();
  writer.set_warp_id(0);
  writer.memory_op = no_memory_op;
  writer.outcount = 1;
  writer.out[0] = last;

  Scoreboard scoreboard(0, 1, nullptr);
  active_mask_t lanes(0xff);
  if (scoreboard.checkCollision(0, &store, &lanes)) return 1;
  scoreboard.reserveRegisters(&writer);
  if (!scoreboard.checkCollision(0, &store, &lanes)) return 1;
  store.in[--store.incount] = 0;
  if (scoreboard.checkCollision(0, &store, &lanes)) return 1;
  store.in[store.incount++] = last;
  scoreboard.releaseRegisters(&writer);
  if (scoreboard.checkCollision(0, &store, &lanes)) return 1;
  std::printf("slot=%u scoreboard_id=%u free=pass reserved=stall "
              "first_%u_only=pass released=pass\n", sources - 1, last, sources - 1);
}
