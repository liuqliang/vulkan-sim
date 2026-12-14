#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>

#include "sm_5060_fetch.h"
#include "sm_5060_fetch_layout.h"

int main(int argc, char **argv) {
  assert(argc == 2);  // path to a temporary file
  {
    std::ofstream map(argv[1]);
    // A fused operation, a fallthrough and a taken branch.
    map << "shot\n0 100000000 0\n8 100000000 20 branch 11\n"
           "10 100000020 10 fallthrough_sync 5\n18 100000440 10 join_sync 2\n";
    assert(map.good());
  }
  sm_5060_fetch::instruction_layout layout;
  assert(!layout.enabled());
  assert(layout.address(19, 64) == 64 && layout.span(19, 64, 8) == 8);
  layout.load(argv[1], 5);
  layout.bind(0, "shot", 64);
  layout.bind(4, "shot", 1024);
  layout.bind(1, "other", 0);
  assert(layout.address(1, 64) == 64 && layout.span(1, 64, 8) == 8);
  assert(layout.address(0, 64) == layout.address(4, 1024));
  assert(layout.address(0, 64) == 0x100000000ULL);
  assert(layout.span(0, 64, 8) == 0 && layout.span(0, 72, 8) == 32);
  using sm_5060_simt::marker;
  assert(layout.control(0, 64).kind == marker::none);
  assert(layout.control(0, 72).kind == marker::branch && layout.control(0, 72).wait == 11);
  assert(layout.control(4, 1040).kind == marker::fallthrough_sync);
  assert(layout.control(4, 1048).kind == marker::join_sync && layout.control(4, 1048).wait == 2);
  assert(layout.control(1, 72).kind == marker::none);

  sm_5060_fetch::frontend f;
  f.configure(5);
  f.request(0, layout.address(0, 64), 0);
  for (unsigned i = 0; i < 3; ++i) {
    unsigned pc = 64 + 8 * i;
    const auto &t = f.request(0, layout.address(0, pc), 23 + i);
    assert(t.ready <= 23 + i);
    if (i) assert(t.source == sm_5060_fetch::path::sequential);
    f.issued(0, layout.span(0, pc, 8), layout.address(0, pc + 8), 23 + i);
  }
  const auto &jump = f.request(0, layout.address(0, 88), 50);
  assert(jump.source == sm_5060_fetch::path::forwarded && jump.ready == 50);
  f.release(0);
  layout.bind(0, "unmapped", 64);
  assert(layout.address(0, 88) == 88 && layout.span(0, 88, 8) == 8);
  assert(layout.address(4, 1048) == 0x100000440ULL);
  std::puts("PASS static instruction layout, folded ops, redirects and slot reuse");
}
