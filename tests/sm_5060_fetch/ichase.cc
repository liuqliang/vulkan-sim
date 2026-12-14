// Steady-state, loop-only SM120 driver. No measurement or measured issue
// order is input. The same frontend is used by shader_core_ctx.
#include <algorithm>
#include <cassert>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <tuple>
#include <vector>

#include "sm_5060_fetch.h"

namespace {
struct instruction {
  unsigned pc, next, stall;
};
struct stream {
  std::vector<instruction> code;
  unsigned id = 0, ip = 0, iteration = 0;
  uint64_t eligible = 0, begin = 0, end = 0;
  unsigned hits = 0, fills = 0, merged = 0;
};
using key = std::tuple<unsigned, unsigned, unsigned>;
using program = std::vector<stream>;

void run(key k, program warps, const char *mode, unsigned lines, unsigned subs,
         bool retry = true, unsigned delay = 0) {
  const unsigned second = std::get<0>(k), offset = std::get<1>(k),
                 blocks = std::get<2>(k);
  sm_5060_fetch::frontend f;
  f.configure(5, subs, lines, retry);
  const unsigned warm = 2, reps = 64;
  for (auto &w : warps) {
    if (w.id) w.eligible = delay;
    if (!w.eligible) f.request(w.id, w.code[0].pc, 0);
  }
  // The chains execute concurrently. Allow one issue per subcore per
  // cycle, rotating priority after a successful issue on a shared port.
  unsigned turn = 0, finished = 0;
  for (uint64_t now = 0; finished < warps.size(); ++now) {
    assert(now < 1000000);
    unsigned busy = 0;
    const unsigned first = turn;
    for (unsigned i = 0; i < warps.size(); ++i) {
      unsigned index = (i + first) % warps.size();
      stream &w = warps[index];
      // Keep issue ports fixed even when changing the L0 sharing domain.
      const unsigned port = 1u << (w.id % 4);
      if (w.end || w.eligible > now || (busy & port)) continue;
      const instruction &op = w.code[w.ip];
      const auto &t = f.request(w.id, op.pc, now);
      if (t.ready > now) continue;
      if (w.ip == 0 && w.iteration == warm) w.begin = now;
      if (w.ip == 0 && w.iteration == warm + reps) {
        w.end = now;
        ++finished;
        f.release(w.id);
        continue;
      }
      if (w.iteration >= warm) {
        using sm_5060_fetch::path;
        w.hits += t.source == path::hit;
        w.fills += t.source == path::forwarded;
        w.merged += t.source == path::merged;
      }
      busy |= port;
      turn = (index + 1) % warps.size();
      f.issued(w.id, 16, op.next, now);
      w.eligible = now + std::max(1u, op.stall);
      if (++w.ip == w.code.size()) {
        w.ip = 0;
        ++w.iteration;
      }
      assert(w.code[w.ip].pc == op.next);
    }
  }
  for (const auto &w : warps) {
    assert(w.hits + w.fills + w.merged == reps * (blocks + 2));
    std::cout << mode << ',' << second << ',' << offset << ',' << blocks << ','
              << (w.id ? 'B' : 'A') << ',' << std::fixed << std::setprecision(6)
              << (w.end - w.begin) / double(reps * (blocks + 1)) << ','
              << w.hits << ',' << w.fills << ',' << w.merged << '\n';
  }
}
}  // namespace

int main() {
  std::map<key, program> cases;
  std::string line;
  std::getline(std::cin, line);
  while (std::getline(std::cin, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream input(line);
    unsigned second, offset, blocks, step, pc, next, stall;
    char chain;
    if (!(input >> second >> offset >> blocks >> chain >> step >> std::hex >>
          pc >> next >> std::dec >> stall))
      return 2;
    auto &p = cases[key(second, offset, blocks)];
    p.resize(second ? 2 : 1);
    stream &w = p.at(chain - 'A');
    w.id = chain == 'A' ? 0 : second;
    assert(step == w.code.size());
    w.code.push_back({pc, next, stall});
  }
  std::cout << "mode,second,offset,blocks,chain,cycles,hits,forwards,merges\n";
  for (const auto &item : cases) {
    const auto &k = item.first;
    run(k, item.second, "model", 36, 4);
    run(k, item.second, "small", 32, 4);
    run(k, item.second, "expanded", 40, 4);
    run(k, item.second, "large", 128, 4);
    run(k, item.second, "private", 36, 5);
    run(k, item.second, "shared", 36, 1);
    run(k, item.second, "no_retry", 36, 4, false);
    if (std::get<0>(k) == 4) {
      for (unsigned d = 0; d < 32; ++d)
        run(k, item.second, ("phase_" + std::to_string(d)).c_str(), 36, 4, true,
            d);
    }
  }
}
