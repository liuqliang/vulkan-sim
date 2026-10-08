// Test-only interposition of the actual production virtual observers. Forward
// every call unchanged; never load this counting library in performance runs.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

static std::atomic<unsigned long long> calls[8];
#define OBSERVER(symbol, index)                                            \
  extern "C" void symbol(void *unit) {                                    \
    typedef void (*observer)(void *);                                      \
    static observer original =                                            \
        reinterpret_cast<observer>(dlsym(RTLD_NEXT, #symbol));              \
    if (!original) std::abort();                                           \
    calls[index].fetch_add(1, std::memory_order_relaxed);                   \
    original(unit);                                                        \
  }
OBSERVER(_ZN7sp_unit24active_lanes_in_pipelineEv, 0)
OBSERVER(_ZN7dp_unit24active_lanes_in_pipelineEv, 1)
OBSERVER(_ZN8int_unit24active_lanes_in_pipelineEv, 2)
OBSERVER(_ZN3sfu24active_lanes_in_pipelineEv, 3)
OBSERVER(_ZN11tensor_core24active_lanes_in_pipelineEv, 4)
OBSERVER(_ZN16specialized_unit24active_lanes_in_pipelineEv, 5)
OBSERVER(_ZN9ldst_unit24active_lanes_in_pipelineEv, 6)
OBSERVER(_ZN7rt_unit24active_lanes_in_pipelineEv, 7)
#undef OBSERVER

__attribute__((destructor)) static void report() {
  const char *path = std::getenv("LANE_OBSERVER_TEST_OUTPUT");
  if (!path) return;
  FILE *output = std::fopen(path, "w");
  if (!output) std::abort();
  std::fputs("{\"schema\":1,\"calls\":[", output);
  for (unsigned i = 0; i < 8; ++i)
    std::fprintf(output, "%s%llu", i ? "," : "", calls[i].load());
  std::fputs("]}\n", output);
  if (std::fclose(output)) std::abort();
}
