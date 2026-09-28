#include "gpu-cache.h"
#include "l1_bank_request_buckets.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char **argv) {
  const bool candidate = argc == 2 && std::strcmp(argv[1], "candidate") == 0;
  setenv("VULKAN_SIM_LSU_L1_BANK_BUCKETS", candidate ? "1" : "0", 1);
  l1d_cache_config config;
  config.l1_banks = 4;
  config.l1_banks_byte_interleaving = 32;
  config.l1_banks_hashing_function = LINEAR_SET_FUNCTION;
  config.l1_latency = 20;
  char layout[] = "S:1:128:512,L:L:s:N:L,A:256:8,16:0,32";
  config.init(layout, FuncCachePreferNone);
  for (unsigned long long base : {0ull, 0x1000ull, 0x100000000ull}) {
    for (unsigned sector = 0; sector < 4; ++sector) {
      for (unsigned offset = 0; offset < 32; ++offset) {
        const new_addr_type address = base + sector * 32 + offset;
        const unsigned expected = candidate ? sector : (address >> 32) & 3;
        if (config.set_bank(address) != expected) {
          std::fprintf(stderr, "FAIL mapping: candidate=%u addr=%llx "
                       "actual=%u expected=%u\n", candidate,
                       static_cast<unsigned long long>(address),
                       config.set_bank(address), expected);
          return 1;
        }
      }
    }
  }
  if (candidate) {
    // Real Cache mapping feeds the exact bank scheduler used by the LSU.
    // Four distinct lines, four banks; preserve one same-bank conflict.
    std::list<new_addr_type> pending = {0x3060, 0x2040, 0x1020, 0x80, 0x0};
    l1_bank_request_buckets<new_addr_type> buckets;
    auto bank_for = [&](new_addr_type addr) { return config.set_bank(addr); };
    buckets.bind(pending, 1, 4, bank_for);
    unsigned mask = 0;
    assert(buckets.issue([&](unsigned bank, new_addr_type addr) {
      assert(bank_for(addr) == bank);
      assert((mask & (1u << bank)) == 0);
      mask |= 1u << bank;
      return true;
    }) == 4);
    assert(mask == 15 && pending.size() == 1 && pending.back() == 0x80);
    buckets.bind(pending, 1, 4, bank_for);
    assert(buckets.issue([](unsigned bank, new_addr_type addr) {
      assert(bank == 0 && addr == 0x80);
      return true;
    }) == 1);
    assert(pending.empty());
  }
  std::puts(candidate ? "PASS: actual Cache mapping + bank bucket integration"
                      : "PASS: default mapping unchanged");
}
