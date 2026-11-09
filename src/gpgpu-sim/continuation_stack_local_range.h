#ifndef CONTINUATION_STACK_LOCAL_RANGE_H
#define CONTINUATION_STACK_LOCAL_RANGE_H
#include <cstdint>
#include <cstdlib>
// V/M object classification, no hardware address-range table.
inline bool ispass_stack_range(uint64_t base,uint64_t capacity,
                               uint64_t address,uint64_t bytes) {
  if (!bytes || !capacity) return false;
  if (base>~uint64_t{0}-capacity || address>~uint64_t{0}-bytes) std::abort();
  const uint64_t end=address+bytes,limit=base+capacity;
  if(address>=limit || end<=base)return false;
  if(address<base || end>limit)std::abort();
  return true;
}
#endif
