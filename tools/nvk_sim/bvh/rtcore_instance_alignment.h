/* Physical placement candidate. ChildSize is a stride in 64B blocks,
 * including any gap before the following sibling; it is not the RAW length. */
#ifndef RTCORE_INSTANCE_ALIGNMENT_H
#define RTCORE_INSTANCE_ALIGNMENT_H
#include <stdint.h>
static inline unsigned rt_align_instance_children(uint64_t start,
    const uint32_t types[6], uint32_t sizes[6], unsigned count,
    unsigned instance_type)
{
   unsigned leading = 0;
   uint64_t cursor = start;
   for (unsigned i = 0; i < count; ++i) {
      if (types[i] == instance_type && (cursor & 127)) {
         if (i == 0) leading = 64;
         else ++sizes[i-1];
         cursor += 64;
      }
      cursor += sizes[i] * 64;
   }
   return leading;
}
#endif
