/* Candidate BVH6 embedded Parent32 ABI. Keep Mesa/Simulator copies identical.
 * H: 28-bit AS-relative 64B block, 3-bit child slot, root flag.
 * V: environment selection and header marker; no hardware generation fields.
 */
#ifndef RTCORE_BVH_PARENT32_H
#define RTCORE_BVH_PARENT32_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define RT_PARENT32_MAGIC UINT32_C(0x31525042)
static inline int rt_parent32_enabled(void) {
  const char *v = getenv("VULKAN_SIM_RTCORE_BVH_PARENT32");
  return v && strcmp(v, "1") == 0;
}
static inline uint32_t rt_parent32_get(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1]<<8) |
         ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}
static inline void rt_parent32_put(uint8_t *p, uint32_t v) {
  for (unsigned i=0;i<4;i++) p[i]=(uint8_t)(v>>(8*i));
}
static inline unsigned rt_parent32_offset(unsigned kind) {
  return kind==0 ? 16 : kind==1 ? 8 : kind==3 ? 16 : kind==4 ? 52 : UINT32_MAX;
}
static inline int rt_parent32_encode(uint64_t parent, unsigned slot,
                                     int root, uint32_t *out) {
  if (!out || (parent&63) || parent >= (UINT64_C(1)<<34) ||
      slot>=6 || (root && (parent || slot))) return 0;
  *out = root ? UINT32_C(0x80000000) :
         (uint32_t)(parent>>6) | ((uint32_t)slot<<28);
  return root || parent!=0;
}
static inline int rt_parent32_decode(uint32_t v, uint64_t *parent,
                                     uint8_t *slot, uint8_t *root) {
  *root=(uint8_t)(v>>31); *slot=(uint8_t)((v>>28)&7);
  *parent=(uint64_t)(v&UINT32_C(0x0fffffff))<<6;
  return *root ? v==UINT32_C(0x80000000) : *parent!=0 && *slot<6;
}
/* Repack the existing builder's internal header, preserving bounds byte28+. */
static inline void rt_parent32_repack_node(uint8_t *p, uint32_t parent) {
  uint32_t control=0;
  uint8_t ex=p[18],ey=p[19],ez=p[20],mask=p[21];
  for(unsigned i=0;i<6;i++) {
    uint8_t info=p[22+i];
    control |= (uint32_t)(info&31)<<(5*i);
  }
  rt_parent32_put(p+16,parent);
  p[20]=ex;p[21]=ey;p[22]=ez;p[23]=mask;
  rt_parent32_put(p+24,control);
}
static inline uint8_t rt_parent32_child(const uint8_t *p,unsigned i) {
  return (uint8_t)((rt_parent32_get(p+24)>>(5*i))&31);
}
/* M-only compatibility projection; Parent is consumed separately from RAW. */
static inline void rt_parent32_node_legacy(const uint8_t *p,uint8_t *out) {
  memcpy(out,p,64);
  out[16]=out[17]=0;
  out[18]=p[20];out[19]=p[21];out[20]=p[22];out[21]=p[23];
  for(unsigned i=0;i<6;i++)out[22+i]=rt_parent32_child(p,i);
}
#endif

