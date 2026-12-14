#ifndef VSIM_NIR_RT_H
#define VSIM_NIR_RT_H

#include "nak.h"
#include "nir.h"

/* The continuation footer reserves seven bits for a NIR call site. */
typedef struct {
  unsigned attr_bytes, call_count, record_bytes;
  int payload_extent[128];
} vsim_rt_interface;

bool vsim_nir_lower_rt(nir_shader *nir, vsim_rt_interface *iface);
bool nak_vsim_compile_rt_part(nir_shader *nir, const struct nak_compiler *nak);

#endif
