#ifndef RTCORE_V05_INSTANCE_FIXED_ROOT_H
#define RTCORE_V05_INSTANCE_FIXED_ROOT_H

#include "rtcore_v05_instance_address_model.h"
#include "rtcore_v05_typed_instance_kernel.h"

namespace rtcore { namespace v05 { namespace instance_fixed_root {

// H: current Mesa builder puts an Internal root immediately after its 64B
// header, including empty and single-leaf BLAS. This is a producer contract,
// not a restriction on the generic typed BLAS API.
static const uint64_t kRootOffset = 64;
static const uint8_t kRootKind = typed_node::kInternalPayloadKind;

inline bool producer_contract(const typed_blas::root_descriptor_v0 &root) {
  return root.valid == 1 && root.as_type == typed_instance::kAsTypeBlas &&
      root.bvh_format_profile_id == typed_blas::kGenRtDerivedProfileId &&
      root.payload_format_id == typed_blas::kGenRtPayloadFormatId &&
      root.root_payload_offset == kRootOffset &&
      root.root_payload_kind == kRootKind;
}

// RAW is the actual returned snapshot, with byte64 normalized to the GPU
// address domain by the M relocation model. No StartNodeAddress, header,
// directory, descriptor read, query slot or extra timing stage is involved.
inline bool bind(uint64_t instance_address, typed_instance::enter_input_v0 *in) {
  if (!in) return false;
  const uint64_t base = instance_address_model::blas_address(
      instance_address, in->raw_instance.raw_bytes);
  // H address validity. Modular relative addition also supports BLAS below
  // the Instance. A complete 64B root must fit in the address domain.
  if (!base || (base & 63) || base > UINT64_MAX - 127) return false;
  // V only: verify the producer and relocation contract against the existing
  // registration. Identity, generation and AS extent remain software checks;
  // they do not allocate hardware fields or create memory traffic.
  if (!producer_contract(in->blas_root_descriptor) ||
      base != in->blas_decode_context.device_base) return false;
  in->blas_decode_context.device_base = base;
  in->blas_root_descriptor.root_payload_offset = kRootOffset;
  in->blas_root_descriptor.root_payload_kind = kRootKind;
  in->blas_root_descriptor.as_type = typed_instance::kAsTypeBlas;
  return true;
}

}}}
#endif
