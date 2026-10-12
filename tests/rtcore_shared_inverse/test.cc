#include "rtcore_v05_private_state_352_live_bridge.h"
#include "rtcore_backend_v1_field_plan.h"
#include "rtcore_v05_private_storage_profile.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
namespace p=rtcore::v05::private_state_352;
namespace b=p::live_bridge;
namespace op=rtcore::v05::private_state_384::operand_plan;
static p::launch_input_v1 launch() {
  p::launch_input_v1 x{};
  x.ray.direction[0]=0.5f;x.ray.direction[1]=-0.25f;x.ray.direction[2]=1;
  x.inverse_direction[0]=2;x.inverse_direction[1]=-4;x.inverse_direction[2]=1;
  x.ray.t_min=0.01f;x.ray.t_max=100;
  x.tlas_context.as_object_id=0x100;x.tlas_context.device_base=0x100000;
  x.tlas_context.device_range_bytes=0x20000;x.tlas_context.as_object_generation=7;
  x.tlas_context.as_type=1;x.tlas_context.cull_mask=0xff;
  x.tlas_build_generation=13;return x;
}
static b::read_input_v1 input(uint32_t profile) {
  b::read_input_v1 x{};x.private_layout_profile_id=profile;
  x.owner.request_identity=17;x.owner.generation=19;
  x.private_slot_base_address=0x2000;x.operation_sequence=1;
  x.bvh_format_profile_id=p::kGenRtBvhFormatProfileId;x.reservation_generation=1;
  x.storage_profile=rtcore::v05::private_storage::kProfileGeneration2Shared352;
  x.consumer=op::kConsumerNode;x.operation=op::kOperationDefault;
  x.destination=RTCORE_MEMORY_DESTINATION_TARGET_QUEUE_FILL;x.memory_op_seq_base=1;
  return x;
}
static void collect(const p::image_v1 &image,b::read_request_plan_v1 &plan) {
  // Reverse order and check the last missing response prevents materialization.
  for (int i=plan.request_count-1;i>=0;--i) {
    b::materialized_projection_v1 out{};
    assert(b::materialize(plan.collector,&out)==b::kStatusIncompleteResponses);
    const auto &r=plan.requests[i];
    assert(b::accept_read_response_bytes(r,image.bytes+r.aligned_32b_addr-0x2000,32,&plan.collector)==b::kStatusOk);
  }
}
int main() {
  using namespace rtcore::backend_v1;
  for (unsigned bit=0;bit<32;++bit) {
    assert(shared_inverse_fields(64,1u<<bit)==(bit>=20 && bit<24 ? field_bit(FieldParent) : 0));
    assert(shared_inverse_fields(96,1u<<bit)==(bit>=12 && bit<24 ? field_bit(FieldRay) : bit>=24 ? field_bit(FieldParent) : 0));
  }
  result_field_plan::packets packets{};
  packets[0].valid=true;packets[0].consumer=FieldMemory;packets[0].fields=field_bit(FieldRay);
  packets[1].valid=true;packets[1].consumer=FieldMemory;packets[1].fields=shared_inverse_fields(64,0xffffffffu);
  packets[2].valid=true;packets[2].consumer=FieldMemory;packets[2].fields=shared_inverse_fields(96,0xffffffffu);
  result_field_plan lifetime;
  assert(lifetime.begin(packets,7,1)==protocol_status::ok);
  assert(lifetime.capture(0,2)==protocol_status::ok);
  assert(lifetime.live_fields()==(field_bit(FieldRay)|field_bit(FieldParent)));
  assert(lifetime.capture(2,3)==protocol_status::ok);
  assert(lifetime.live_fields()==field_bit(FieldParent));
  assert(lifetime.finish(3)==protocol_status::not_ready);
  assert(lifetime.capture(1,4)==protocol_status::ok && lifetime.live_fields()==0);
  assert(lifetime.finish(5)==protocol_status::ok);
  auto x=launch();p::request_control_v1 c{};c.request_identity=17;c.request_generation=19;
  p::image_v1 old{},image{};p::launch_write_plan_v1 writes{};
  assert(p::initialize_new_launch_image(p::kPrivateLayoutProfileId,p::kGenRtBvhFormatProfileId,x,&old,&c,&writes)==p::kStatusOk);
  assert(p::initialize_new_launch_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,x,&image,&c,&writes)==p::kStatusOk);
  assert(sizeof(image)==352 && writes.write_count==4);
  for (unsigned i=0;i<352;++i) if(i<0x6c || i>=0x78) assert(old.bytes[i]==image.bytes[i]);
  p::persistent_state_v1 state{};
  assert(p::decode_image(p::kPrivateLayoutProfileId,p::kGenRtBvhFormatProfileId,image,c,&state)==p::kStatusInvalidReservedBits);
  assert(p::decode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,image,c,&state)==p::kStatusOk);
  assert(!std::memcmp(state.inverse_direction,x.inverse_direction,12));
  // Saved TLAS inverse survives a committed-hit update in the same P2 sector.
  c.parent_restore_valid=1;state.parent_restore.ray=x.ray;state.parent_restore.tlas_context=x.tlas_context;
  std::memcpy(state.parent_restore.inverse_direction,x.inverse_direction,12);
  state.committed_hot.valid=1;state.committed_hot.hit_t=4;
  assert(p::encode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,state,c,&image)==p::kStatusOk);
  p::persistent_state_v1 round{};
  assert(p::decode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,image,c,&round)==p::kStatusOk);
  assert(!std::memcmp(round.parent_restore.inverse_direction,x.inverse_direction,12));
  b::read_request_plan_v1 plan{};
  assert(b::prepare_read_requests(input(0),&plan)==b::kStatusOk && plan.request_count==3);
  assert(b::prepare_read_requests(input(p::kInverseLayoutProfileId),&plan)==b::kStatusOk && plan.request_count==4);
  auto bad=plan.requests[0];bad.v05_private_state_384_read.private_layout_profile_id=p::kPrivateLayoutProfileId;
  assert(b::accept_read_response_bytes(bad,image.bytes,32,&plan.collector)==b::kStatusMalformedTransport);
  collect(image,plan);b::materialized_projection_v1 out{};
  assert(b::materialize(plan.collector,&out)==b::kStatusOk);
  assert(!std::memcmp(out.root.mutable_ray.inverse_direction,x.inverse_direction,12));
  assert(b::accept_read_response_bytes(plan.requests[0],image.bytes,32,&plan.collector)!=b::kStatusOk);
  // Prove the decoder reads stored bytes, rather than deriving them from direction.
  float sentinel=7.25f;std::memcpy(image.bytes+p::kInverseOffset,&sentinel,4);
  assert(b::prepare_read_requests(input(p::kInverseLayoutProfileId),&plan)==b::kStatusOk);
  collect(image,plan);assert(b::materialize(plan.collector,&out)==b::kStatusOk);
  assert(out.root.mutable_ray.inverse_direction[0]==sentinel);
  c.parent_restore_valid=0;
  assert(p::decode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,image,c,&round)==p::kStatusInvalidPersistentState);
  assert(p::encode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,state,c,&image)==p::kStatusOk);
  assert(p::decode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,image,c,&round)==p::kStatusOk);
  float nan=std::numeric_limits<float>::quiet_NaN();std::memcpy(image.bytes+p::kInverseOffset,&nan,4);
  assert(p::decode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,image,c,&round)==p::kStatusInvalidPersistentState);
  const auto before=image;
  state.inverse_direction[0]=nan;
  assert(p::encode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,state,c,&image)==p::kStatusInvalidPersistentState);
  assert(!std::memcmp(&before,&image,sizeof(image)));
  // Signed zero directions retain the numerical producer's finite clamp values.
  x.ray.direction[0]=0.0f;x.ray.direction[1]=-0.0f;
  x.inverse_direction[0]=std::ldexp(1.0f,80);x.inverse_direction[1]=-std::ldexp(1.0f,80);
  assert(p::initialize_new_launch_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,x,&image,&c,&writes)==p::kStatusOk);
  assert(p::decode_image(p::kInverseLayoutProfileId,p::kGenRtBvhFormatProfileId,image,c,&round)==p::kStatusOk);
  assert(!std::memcmp(round.inverse_direction,x.inverse_direction,12));
  assert(b::prepare_read_requests(input(0xdead),&plan)!=b::kStatusOk);
  std::puts("SHARED_INVERSE_PASS explicit_encoding old_isolation stored_payload parent_retention OOO_missing_duplicate");
}
