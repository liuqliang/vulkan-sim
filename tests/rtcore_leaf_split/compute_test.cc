#include "rtcore_v05_primitive_timing_driver.h"
#include "rtcore_v05_canonical_ray.h"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <memory>
namespace q=rtcore::v05::fetch_target;
namespace n=rtcore::v05::typed_node;
namespace p=rtcore::v05::primitive_timing;
namespace timing=rtcore::v05::timing_driver;
namespace owner=rtcore::v05::request_owner;
static void u32(uint8_t *dst,uint32_t v){std::memcpy(dst,&v,4);}
struct test_context { unsigned cycle = 0; bool post = false; bool carrier = false; p::state_v0 *triangle = nullptr; p::state_v0 *procedural = nullptr; };
static bool captured(const rtcore::v05::private_frontier::owner_binding_v0 &o, uint32_t seq, uint64_t *cycle, void *opaque) {
  const auto &context = *static_cast<test_context *>(opaque);
  *cycle = o.lane_id == 0 ? 72 : o.lane_id == 1 ? 12 : o.lane_id == 2 ? 140 : 17;
  if(context.carrier && context.cycle >= *cycle) {
    auto *state = (o.lane_id%2) ? context.procedural : context.triangle;
    const auto *first=p::memory_result(*state,0,o,seq,0);
    const auto *second=p::memory_result(*state,0,o,seq,1);
    assert(first && second && first[0]==0xa5 && second[31]==0x5a);
    assert(p::capture_memory_result(state,0,o,seq,1));
    assert(!p::capture_memory_result(state,0,o,seq,1));
    assert(p::memory_result(*state,0,o,seq,0));
    assert(p::capture_memory_result(state,0,o,seq,0));
    assert(p::private_result(*state,0,o,seq));
    assert(p::capture_private_result(state,0,o,seq));
    assert(!p::private_result(*state,0,o,seq));
  }
  return context.cycle >= *cycle;
}
static p::result_sink_kind sink(p::completed_receipt_v0 *r,timing::state_v0 *,void *opaque) {
  const auto &context = *static_cast<test_context *>(opaque);
  if (r->operation_packet.target_reference.payload_kind==n::kProceduralPayloadKind)
    assert(r->typed_result.result_kind==rtcore::v05::typed_primitive::kRouteResultIntersectionBoundary);
  if(r->operation_packet.target_reference.payload_kind==n::kQuadPayloadKind && (!context.post || context.cycle < 68)) return p::kResultSinkBackpressure;
  if(context.carrier) {
    auto *state=r->operation_packet.target_reference.payload_kind==n::kQuadPayloadKind ? context.triangle : context.procedural;
    uint8_t bytes[2][32];std::memset(bytes[0],0xa5,32);std::memset(bytes[1],0x5a,32);
    rtcore::v05::private_state_139::image_v1 image{}; uint8_t slot=255;
    assert(p::store_final_result(state,r->operation_packet.owner,r->producer_operation_seq,&image,bytes,2,&slot));
    assert(slot==0 && !p::store_final_result(state,r->operation_packet.owner,r->producer_operation_seq,&image,bytes,2,&slot));
    assert(!p::memory_result(*state,slot,r->operation_packet.owner,r->producer_operation_seq,0));
    std::memset(bytes,0,sizeof(bytes)); // Local registers, not this temporary, must own the data.
  }
  return p::kResultSinkAccepted;
}
int main(int argc, char **){
  test_context context; context.post = argc > 1; context.carrier = argc > 3; const bool burst = argc > 2; const bool gate = argc > 4;
  auto control=std::unique_ptr<timing::state_v0>(new timing::state_v0);
  timing::initialize(control.get());
  owner::warp_identity_v0 identity{};identity.owner_hw_sid=3;identity.warp_uid=10;identity.warp_id=1;identity.active_mask=burst?15:3;
  timing::new_submit_plan_v0 plan{};
  assert(timing::prepare_new_submit(*control,identity,&plan)==timing::kStatusOk);
  assert(timing::commit_new_submit(control.get(),plan)==timing::kStatusOk);
  auto target=std::unique_ptr<q::engine_state_v0>(new q::engine_state_v0);
  q::config_v0 config{};config.node_capacity=config.node_reservation_width=1;
  config.instance_capacity=config.instance_reservation_width=1;
  config.primitive_capacity=16;config.primitive_reservation_width=1;
  config.triangle_capacity=config.procedural_capacity=8;
  assert(q::initialize(target.get(),config)==q::kStatusOk);
  for(unsigned lane=0;lane<(burst?4u:2u);++lane){
    q::reservation_input_v0 in{};in.owner=owner::make_private_frontier_owner(plan.owner_plan.lane_bindings[lane]);
    assert(timing::allocate_target_operation(control.get(),plan.owner_plan.lane_bindings[lane],&in.target_operation_seq)==timing::kStatusOk);
    in.target_kind=q::kTargetPrimitive;in.raw_payload_base_address=0x8100+lane*64;in.raw_payload_bytes=64;
    in.target_reference.payload_kind=(lane%2)?n::kProceduralPayloadKind:n::kQuadPayloadKind;
    in.target_reference.payload_byte_count=64;in.target_reference.level=n::kLevelBlas;
    in.target_reference.source_kind=q::kTargetReferenceSelectedFetchCompatibilityAdapter;in.target_reference.proxy_delegated=1;
    in.required_operand_mask=q::kOperandTargetReferenceValid|q::kOperandRawPayloadValid|q::kOperandRayPolicyValid;
    in.forwarded_operand_mask=q::kOperandRayPolicyValid;
    in.forwarded_ray_policy.cull_mask=255;
    q::reservation_receipt_v0 receipt{};
    assert(q::try_reserve(target.get(),in,lane/2,&receipt)==q::kStatusOk);
    auto &m=target->primitive_slots[receipt.slot_index].metadata;
    auto &operands=m.private_state_384_root_projection;
    auto &ray=operands.mutable_ray;ray.origin[0]=ray.origin[1]=0.25f;ray.origin[2]=-1;ray.direction[2]=1;
    ray.t_max=10;for(unsigned i=0;i<3;++i)ray.inverse_direction[i]=rtcore::v05::canonical_ray::inverse_direction(ray.direction[i]);
    auto &as=operands.decode_context;as.bvh_format_profile_id=rtcore::v05::typed_primitive::kGenRtDerivedProfileId;
    as.as_object.object_id=0x77;as.as_object.generation=3;as.as_object.as_type=rtcore::v05::typed_blas::kAsTypeBlas;
    as.device_base=0x8000;as.device_range_bytes=0x1000;
    m.private_state_384_current_instance_projection.instance_metadata_ref=0x1400;
    uint8_t raw[64]{};u32(raw,7u|(0xffu<<24));u32(raw+4,9u|((lane%2)?(1u<<29):0));
    u32(raw+8,(lane%2)?1:17);u32(raw+12,(lane%2)?19:1u<<22);
    if(!(lane%2)){const float vertices[4][3]={{0,0,0},{1,0,0},{0,1,0},{0,0,0}};std::memcpy(raw+16,vertices,sizeof(vertices));}
    assert(q::fill_raw_payload(target.get(),receipt,raw,64)==q::kStatusOk);
  }
  p::config_v0 cfg{};cfg.primitive_unit_count=cfg.primitive_issue_width=cfg.primitive_batch_width=cfg.primitive_batch_interval=1;
  cfg.elastic_pipeline=cfg.pipeline_capacity=1;cfg.primitive_initiation_interval=65;cfg.primitive_first_batch_latency=63;
  cfg.physical_payload_kind=n::kQuadPayloadKind; cfg.post_capacity = context.post ? 1 : 0;
  auto triangle=std::unique_ptr<p::state_v0>(new p::state_v0);
  auto procedural=std::unique_ptr<p::state_v0>(new p::state_v0);
  assert(p::initialize(triangle.get(),cfg)==p::kStatusOk);
  cfg.physical_payload_kind=n::kProceduralPayloadKind;cfg.primitive_first_batch_latency=cfg.primitive_initiation_interval=1;
  assert(p::initialize(procedural.get(),cfg)==p::kStatusOk);
  context.triangle=triangle.get();context.procedural=procedural.get();
  p::result_sink_v0 callback{};callback.accept=sink; callback.payload_captured=captured; callback.context=&context; p::cycle_result_v0 t{},r{};
  p::pipeline_entry_v0 held{};
  for(unsigned c=0;c<=(burst?150u:75u);++c){
    context.cycle=c;
    assert(p::service_cycle(triangle.get(),target.get(),control.get(),c,&callback,&t)==p::kStatusOk);
    q::operation_packet_v0 before{};
    if(gate && c<5) assert(q::peek_ready_leaf(*target,n::kProceduralPayloadKind,&before)==q::kStatusOk);
    assert(p::service_cycle(procedural.get(),target.get(),control.get(),c,&callback,&r,gate && c<5)==p::kStatusOk);
    if(gate && c<5) {
      q::operation_packet_v0 after{};
      assert(q::peek_ready_leaf(*target,n::kProceduralPayloadKind,&after)==q::kStatusOk);
      assert(!std::memcmp(&before,&after,sizeof(before)) && r.issued_count==0 && procedural->total_operator_invocations==0);
    }
    if(gate && c==5) assert(r.issued_count==1 && p::executing_unit_count(*triangle)==1 && p::executing_unit_count(*procedural)==1);
    if(c==0)assert(t.issued_count==1&&r.issued_count==(gate?0:1));
    if (!context.post && c==1) assert(r.captured_result_count==1&&t.captured_result_count==0);
    if (context.post) {
      if (c==(gate?6u:1u)) assert(p::active_unit_count(*procedural)==0 && p::active_post_count(*procedural)==1 && r.captured_result_count==0);
      if (c==(gate?7u:2u)) assert(r.captured_result_count==1 && p::active_post_count(*procedural)==1);
      if (c>(gate?7u:2u) && c<12) assert(p::active_post_count(*procedural)==1 && procedural->total_post_releases==0);
      if (c==12) assert(p::active_post_count(*procedural)==0 && procedural->total_post_releases==1);
      if (c==63) { assert(p::active_unit_count(*triangle)==0 && p::active_post_count(*triangle)==1); held=triangle->posts[0].value; }
      if (c>63 && c<68) assert(std::memcmp(&held,&triangle->posts[0].value,sizeof(held))==0 && t.captured_result_count==0);
      if (c==68) assert(t.captured_result_count==1 && p::active_post_count(*triangle)==1);
      if (c==72) assert(p::active_post_count(*triangle)==0 && triangle->total_post_releases==1);
    }
  }
  assert(triangle->total_issued==(burst?2u:1u)&&procedural->total_issued==(burst?2u:1u));
  assert(p::active_unit_count(*triangle)==(context.post?0:1)&&p::active_unit_count(*procedural)==0);
  if(burst) {
    // The directed refusal shifts first issue by five cycles, shortening the
    // first post's wait until the same absolute capture deadline at cycle12.
    assert(procedural->total_post_blocked_cycles >= (gate ? 5u : 10u));
    assert(triangle->total_post_handoffs == 2 && triangle->total_post_releases == 2);
    assert(procedural->total_post_handoffs == 2 && procedural->total_post_releases == 2);
  }
  assert(q::active_slot_count(*target,q::kTargetPrimitive)==0);
  if(gate) std::puts("leaf receiver refusal PASS: stable owned input/no operator before acceptance; both real numerical positions occupied at cycle5; bounded refusal and final drain");
  if(context.carrier) {
    for (auto *state : {triangle.get(), procedural.get()}) {
      assert(state->total_private_stored==2 && state->total_private_captured==2);
      assert(state->total_memory_stored==4 && state->total_memory_captured==4);
      assert(!state->posts[0].private_result_valid && !state->posts[0].memory_pending_mask);
    }
    std::puts("leaf final carrier PASS: real local copies, simultaneous Private/Memory obligations, reordered partial captures, duplicate capture rejected, drain");
  }
  if(context.post) std::puts("leaf post PASS: one-cycle conversion, stable refused offer, compute released before sink acceptance, post held until actual payload capture, independent ACK");
  std::puts("leaf compute PASS: separate actual typed Triangle/Procedural execution states issue together; Procedural completes during Triangle numeric/blocked result; no shared compute credit");
}
