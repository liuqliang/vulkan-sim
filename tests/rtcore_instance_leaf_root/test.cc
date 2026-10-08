#include "rtcore_v05_instance_result_semantic_applier.h"
#include "rtcore_v05_request_control.h"
#include "rtcore_v05_private_state_139_codec.h"
#include "rtcore_v05_canonical_ray.h"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <initializer_list>
namespace ti=rtcore::v05::typed_instance;
namespace sem=rtcore::v05::instance_semantic;
namespace ss=rtcore::v05::short_stack;
namespace ps=rtcore::v05::private_state_352;
namespace p139=rtcore::v05::private_state_139;
namespace req=rtcore::v05::request_control;
static void put32(uint8_t* b,unsigned off,uint32_t v){for(unsigned i=0;i<4;++i)b[off+i]=uint8_t(v>>(8*i));}
static void put64(uint8_t* b,unsigned off,uint64_t v){for(unsigned i=0;i<8;++i)b[off+i]=uint8_t(v>>(8*i));}
static ti::enter_input_v0 input(unsigned kind,unsigned row){
  ti::enter_input_v0 in{};
  in.profile_id=ti::kGenRtDerivedProfileId;in.current_level=ti::kLevelTlas;in.policy.cull_mask=255;
  in.world_ray.t_min=float(row)/64;in.world_ray.t_max=16;
  for(unsigned a=0;a<3;++a){in.world_ray.direction[a]=1;in.world_ray.inverse_direction[a]=1;}
  uint8_t raw[128]{};put32(raw,0,0xff000001);put64(raw,8,0x4080);put64(raw,64,0x10000);
  for(unsigned a=0;a<3;++a){put32(raw,16+4*(a*3+a),0x3f800000);put32(raw,80+4*(a*3+a),0x3f800000);}
  assert(ti::make_raw_instance_payload(raw,&in.raw_instance));
  in.instance_blas_reference.tlas_object_id=1;in.instance_blas_reference.tlas_generation=1;
  in.instance_blas_reference.tlas_build_generation=1;in.instance_blas_reference.instance_metadata_reference=0x4080;
  in.instance_blas_reference.blas_object_id=2;in.instance_blas_reference.blas_generation=3;in.instance_blas_reference.valid=1;
  in.tlas_decode_context.bvh_format_profile_id=in.profile_id;in.tlas_decode_context.as_object.object_id=1;
  in.tlas_decode_context.as_object.generation=1;in.tlas_decode_context.as_object.as_type=1;
  in.tlas_decode_context.device_base=0x4000;in.tlas_decode_context.device_range_bytes=4096;
  in.blas_decode_context.bvh_format_profile_id=in.profile_id;in.blas_decode_context.as_object.object_id=2;
  in.blas_decode_context.as_object.generation=3;in.blas_decode_context.as_object.as_type=2;
  in.blas_decode_context.device_base=0x10000;in.blas_decode_context.device_range_bytes=4096;
  auto& d=in.blas_root_descriptor;d.object_id=2;d.object_generation=3;d.build_generation=4;
  d.root_payload_offset=64;d.bvh_format_profile_id=in.profile_id;d.payload_format_id=1;
  d.as_type=2;d.root_payload_kind=uint8_t(kind);d.valid=1;
  return in;
}
int main(){
  unsigned tested=0,default_rejected=0;
  for(unsigned kind: {0u,3u,4u})for(unsigned row=0;row<64;++row){
    const auto in=input(kind,row);const auto result=ti::execute_enter(in);
    assert(result.status==ti::kStatusOk && result.result_kind==ti::kEnterResultBlasRoot);
    rtcore::v05::private_frontier::owner_binding_v0 owner{};
    sem::enter_commit_plan_v0 plan{},old{};
    assert(sem::prepare_enter_route(owner,1,in,result,&plan,true)==sem::kStatusOk);
    const auto baseline=sem::prepare_enter_route(owner,1,in,result,&old);
    if(kind==0)assert(baseline==sem::kStatusOk && std::memcmp(&old,&plan,sizeof(plan))==0);
    else {assert(baseline==sem::kStatusInvalidTypedResult);++default_rejected;}
    assert(plan.route_kind==sem::kRouteBlasRootTarget && plan.root_fetch.child.payload_kind==kind);
    ss::entry_v0 root{};root.payload_offset=plan.root_fetch.child.payload_offset;
    root.payload_byte_count=64;root.payload_kind=uint8_t(kind);root.near_t_bits=plan.root_fetch.child.near_t_bits;
    root.control=ss::make_control(ss::kEntryDirectTarget,ss::kDomainBlas,0,true,false);
    ss::entry_v0 selected{};selected.payload_offset=128;selected.payload_byte_count=128;selected.payload_kind=1;
    selected.control=ss::make_control(ss::kEntryDirectTarget,ss::kDomainTlas,0,true,false);
    ps::request_control_v1 post{};post.request_identity=row+1;post.request_generation=1;
    post.producer_operation_seq=1;post.lifecycle_state=ps::kLifecycleOperandWait;post.lost=1;
    ps::request_control_v1 next{},old_next{};ss::entry_v0 returned{},old_return{};
    assert(sem::prepare_root_frontier(post,selected,root,&next,&returned,true)==sem::kStatusOk);
    if(kind==0){assert(sem::prepare_root_frontier(post,selected,root,&old_next,&old_return)==sem::kStatusOk);
      assert(std::memcmp(&next,&old_next,sizeof(next))==0 && std::memcmp(&returned,&old_return,sizeof(returned))==0);}
    else assert(sem::prepare_root_frontier(post,selected,root,&old_next,&old_return)==sem::kStatusInvalidTypedResult);
    // Independent short-stack cross-AS algorithm is the placement oracle.
    ss::cross_as_input_v0 cross{};cross.tlas_instance=selected;cross.blas_root=root;
    const auto oracle=ss::enter_blas(cross);assert(oracle.status==ss::kStatusOk);
    assert(next.stack_count==oracle.state.stack_count && next.stack_top_ptr==oracle.state.stack_top_ptr);
    assert(next.active_domain==oracle.state.active_domain && next.cross_as==oracle.state.cross_as && next.lost==oracle.state.lost);
    assert(std::memcmp(&returned,&oracle.state.entries[1],sizeof(returned))==0);
    assert(req::classify_entry(root)==next.selected_slot_class);
    req::entry_state_v1 ready{};ready.control=next;ready.ready_entry_valid=1;ready.ready_entry=root;
    assert(req::physical_target(ready,true)==(kind==0?req::kTargetNode:kind==3?req::kTargetProcedural:req::kTargetTriangle));
    p139::frontier_entry_v1 compressed{};ss::entry_v0 expanded{};
    assert(p139::compress_frontier_entry(root,4096,&compressed)==p139::kStatusOk);
    assert(p139::expand_frontier_entry(compressed,4096,&expanded)==p139::kStatusOk);
    assert(std::memcmp(&expanded,&root,sizeof(root))==0);
    // Shared Return is retained until root is consumed, independently of kind.
    const auto popped=ss::pop_top(oracle.state);assert(popped.status==ss::kStatusOk && popped.entry_valid);
    assert(std::memcmp(&popped.entry,&root,sizeof(root))==0);
    const auto tail=ss::pop_top(popped.state);assert(tail.status==ss::kStatusOk && tail.entry_valid);
    assert(ss::control_kind(tail.entry.control)==ss::kEntryCrossAsReturn);
    auto bad=result;bad.root_fetch.expected_payload_kind=1;
    assert(sem::prepare_enter_route(owner,1,in,bad,&plan,true)==sem::kStatusInvalidTypedResult);
    bad=result;bad.root_fetch.encoded_reference=0;
    assert(sem::prepare_enter_route(owner,1,in,bad,&plan,true)==sem::kStatusInvalidTypedResult);
    auto invalid=root;invalid.control=ss::make_control(ss::kEntryDirectTarget,ss::kDomainTlas,0,true,false);
    assert(sem::prepare_root_frontier(post,selected,invalid,&next,&returned,true)==sem::kStatusInvalidTypedResult);
    ++tested;
  }
  std::printf("SIMULATOR_INSTANCE_LEAF_ROOT_PASS cases=%u default_leaf_rejected=%u actual_typed_kernel=1 actual_runtime_commit_carrier=1 independent_stack=1 physical_five_targets=1\n",tested,default_rejected);
}
