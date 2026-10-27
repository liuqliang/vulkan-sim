#include "rtcore_custom_node.h"
#include "rtcore_custom_triangle.h"
#include "rtcore_bvh_parent32.h"
#include "rtcore_v05_canonical_ray.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdlib>
namespace c = rtcore::custom_compute;
namespace n = rtcore::v05::typed_node;
namespace t = rtcore::v05::typed_primitive;
static void put(uint8_t *p, uint32_t b) { std::memcpy(p, &b, 4); }
static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static c::response prepare() {
  c::engine e(c::kind::instance); c::request r; r.prepare_only = true;
  r.data[12] = r.data[13] = bits(.25f); r.data[14] = bits(-1.f); r.data[17] = bits(1.f);
  assert(e.step(&r, true).accepted);
  for (unsigned i=0;i<2000;++i) { auto x=e.step(nullptr,true); if(x.consumed) {assert(!x.result.status);return x.result;} }
  std::abort();
}
int main() {
  // Legacy-layout fixture isolates numeric routing; parent32 has its own RAW tests.
  setenv("VULKAN_SIM_RTCORE_BVH_PARENT32", "0", 1);
  const auto prepared = prepare(); const auto compact = c::pack(prepared.data);
  t::route_input_v0 triangle{};
  triangle.profile_id=t::kGenRtDerivedProfileId; triangle.operation_kind=t::kOperationTestLeaf;
  std::memcpy(triangle.ray.origin,prepared.data.data(),12);
  std::memcpy(triangle.ray.direction,prepared.data.data()+3,12);
  std::memcpy(triangle.ray.inverse_direction,prepared.inverse.data(),12);
  triangle.ray.t_max=16;triangle.ray_policy.cull_mask=255;
  triangle.leaf_fetch_address=0x1040;triangle.input_slot_mask=1;
  triangle.decode_context.bvh_format_profile_id=triangle.profile_id;
  triangle.decode_context.as_object.object_id=1;triangle.decode_context.as_object.generation=1;
  triangle.decode_context.as_object.as_type=2;triangle.decode_context.device_base=0x1000;
  triangle.decode_context.device_range_bytes=4096;triangle.current_instance.instance_metadata_ref=0x8000;
  triangle.geometry_policy.geometry_flags=1;
  uint8_t raw[64]{};put(raw,0xff000001);put(raw+4,1u<<30);put(raw+8,42);put(raw+12,1u<<22);
  put(raw+28,bits(1.f));put(raw+44,bits(1.f));
  assert(t::make_raw_primitive_payload(raw,&triangle.raw_primitive));
  c::triangle_evaluation hit{};
  assert(c::evaluate_triangle(triangle,compact,&hit));
  assert(hit.result.result_kind==t::kRouteResultCommitOpaque && hit.result.triangle_hit.hit_t_bits==bits(1.f));
  assert(hit.result.triangle_hit.bary_vertex1_bits==bits(.25f) && hit.result.triangle_hit.bary_vertex2_bits==bits(.25f));
  auto reference_input=triangle;
  for(unsigned a=0;a<3;++a) reference_input.ray.inverse_direction[a]=rtcore::v05::canonical_ray::inverse_direction(reference_input.ray.direction[a]);
  const auto reference=t::execute_route(reference_input);
  assert(reference.status==t::kStatusOk && !std::memcmp(&reference,&hit.result,sizeof(reference)));
  triangle.ray.t_max=.5f;assert(c::evaluate_triangle(triangle,compact,&hit));
  assert(hit.result.result_kind==t::kRouteResultNoCandidate);
  n::route_input_v0 node{};
  node.candidate.profile_id=n::kGenRtDerivedProfileId;node.candidate.level=n::kLevelBlas;
  std::memcpy(node.candidate.ray.origin,prepared.data.data(),12);
  std::memcpy(node.candidate.ray.direction,prepared.data.data()+3,12);
  std::memcpy(node.candidate.ray.inverse_direction,prepared.inverse.data(),12);
  node.candidate.ray.t_max=node.candidate.committed_t=16;node.candidate.policy.cull_mask=255;
  node.decode_context=triangle.decode_context;node.current_payload_offset=64;
  std::memset(raw,0,64);put(raw+12,1);raw[18]=raw[19]=raw[20]=8;raw[21]=255;
  for(unsigned child=0;child<6;++child) {
    raw[22+child]=(n::kQuadPayloadKind<<2)|1;
    raw[34+child]=raw[46+child]=1;raw[52+child]=child;raw[58+child]=child+1;
  }
  assert(n::make_raw_node_payload(raw,&node.candidate.raw_node));
  c::node_numeric numeric;
  n::replay_cursor_v0 cursor{};

  unsigned mask=0,cycles=0;
  for(;cycles<3000 && mask!=7;++cycles) {
    uint8_t done; n::route_result_v0 results[3]{};
    assert(numeric.step(&done,results));
    if(cycles<3) {
      assert(numeric.start(cycles,node,cursor,compact));
      assert(!numeric.start(cycles,node,cursor,compact));
    }
    assert(!(mask&done));mask|=done;
    for(unsigned slot=0;slot<3;++slot) if(done&(1u<<slot)) {
      std::printf("NODE_DONE %u %u\n",slot,cycles);
      assert(cycles==170+9*slot); // Frozen against the real six-box wrapper.
      const auto &r=results[slot];assert(r.status==n::kStatusOk && r.frontier_count==5);
      assert(r.selected_fetch.child.child_slot==0 && r.selected_fetch.child.payload_offset==128);
      for(unsigned i=0;i<5;++i) assert(r.frontier[i].child_slot==i+1);
    }
  }
  assert(mask==7 && numeric.idle());
  assert(numeric.start(0,node,cursor,compact));
  for(unsigned i=0;i<1000 && !numeric.idle();++i) {uint8_t done;n::route_result_v0 r[3]{};assert(numeric.step(&done,r));}
  assert(numeric.idle());
  std::printf("CUSTOM_CONSUMER_PASS triangle_hit_miss=2 node_contexts=3 reuse=1 cycles=%u\n",cycles);
}
