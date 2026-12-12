#include "rtcore_bvh_parent32.h"
#include "rtcore_v05_typed_node_kernel.h"
#include "rtcore_v05_genrt_replay_metadata.h"
#include "rtcore_v05_metadata_query.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
namespace n=rtcore::v05::typed_node;
namespace g=rtcore::v05::genrt_replay;
namespace m=rtcore::v05::metadata_sidecar;
int main(){
 unsigned cases=0;uint32_t word=0;
 for(unsigned slot=0;slot<6;slot++)for(unsigned block: {1u,2u,0x07f80001u,0x0fffffffu}) {
  assert(rt_parent32_encode(uint64_t(block)*64,slot,0,&word));
  uint64_t parent=0;uint8_t child=0,root=0;
  assert(rt_parent32_decode(word,&parent,&child,&root));
  assert(parent==uint64_t(block)*64 && child==slot && !root);++cases;
 }
 assert(!rt_parent32_encode(UINT64_C(1)<<34,0,0,&word));
 assert(!rt_parent32_encode(65,0,0,&word));
 assert(!rt_parent32_encode(64,6,0,&word));
 assert(rt_parent32_encode(0,0,1,&word) && word==0x80000000u);
 for(unsigned count=0;count<=6;count++)for(unsigned domain=0;domain<2;domain++){
  n::candidate_input_v0 in{};in.profile_id=n::kGenRtDerivedProfileId;
  in.level=domain?n::kLevelBlas:n::kLevelTlas;in.ray.t_max=in.committed_t=10;in.policy.cull_mask=255;
  for(unsigned a=0;a<3;a++)in.ray.direction[a]=in.ray.inverse_direction[a]=1;
  in.raw_node.header.expected_chunk_count=2;in.raw_node.header.payload_byte_count=64;in.raw_node.header.received_chunk_mask=3;
  auto &r=in.raw_node.raw_bytes;r[12]=1;r[18]=r[19]=r[20]=8;r[21]=255;
  for(unsigned c=0;c<count;c++){r[22+c]=domain?(c%3==1?13:c%3==2?17:1):(c%2?6:1);r[34+c]=r[46+c]=r[58+c]=1;}
  unsetenv("VULKAN_SIM_RTCORE_BVH_PARENT32");const auto old=n::execute(in);
  assert(old.status==n::kStatusOk);
  rt_parent32_repack_node(r,0x80000000u);setenv("VULKAN_SIM_RTCORE_BVH_PARENT32","1",1);
  const auto now=n::execute(in);assert(std::memcmp(&old,&now,sizeof(old))==0);
  ++cases;
 }
 // Build-like images exercise every leaf, repeated publication after rebuild,
 // and topology-vs-inline-parent validation (V only).
 for(unsigned kind: {0u,1u,3u,4u})for(unsigned slot=0;slot<6;slot++){
  std::vector<uint8_t> image(2048,0);rt_parent32_put(image.data(),64);rt_parent32_put(image.data()+32,RT_PARENT32_MAGIC);
  uint8_t *r=image.data()+64;r[12]=1;r[18]=r[19]=r[20]=8;r[21]=255;
  for(unsigned c=0;c<=slot;c++)r[22+c]=uint8_t((kind<<2)|(kind==1?2:1));
  rt_parent32_repack_node(r,0x80000000u);
  for(unsigned c=0;c<=slot;c++){
   auto p=image.data()+128+c*(kind==1?128:64);uint32_t v;assert(rt_parent32_encode(64,c,0,&v));
   if(kind==0)rt_parent32_repack_node(p,v);else rt_parent32_put(p+rt_parent32_offset(kind),v);
  }
  g::image_view_v0 v{};v.identity.object_id=1;v.identity.generation=1;v.identity.build_generation=1;
  v.identity.as_type=kind==1?1:2;v.bytes=image.data();v.byte_count=image.size();v.root_payload_offset=64;
  g::registry_v0 registry;assert(registry.publish(v)==g::kStatusOk);
  const uint64_t payload=128+slot*(kind==1?128:64);
  g::parent_record_v0 rec{};assert(registry.resolve(v.identity,payload,&rec)==g::kStatusOk);
  assert(rec.parent_payload_offset==64 && rec.parent_child_slot==slot);
  m::query_v1 query;assert(query.begin_embedded(0x10000,image.size(),v.identity.as_type,payload,kind));
  m::query_v1::offer a{},b{};assert(query.peek(&a) && query.peek(&b));
  assert(a.sector_address==b.sector_address && a.byte_mask==b.byte_mask && a.phase==2);
  const unsigned off=rt_parent32_offset(kind);assert(a.sector_address==0x10000+payload+(off&~31u));
  assert(a.byte_mask==(15u<<(off&31u)));assert(query.accepted());assert(!query.peek(&b));
  assert(query.respond(image.data()+a.sector_address-0x10000,UINT32_MAX));
  assert(query.ready() && query.output().status==m::query_v1::ok);
  assert(query.output().parent.parent_child_slot==slot && query.output().parent.parent_payload_offset==64);
  assert(query.release());
  // A failed release or rebuild must leave the published image usable.
  assert(registry.release(v.identity.as_type,1,2)==g::kStatusGenerationMismatch);
  assert(registry.resolve(v.identity,payload,&rec)==g::kStatusOk);
  const auto old = v.identity;
  v.identity.build_generation++;assert(registry.publish(v)==g::kStatusOk);
  assert(registry.object_count()==1);
  assert(registry.resolve(old,payload,&rec)==g::kStatusBuildGenerationMismatch);
  auto invalid = v;
  invalid.identity.build_generation++;
  invalid.root_payload_offset = invalid.byte_count;
  assert(registry.publish(invalid)==g::kStatusInvalidArgument);
  assert(registry.resolve(v.identity,payload,&rec)==g::kStatusOk);
  assert(registry.release(v.identity.as_type,1,1)==g::kStatusOk);
  assert(registry.release(v.identity.as_type,1,1)==g::kStatusObjectNotFound);
  assert(!registry.object_count());
  assert(registry.publish(v)==g::kStatusOk);
  assert(registry.release(v.identity.as_type,1,1)==g::kStatusOk);
  image[payload+off]^=1;assert(registry.publish(v)==g::kStatusMalformedNode);
  ++cases;
 }
 // A 64B Internal may have a 128B sibling stride before an aligned Instance.
 // Check both metadata topology and real route addresses, plus invalid inputs.
 for (unsigned padded=0;padded<2;++padded) {
  const unsigned stride=1+padded, instance=128+stride*64;
  std::vector<uint8_t> bytes(512,0);
  rt_parent32_put(bytes.data()+32,RT_PARENT32_MAGIC);
  auto *root=bytes.data()+64;root[12]=1;root[22]=stride;root[23]=6;
  rt_parent32_repack_node(root,0x80000000u);
  uint32_t parent;assert(rt_parent32_encode(64,0,0,&parent));
  rt_parent32_repack_node(bytes.data()+128,parent);
  assert(rt_parent32_encode(64,1,0,&parent));
  rt_parent32_put(bytes.data()+instance+8,parent);
  g::image_view_v0 image{};image.identity.object_id=1;
  image.identity.generation=image.identity.build_generation=1;
  image.identity.as_type=1;image.bytes=bytes.data();
  image.byte_count=bytes.size();image.root_payload_offset=64;
  g::registry_v0 registry;assert(registry.publish(image)==g::kStatusOk);
  g::parent_record_v0 rec{};
  assert(registry.resolve(image.identity,instance,&rec)==g::kStatusOk);
  assert(rec.parent_child_slot==1 && registry.record_count(1,1)==3);
  n::route_input_v0 in{};in.candidate.level=n::kLevelTlas;
  in.current_payload_offset=64;
  auto &ctx=in.decode_context;ctx.bvh_format_profile_id=n::kGenRtDerivedProfileId;
  ctx.as_object.object_id=ctx.as_object.generation=ctx.as_object.as_type=1;
  ctx.device_base=4096;ctx.device_range_bytes=bytes.size();
  n::candidate_result_v0 c{};c.status=n::kStatusOk;c.evaluated_child_mask=3;
  c.hit_child_mask=3;c.candidate_count=2;c.child_offset_blocks=1;
  c.child_size[0]=stride;c.child_size[1]=2;c.child_kind[1]=1;
  c.ordered_child_slots[1]=1;n::replay_cursor_v0 cursor{};
  auto out=n::finish_route(in,cursor,c);
  assert(out.status==n::kStatusOk && out.frontier_count==1);
  assert(out.selected_fetch.child.payload_offset==128);
  assert(out.selected_fetch.child.payload_byte_count==64);
  assert(out.frontier[0].payload_offset==instance && out.frontier[0].payload_byte_count==128);
  // A missed first child still contributes its full stride.
  c.hit_child_mask=2;c.candidate_count=1;c.ordered_child_slots[0]=1;
  out=n::finish_route(in,cursor,c);
  assert(out.status==n::kStatusOk && out.selected_fetch.child.payload_offset==instance);
  ctx.device_range_bytes=instance+127;
  assert(n::finish_route(in,cursor,c).status==n::kStatusChildReferenceOutOfRange);
  image.byte_count=instance+127;g::registry_v0 truncated;
  assert(truncated.publish(image)==g::kStatusChildOutOfRange);
  ctx.device_range_bytes=512;c.child_size[1]=1;
  assert(n::finish_route(in,cursor,c).status==n::kStatusInvalidChildLayout);
  auto control=rt_parent32_get(root+24);
  rt_parent32_put(root+24,(control&~(31u<<5))|(5u<<5));
  image.byte_count=512;g::registry_v0 short_instance;
  assert(short_instance.publish(image)==g::kStatusChildOutOfRange);
  ++cases;
 }
 printf("PARENT32_PASS cases=%u node_equivalence=1 four_kinds=1 rebuild=1 stable_offer=1 single_read=1\n",cases);
}
