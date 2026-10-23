#include "rtcore_v05_instance_fixed_root.h"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <initializer_list>
namespace ti=rtcore::v05::typed_instance;
namespace fixed=rtcore::v05::instance_fixed_root;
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

int main() {
  unsigned cases=0;
  // GPU addresses in both relative directions, multiple instances of one BLAS,
  // stale/unrelocated StartNodeAddress, and large addresses.
  for (uint64_t address : {uint64_t(0x4080),uint64_t(0x20080),uint64_t(0x123456780080)})
    for (unsigned row=0; row<64; ++row) {
      auto in=input(0,row);
      in.tlas_decode_context.device_base=address-128;
      in.instance_blas_reference.instance_metadata_reference=address;
      put64(in.raw_instance.raw_bytes,64,in.blas_decode_context.device_base-address);
      const auto expected=ti::execute_enter(in);
      assert(expected.status==ti::kStatusOk);
      assert(fixed::bind(address,&in));
      const auto actual=ti::execute_enter(in);
      assert(std::memcmp(&expected,&actual,sizeof(actual))==0);
      assert(actual.root_fetch.decode_context.device_base+actual.root_fetch.encoded_reference==0x10040);
      assert(actual.root_fetch.expected_payload_kind==0);
      auto bad=in;bad.blas_root_descriptor.root_payload_offset=128;
      assert(!fixed::bind(address,&bad));
      for (unsigned kind : {3u,4u}) {
        bad=in;bad.blas_root_descriptor.root_payload_kind=kind;
        assert(!fixed::bind(address,&bad));
        assert(ti::execute_enter(bad).status==ti::kStatusOk);
      }
      bad=in;put64(bad.raw_instance.raw_bytes,64,0x20000-address);
      assert(!fixed::bind(address,&bad));
      bad=in;bad.blas_decode_context.device_base=UINT64_MAX-63;
      put64(bad.raw_instance.raw_bytes,64,bad.blas_decode_context.device_base-address);
      assert(!fixed::bind(address,&bad));
      bad=in;bad.policy.cull_mask=0;
      assert(fixed::bind(address,&bad));
      assert(ti::execute_enter(bad).result_kind==ti::kEnterResultCulled);
      ++cases;
    }
  assert(!fixed::bind(0,nullptr));
  printf("INSTANCE_FIXED_ROOT_PASS cases=%u generic_leaf_preserved=1 relative_both_directions=1\n",cases);
}
