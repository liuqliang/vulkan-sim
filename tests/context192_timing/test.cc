#include "rtcore_v05_context_192_codec.h"
#include "rtcore_v05_context_192_timing.h"
#include "rtcore_memory_functional_write.h"
#include <array>
#include <cassert>
#include <cstring>
#include <cstdio>
struct memory {
  std::array<unsigned char,192> bytes{};
  void read_simulator_backing(uint64_t a,size_t n,void *p) {assert(a+n<=bytes.size());std::memcpy(p,bytes.data()+a,n);}
  void write_simulator_backing(uint64_t a,size_t n,const void *p) {assert(a+n<=bytes.size());std::memcpy(bytes.data()+a,p,n);}
};
int main() {
  namespace c=rtcore::v05::context_192;
  namespace t=rtcore::v05::context_192_timing;
  c::ray_payload_v1 ray{};ray.direction[2]=1;ray.t_max=100;ray.cull_mask=255;ray.traversable_reference=0x2000;
  c::image_v1 current{};c::initialize_plan_v1 init{};
  assert(c::initialize_new_context(c::kContextLayoutProfileId,ray,17,&current,&init)==c::kStatusOk);
  for(bool compact:{false,true})for(bool early:{false,true})for(unsigned epoch:{3u,19u,100u}) {
    memory m;std::memcpy(m.bytes.data(),current.bytes,192);
    rtcore::v05::typed_stack::committed_hit_projection_v0 hit{};hit.valid=1;hit.hit_t=0.5;hit.geometry_type=1;hit.instance_metadata_ref=0x1234567890;hit.attribute_word_count=2;hit.attribute_format=1;
    c::image_v1 next{};c::committed_hit_plan_v1 plan{};
    assert(c::stage_committed_hit(c::kContextLayoutProfileId,current,hit,epoch,&next,&plan)==c::kStatusOk);
    const unsigned count=t::commit_write_count(compact);assert(count==(compact?3u:4u));
    for(unsigned i=0;i<count;++i) {
      unsigned offset=i<2?128+i*32:(i-2)*32;
      assert(rtcore::memory_functional::write_phase(&m,offset,t::commit_write_mask(compact,i),next.bytes+offset,early,early,false));
    }
    if(compact){assert(std::memcmp(m.bytes.data()+4,current.bytes+4,8)==0);assert(m.bytes[2]==3);}
    const auto before_ack=m.bytes;
    // Late, reverse-order ACKs do not repeat timed functional writes.
    if(early)for(unsigned i=count;i-->0;) {
      unsigned offset=i<2?128+i*32:(i-2)*32;
      assert(rtcore::memory_functional::write_phase(&m,offset,t::commit_write_mask(compact,i),next.bytes+offset,true,false,true));
      assert(m.bytes==before_ack);
    }
    if(compact)assert(t::publish_validation_epoch(&m,0,epoch));
    assert(std::memcmp(m.bytes.data(),next.bytes,192)==0);
    assert(!t::publish_validation_epoch(&m,0,0));
    assert(!t::publish_validation_epoch(&m,1,epoch));
  }
  std::puts("CONTEXT192_TIMING_PASS cases=12 functional_masks_preserve_V=1 epoch_gaps=1 late_ACK_no_rewrite=1 software_image_exact=1");
}
