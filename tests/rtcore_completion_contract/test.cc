#include "rtcore_v05_shader_input.h"
#include "rtcore_v05_request_owner_binding.h"
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstdio>
int main() {
  setenv("VULKAN_SIM_RTCORE_BACKEND_V1", "1", 1);
  assert(rtcore::v05::request_owner::configured_resident_warp_capacity()==16);
  namespace a=rtcore::abi_v04;
  for (auto reason : {a::kReasonClosestHitReady,a::kReasonAnyHitRequired,a::kReasonIntersectionRequired}) {
    std::array<uint32_t,a::kWordCount> source{},landed{};
    // Distinct nonzero values expose dropped fields and free shadow copies.
    for(unsigned i=0;i<a::kWordCount;++i) source[i]=0x91827300u+i;
    auto plan=a::shader_input::dispatch_selection_read_plan(reason);
    assert(plan.valid() && plan.read_count==2);
    for(unsigned n=0;n<plan.read_count;++n) {
      auto &r=plan.reads[n];
      auto *src=reinterpret_cast<const unsigned char*>(source.data());
      auto *dst=reinterpret_cast<unsigned char*>(landed.data());
      for(unsigned b=0;b<32;++b) if(r.byte_mask&(1u<<b))dst[r.chunk*32+b]=src[r.chunk*32+b];
    }
    for(unsigned word:{12u,13u,16u,17u,18u,19u,20u,22u}) assert(landed[word]==source[word]);
    // The unrequested metadata reference is not copied with the timed response.
    assert(!landed[21]);
  }
  auto miss=a::shader_input::dispatch_selection_read_plan(a::kReasonMiss);
  assert(miss.read_count==1 && miss.reads[0].byte_mask==0x00f00000u);
  puts("COMPLETION_CONTRACT_PASS resident16 timed_selection_contains_all_SM_fields");
}
