#include "rtcore_v05_metadata_query.h"
#include <cassert>
#include <fstream>
#include <sstream>
#include <map>
#include <string>
#include <cstdio>
namespace md=rtcore::v05::metadata_sidecar;
using sector=std::array<uint8_t,32>;
static void put64(uint8_t* b,uint64_t x){for(unsigned i=0;i<8;++i)b[i]=uint8_t(x>>(i*8));}
int main(int argc,char**argv){
  assert(argc==3);std::ifstream memory(argv[1]),queries(argv[2]);assert(memory&&queries);
  std::map<uint64_t,sector> image;uint64_t address;std::string hex;
  while(memory>>std::hex>>address>>hex){assert(hex.size()==64);sector data{};for(unsigned i=0;i<32;++i)data[i]=uint8_t(std::stoul(hex.substr(62-i*2,2),nullptr,16));image[address]=data;}
  md::query_v1 q;unsigned cases=0,reads=0;
  uint64_t base,parent,block,slot,status,kind,type,size,edge,fault;
  while(queries>>std::hex>>base>>parent>>block>>slot>>status>>kind>>type>>size>>edge>>fault){
    assert(q.idle() && q.begin(0x8010,9,base,block<<6,parent));
    assert(!q.begin(0x8010,9,base,0,false));unsigned count=0;
    while(!q.ready()){
      md::query_v1::offer a{},b{};assert(q.peek(&a));
      for(unsigned refusal=0;refusal<7;++refusal){assert(q.peek(&b));assert(a.sector_address==b.sector_address&&a.byte_mask==b.byte_mask&&a.phase==b.phase);}
      assert(!q.release() && q.accepted() && !q.accepted() && !q.peek(&b));
      assert(!q.respond(nullptr,a.byte_mask,false));
      assert(image.count(a.sector_address>>5));
      assert(q.respond(image.at(a.sector_address>>5).data(),a.byte_mask,a.phase==fault));
      assert(!q.respond(image.at(a.sector_address>>5).data(),a.byte_mask,false));
      ++reads;assert(++count<=6);
    }
    const auto result=q.output();assert(result.status==status);
    if(!status){assert(result.descriptor.root_byte_offset==64&&result.descriptor.root_kind==kind&&result.descriptor.as_type==type&&result.descriptor.as_bytes==size);
      const uint64_t actual=(uint64_t(result.parent.root)<<61)|((result.parent.parent_payload_offset>>6)<<3)|result.parent.parent_child_slot;
      assert(actual==edge);
    }
    for(unsigned held=0;held<5;++held){md::query_v1::offer unused{};assert(!q.peek(&unused)&&!q.accepted()&&q.ready()&&q.output().status==result.status);}
    assert(q.release()&&q.idle()&&!q.release());++cases;
  }
  // Query/address overflow, empty directory, response mask loss and malformed
  // directory are independent negatives beyond the shared publication corpus.
  assert(q.begin(0,0,0x1000,0,false)&&q.ready()&&q.output().status==md::query_v1::not_found&&q.release());
  assert(q.begin(UINT64_MAX-15,2,0x1000,0,false)&&q.ready()&&q.output().status==md::query_v1::invalid_query&&q.release());
  for(unsigned failure=0;failure<4;++failure){
    assert(q.begin(0x8000,1,failure==3?UINT64_MAX-63:0x1000,0,false));
    sector bytes{};put64(bytes.data(),failure==3?UINT64_MAX-63:0x1000);put64(bytes.data()+8,failure==1?0x9001:0x9000);
    assert(q.accepted()&&q.respond(bytes.data(),failure==0?0:0xffff,false));
    if(failure<2)assert(q.ready()&&q.output().status==md::query_v1::invalid_directory);
    else{
      md::descriptor_v1 d{64,128,0xa000,0,2};assert(md::encode_descriptor(d,&bytes));
      assert(q.accepted()&&q.respond(bytes.data(),failure==2?0x7fffffff:UINT32_MAX,false));
      assert(q.ready()&&q.output().status==md::query_v1::invalid_descriptor);
      assert(!q.output().descriptor.root_byte_offset&&!q.output().descriptor.as_bytes&&!q.output().descriptor.parent_base);
    }
    assert(q.release());
  }
  assert(q.begin(0x8000,1,0x1000,0,false)&&q.accepted());
  assert(q.respond(nullptr,0,true)&&q.ready()&&q.output().status==md::query_v1::memory_fault&&q.release());
  printf("SIMULATOR_METADATA_QUERY_PASS cases=%u reads=%u extra_negatives=7 stable_offer=1 held_result=1 simulator_V_range_vectors=1\n",cases,reads);
}
