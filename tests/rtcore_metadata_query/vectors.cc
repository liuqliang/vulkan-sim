// Simulator V-range validation fixtures. Frozen from Graphics 49e67014
// metadata_memory_vectors.cc; later RTL fixtures intentionally omit AS bounds.
#include "rtcore_v05_metadata_sidecar.h"
#include "rtcore_v05_typed_blas_decode_context.h"
#include <cassert>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
using namespace rtcore::v05;
namespace md=metadata_sidecar;
static void put64(uint8_t* p,uint64_t v){for(unsigned i=0;i<8;i++)p[i]=uint8_t(v>>(8*i));}
static void put32(uint8_t* p,uint32_t v){for(unsigned i=0;i<4;i++)p[i]=uint8_t(v>>(8*i));}
int main(int argc,char** argv) {
  assert(argc==3);std::ofstream mem(argv[1]),queries(argv[2]);assert(mem&&queries);
  std::map<uint64_t,std::array<uint8_t,32>> sectors;
  auto publish=[&](uint64_t address,const uint8_t* bytes,size_t size){
    for(size_t i=0;i<size;i++)sectors[(address+i)>>5][(address+i)&31]=bytes[i];
  };
  std::vector<md::directory_entry_v1> entries;unsigned count=0;
  auto query=[&](uint64_t base,bool parent,uint64_t block,unsigned status,unsigned kind,unsigned type,uint64_t size,uint64_t edge,unsigned fault=255){
    queries<<std::hex<<base<<' '<<unsigned(parent)<<' '<<block<<' '<<(count&255)<<' '<<status<<' '<<kind<<' '<<type<<' '<<size<<' '<<edge<<' '<<fault<<'\n';count++;
  };
  for(unsigned object=0;object<9;object++) {
    const bool tlas=object%3==0,leaf=object==2;
    std::vector<uint8_t> image(leaf?128:tlas?576:object==4?385:384,0);
    put64(image.data(),64);image[80]=leaf?3:0;
    if(!leaf) {
      put32(image.data()+64+12,1);image[64+22]=1;image[64+23]=tlas?6:17;
      put32(image.data()+128+12,tlas?3:2);image[128+22]=tlas?6:17;image[128+23]=tlas?6:13;
      image[192+16]=tlas?1:4;image[(tlas?320:256)+16]=tlas?1:4;image[(tlas?448:320)+16]=tlas?1:3;
    }
    genrt_replay::image_view_v0 view{};view.identity.object_id=object+1;view.identity.generation=7;
    view.identity.build_generation=11;view.identity.as_type=tlas?1:2;view.bytes=image.data();view.byte_count=image.size();view.root_payload_offset=64;
    const uint64_t base=0x1000000000100000ULL+object*0x4000ULL,descriptor=0x9000+object*32,parentbase=0xa008+object*256;
    md::publication_v1 value{};assert(md::build_publication(view,parentbase,&value));
    md::descriptor_v1 decoded{};assert(md::decode_descriptor(value.descriptor.data(),&decoded));
    assert(decoded.root_byte_offset==64&&decoded.root_kind==(leaf?3:0)&&decoded.as_type==view.identity.as_type&&decoded.as_bytes==image.size()&&decoded.parent_base==parentbase);
    // Independent old registry/oracle provides every semantic parent edge.
    genrt_replay::registry_v0 old;assert(old.publish(view)==genrt_replay::kStatusOk);
    for(uint64_t block=0;block<value.parents.size()/8;block++) {
      genrt_replay::parent_record_v0 record{};short_stack::parent_edge_v0 edge{},expected{};
      const bool present=old.resolve(view.identity,block*64,&record)==genrt_replay::kStatusOk;
      assert(md::decode_parent(value.parents.data()+block*8,block*64,image.size(),64,&edge)==present);
      if(present){assert(genrt_replay::to_parent_edge(record,&expected));assert(edge.root==expected.root&&edge.parent_payload_offset==expected.parent_payload_offset&&edge.parent_child_slot==expected.parent_child_slot);}
      unsigned status=object==6?5:!present?7:object==7&&block==1?7:object==8&&block==3?7:0;
      uint64_t bits=present?((uint64_t(expected.root)<<61)|((expected.parent_payload_offset>>6)<<3)|expected.parent_child_slot):0;
      query(base,true,block,status,leaf?3:0,tlas?1:2,image.size(),bits);
    }
    if(!tlas) {
      typed_blas::root_binding_input_v0 input{};input.decode_context.bvh_format_profile_id=typed_blas::kGenRtDerivedProfileId;
      input.decode_context.as_object={object+1,7,2,{0,0,0}};input.decode_context.device_base=base;input.decode_context.device_range_bytes=image.size();
      auto& d=input.root_descriptor;d.object_id=object+1;d.object_generation=7;d.build_generation=11;
      d.bvh_format_profile_id=typed_blas::kGenRtDerivedProfileId;d.payload_format_id=typed_blas::kGenRtPayloadFormatId;
      d.as_type=2;d.root_payload_kind=leaf?3:0;d.valid=1;d.root_payload_offset=64;
      auto bound=typed_blas::execute_root_binding(input);assert(bound.status==typed_blas::kStatusOk&&bound.root_device_address==base+64&&bound.root_payload_kind==decoded.root_kind);
    }
    query(base,false,0,object==6?5:0,leaf?3:0,tlas?1:2,image.size(),0);
    query(base,true,uint64_t(image.size()/64)+1,object==6?5:6,0,0,0,0);
    // Malformed memory images are explicit negative fixtures, never publication output.
    if(object==6)value.descriptor[26]=2;
    if(object==7)value.parents[8+7]&=uint8_t(~0x20); // root=0 at actual root
    if(object==8)value.parents[3*8+7]|=0x1c; // child7 on actual non-root
    publish(descriptor,value.descriptor.data(),32);publish(parentbase,value.parents.data(),value.parents.size());entries.push_back({base,descriptor});
  }
  std::reverse(entries.begin(),entries.end());std::vector<uint8_t> directory;
  assert(md::build_directory(entries,&directory));publish(0x8010,directory.data(),directory.size());
  auto duplicates=entries;duplicates.push_back(entries[0]);assert(!md::build_directory(duplicates,&directory));
  query(0x1000000000100000ULL+0x1000,false,0,1,0,0,0,0);
  query(1,false,0,2,0,0,0,0);query(0,false,0,2,0,0,0,0);
  for(unsigned phase=0;phase<3;phase++)query(0x1000000000100000ULL,true,1,3,0,0,0,0,phase);
  // Exhaustive descriptor reserved/version and parent bit/child rejection.
  md::descriptor_v1 desc{64,384,0xa008,0,2};std::array<uint8_t,32> bytes{};assert(md::encode_descriptor(desc,&bytes));
  for(unsigned pos=26;pos<32;pos++){auto bad=bytes;bad[pos]^=0x80;md::descriptor_v1 decoded{};assert(!md::decode_descriptor(bad.data(),&decoded));}
  desc.parent_base=~uint64_t(7);assert(!md::encode_descriptor(desc,&bytes));
  for(const auto& s:sectors){mem<<std::hex<<s.first<<' ';for(int i=31;i>=0;i--)mem<<std::setw(2)<<std::setfill('0')<<unsigned(s.second[size_t(i)]);mem<<'\n';}
  std::cerr<<"METADATA_NATIVE_PASS objects=9 queries="<<count<<" old_registry_root_oracle=1 no_serialized_generations=1 publication_only=1\n";
}
