#include "rtcore_v05_metadata_sidecar.h"
#include <algorithm>
#include <limits>
namespace rtcore { namespace v05 { namespace metadata_sidecar {
namespace {
uint64_t get64(const uint8_t* p) {
  uint64_t v=0;for(unsigned i=0;i<8;i++)v|=uint64_t(p[i])<<(8*i);return v;
}
void put64(uint8_t* p,uint64_t v) {for(unsigned i=0;i<8;i++)p[i]=uint8_t(v>>(8*i));}
bool fits(uint64_t base,uint64_t bytes) {return bytes<=std::numeric_limits<uint64_t>::max()-base;}
bool valid(const descriptor_v1& d) {
  const bool kind=(d.as_type==1&&(d.root_kind==0||d.root_kind==1))||
    (d.as_type==2&&(d.root_kind==0||d.root_kind==3||d.root_kind==4));
  const uint64_t root_size=d.root_kind==1?128:64;
  const uint64_t blocks=d.as_bytes/64+(d.as_bytes%64!=0);
  return kind&&d.as_bytes>=root_size&&d.root_byte_offset>=64&&d.root_byte_offset%64==0&&
    d.root_byte_offset<=d.as_bytes-root_size&&d.parent_base!=0&&d.parent_base%8==0&&fits(d.parent_base,blocks*8);
}
}
bool encode_descriptor(const descriptor_v1& d,std::array<uint8_t,32>* out) {
  if(!out||!valid(d))return false;
  out->fill(0);put64(out->data(),d.root_byte_offset);put64(out->data()+8,d.as_bytes);
  put64(out->data()+16,d.parent_base);(*out)[24]=d.root_kind;(*out)[25]=d.as_type;(*out)[26]=1;return true;
}
bool decode_descriptor(const uint8_t* bytes,descriptor_v1* out) {
  if(!bytes||!out||bytes[26]!=1||bytes[27]!=0)return false;
  for(unsigned i=28;i<32;i++)if(bytes[i])return false;
  descriptor_v1 d{get64(bytes),get64(bytes+8),get64(bytes+16),bytes[24],bytes[25]};
  if(!valid(d))return false;
  *out=d;return true;
}
bool decode_parent(const uint8_t* bytes,uint64_t payload,uint64_t size,uint64_t root,
                   short_stack::parent_edge_v0* out) {
  if(!bytes||!out||payload%64||payload>=size)return false;
  const uint64_t v=get64(bytes),block=v&((uint64_t(1)<<58)-1);
  const uint8_t child=uint8_t((v>>58)&7),is_root=uint8_t((v>>61)&1);
  if((v>>63)||((v>>62)&1)==0||is_root!=(payload==root)||
    (is_root&&(block||child))||(!is_root&&(block==0||child>=6||(block<<6)>=size)))return false;
  *out=short_stack::parent_edge_v0{};out->root=is_root;out->parent_payload_offset=block<<6;out->parent_child_slot=child;return true;
}
bool encode_parent(const genrt_replay::parent_record_v0& p,uint64_t size,uint64_t root,
                   std::array<uint8_t,8>* out) {
  if(!out||p.root>1||p.parent_payload_offset%64)return false;
  for(uint8_t b:p.reserved_zero)if(b)return false;
  const uint64_t v=(p.parent_payload_offset>>6)|(uint64_t(p.parent_child_slot)<<58)|
    (uint64_t(p.root)<<61)|(uint64_t(1)<<62);
  std::array<uint8_t,8> bytes{};put64(bytes.data(),v);short_stack::parent_edge_v0 edge{};
  if(!decode_parent(bytes.data(),p.payload_offset,size,root,&edge)||
     edge.parent_payload_offset!=p.parent_payload_offset||edge.parent_child_slot!=p.parent_child_slot)return false;
  *out=bytes;return true;
}
bool build_publication(const genrt_replay::image_view_v0& image,uint64_t parent_base,publication_v1* out) {
  if(!out)return false;
  genrt_replay::registry_v0 registry;
  if(registry.publish(image)!=genrt_replay::kStatusOk||get64(image.bytes)!=image.root_payload_offset)return false;
  descriptor_v1 d{image.root_payload_offset,image.byte_count,parent_base,image.bytes[image.root_payload_offset+16],image.identity.as_type};
  publication_v1 value{};if(!encode_descriptor(d,&value.descriptor))return false;
  const uint64_t blocks=image.byte_count/64+(image.byte_count%64!=0);
  if(blocks>value.parents.max_size()/8)return false;
  value.parents.assign(size_t(blocks*8),0);
  for(uint64_t i=0;i<blocks;i++) {
    genrt_replay::parent_record_v0 p{};auto status=registry.resolve(image.identity,i*64,&p);
    if(status==genrt_replay::kStatusRecordNotFound)continue;
    std::array<uint8_t,8> bytes{};
    if(status!=genrt_replay::kStatusOk||!encode_parent(p,image.byte_count,image.root_payload_offset,&bytes))return false;
    std::copy(bytes.begin(),bytes.end(),value.parents.begin()+size_t(i*8));
  }
  *out=std::move(value);return true;
}
bool build_directory(std::vector<directory_entry_v1> entries,std::vector<uint8_t>* out) {
  if(!out||entries.size()>std::numeric_limits<uint32_t>::max()||entries.size()>out->max_size()/16)return false;
  std::sort(entries.begin(),entries.end(),[](const directory_entry_v1& a,const directory_entry_v1& b){return a.as_base<b.as_base;});
  std::vector<uint8_t> bytes(entries.size()*16,0);uint64_t previous=0;
  for(size_t i=0;i<entries.size();i++) {
    const auto& e=entries[i];
    if(e.as_base==0||e.as_base%64||e.as_base<=previous||e.descriptor_address==0||e.descriptor_address%32)return false;
    put64(bytes.data()+i*16,e.as_base);put64(bytes.data()+i*16+8,e.descriptor_address);previous=e.as_base;
  }
  *out=std::move(bytes);return true;
}
}}}
