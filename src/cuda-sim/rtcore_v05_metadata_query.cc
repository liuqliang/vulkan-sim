#include "rtcore_v05_metadata_query.h"
namespace rtcore { namespace v05 { namespace metadata_sidecar {
namespace {
uint64_t get64(const uint8_t* b){uint64_t x=0;for(unsigned i=0;i<8;++i)x|=uint64_t(b[i])<<(8*i);return x;}
uint32_t selected_mask(unsigned offset,unsigned size){return size==32 ? UINT32_MAX : ((uint32_t(1)<<size)-1)<<offset;}
}
void query_v1::finish(uint8_t status){result_.status=status;waiting_=false;phase_=result_phase;}
bool query_v1::begin(uint64_t directory,uint32_t count,uint64_t as_base,uint64_t payload,bool parent){
  if(!idle())return false;
  result_=result{};directory_=directory;as_base_=as_base;payload_=payload;want_parent_=parent;
  low_=0;high_=count;middle_=count>>1;waiting_=false;
  if(!as_base || (as_base&63) || (directory&15) || uint64_t(count)*16>UINT64_MAX-directory){finish(invalid_query);return true;}
  if(!count){finish(not_found);return true;}
  address_=directory+uint64_t(middle_)*16;phase_=directory_phase;return true;
}
bool query_v1::peek(offer* out)const{
  if(!out || idle() || ready() || waiting_)return false;
  out->sector_address=address_&~uint64_t(31);
  const unsigned offset=unsigned(address_&31),size=phase_==directory_phase?16:phase_==descriptor_phase?32:8;
  out->byte_mask=selected_mask(offset,size);out->phase=uint8_t(phase_)-1;return true;
}
bool query_v1::accepted(){offer value{};if(!peek(&value))return false;waiting_=true;return true;}
bool query_v1::respond(const uint8_t* bytes,uint32_t mask,bool fault){
  if(!waiting_ || (!bytes && !fault))return false;
  const unsigned offset=unsigned(address_&31),size=phase_==directory_phase?16:phase_==descriptor_phase?32:8;
  waiting_=false;
  if(fault){finish(memory_fault);return true;}
  if((mask&selected_mask(offset,size))!=selected_mask(offset,size)){
    finish(phase_==directory_phase?invalid_directory:phase_==descriptor_phase?invalid_descriptor:invalid_parent);return true;
  }
  if(phase_==directory_phase){
    const uint64_t base=get64(bytes+offset),descriptor=get64(bytes+offset+8);
    if(!base || (base&63) || !descriptor || (descriptor&31)){finish(invalid_directory);return true;}
    if(base==as_base_){address_=descriptor;phase_=descriptor_phase;return true;}
    if(base<as_base_)low_=middle_+1;else high_=middle_;
    if(low_>=high_){finish(not_found);return true;}
    middle_=low_+((high_-low_)>>1);address_=directory_+uint64_t(middle_)*16;return true;
  }
  if(phase_==descriptor_phase){
    if(!decode_descriptor(bytes,&result_.descriptor) || result_.descriptor.as_bytes>UINT64_MAX-as_base_){
      result_.descriptor=descriptor_v1{};finish(invalid_descriptor);return true;
    }
    if(!want_parent_){finish(ok);return true;}
    if((payload_&63) || payload_>=result_.descriptor.as_bytes){finish(payload_range);return true;}
    const uint64_t index=payload_>>6;
    if(index>(UINT64_MAX-result_.descriptor.parent_base)/8){finish(payload_range);return true;}
    address_=result_.descriptor.parent_base+index*8;phase_=parent_phase;return true;
  }
  if(phase_==parent_phase){
    if(!decode_parent(bytes+offset,payload_,result_.descriptor.as_bytes,result_.descriptor.root_byte_offset,&result_.parent))finish(invalid_parent);
    else finish(ok);
    return true;
  }
  return false;
}
bool query_v1::release(){if(!ready())return false;phase_=idle_phase;waiting_=false;result_=result{};return true;}
}}}
