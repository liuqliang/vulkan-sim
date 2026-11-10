#include "rtcore_backend_v1_field_plan.h"
#include <cassert>
#include <algorithm>
#include <random>
using namespace rtcore::backend_v1;
int main() {
  assert(context480_pause_fields(true,0,0xffffffffu)==
      (field_bit(FieldBoundary)|field_bit(FieldHitT)|field_bit(FieldSelection)|field_bit(FieldInstance)));
  assert(context480_pause_fields(true,32,0xffffffffu)==
      (field_bit(FieldInstance)|field_bit(FieldPolicy)|field_bit(FieldAttributes)));
  for (unsigned byte=0;byte<192;++byte) {
    const bool reserved=(byte>=52 && byte<56)||(byte>=84 && byte<88)||byte>=184;
    assert(bool(context480_pause_fields(false,byte/32*32,1u<<(byte%32)))==!reserved);
  }
  assert(context480_pause_fields(false,32,0xff0fffffu)==
      (field_bit(FieldRay)|field_bit(FieldHitT)|field_bit(FieldAs)));
  assert(context480_pause_fields(false,128,0xfff00000u)==
      (field_bit(FieldSelection)|field_bit(FieldParent)));
  assert(!context480_pause_fields(false,32,0xffffffffu));
  assert(!context480_pause_fields(true,64,1));
  assert(!context480_pause_fields(false,1,1));
  assert(!context480_pause_fields(false,0,0));
  // Cold-only Private writes carry no Private139 bytes, but retain cold34
  // until actual Private capture. Registering control or waiting ACK is not
  // the payload consumer.
  result_field_plan cold; result_field_plan::packets cold_packets{};
  cold_packets[0]={field_bit(FieldColdControl),FieldPrivate,true};
  assert(cold.begin(cold_packets,1,1)==protocol_status::ok);
  assert(cold.live_fields()==field_bit(FieldColdControl));
  assert(cold.finish(2)==protocol_status::not_ready);
  assert(cold.capture(0,3)==protocol_status::ok);
  assert(cold.live_fields()==0);
  assert(cold.capture(0,4)==protocol_status::duplicate);
  assert(cold.finish(5)==protocol_status::ok);
  result_field_plan p; result_field_plan::packets packets{};
  // hit t has both Private and Memory consumers; attributes have only Memory.
  // One logical field spans several accepted packets and blocks.
  packets[0]={field_bit(FieldHitT),FieldPrivate,true};
  packets[12]={uint16_t(field_bit(FieldHitT)|field_bit(FieldAttributes)),FieldMemory,true};
  packets[13]={field_bit(FieldAttributes),FieldMemory,true};
  const uint32_t required=(1u<<0)|(1u<<12)|(1u<<13);
  assert(p.begin(packets,required,10)==protocol_status::ok);
  assert(!p.lifetime.partial_payload()); // actual control capture is not data
  assert(p.capture(0,10)==protocol_status::not_ready);
  assert(p.capture(0,11)==protocol_status::ok);
  assert(p.live_fields()==(field_bit(FieldHitT)|field_bit(FieldAttributes)));
  assert(p.lifetime.partial_payload() && p.finish(11)==protocol_status::not_ready);
  assert(p.capture(12,11)==protocol_status::ok); // independent ports, same edge
  assert(p.live_fields()==field_bit(FieldAttributes));
  assert(p.capture(12,12)==protocol_status::duplicate);
  assert(p.capture(13,12)==protocol_status::ok && !p.live_fields());
  assert(!p.lifetime.live() && p.finish(12)==protocol_status::ok);
  result_field_plan::packets empty{};
  assert(p.begin(empty,0,12)==protocol_status::backpressure); // no same-edge reuse
  assert(p.begin(empty,0,13)==protocol_status::ok && !p.lifetime.live());
  assert(p.finish(13)==protocol_status::ok); // zero payload still saves control
  std::mt19937 rng(29177);
  for (unsigned trial=0;trial<100;++trial) {
    result_field_plan model; result_field_plan::packets map{};
    std::array<std::array<uint32_t,2>,ResultFieldCount> needed{};
    const unsigned count=1+rng()%28;
    for (unsigned bit=0;bit<count;++bit) {
      const unsigned consumer=rng()%2; const uint16_t fields=1+rng()%((1u<<ResultFieldCount)-1);
      map[bit]={fields,uint8_t(consumer),true};
      for (unsigned f=0;f<ResultFieldCount;++f) if (fields&(1u<<f)) needed[f][consumer]|=1u<<bit;
    }
    const uint32_t mask=(1u<<count)-1;
    assert(model.begin(map,mask,0)==protocol_status::ok);
    std::vector<unsigned> order(count); for (unsigned i=0;i<count;++i) order[i]=i;
    std::shuffle(order.begin(),order.end(),rng);
    uint32_t captured=0; uint64_t cycle=1;
    for (unsigned bit:order) {
      assert(model.capture(bit,cycle)==protocol_status::ok); captured|=1u<<bit;
      uint16_t expected=0;
      for (unsigned f=0;f<ResultFieldCount;++f)
        if ((needed[f][0]&~captured)||(needed[f][1]&~captured)) expected|=1u<<f;
      assert(model.live_fields()==expected);
      if (rng()%2) ++cycle;
    }
    assert(model.finish(cycle)==protocol_status::ok && model.starts==model.finishes && model.captures==count);
  }
}
