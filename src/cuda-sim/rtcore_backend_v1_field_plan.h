#ifndef RTCORE_BACKEND_V1_FIELD_PLAN_H
#define RTCORE_BACKEND_V1_FIELD_PLAN_H
#include "rtcore_backend_v1_lifetime.h"
#include <array>
#include <cstdint>
namespace rtcore { namespace backend_v1 {
// Generated field-to-packet maps are M/V views of real codec coverage. H needs
// the functional values and existing capture progress, not these C++ matrices.
// Conservative field groups retain a value until every packet consuming it is
// saved. This never lets completion/ACK count as a payload consumer.
enum result_field : unsigned {
  FieldRay, FieldAs, FieldInstance, FieldStack, FieldHitT, FieldAttributes,
  FieldSelection, FieldBoundary, FieldCheckpoint, FieldParent, FieldPolicy,
  FieldColdControl, // H value cold34; this lifetime group is only M/V bookkeeping.
  ResultFieldCount
};
inline uint16_t field_bit(result_field f) { return uint16_t(1u<<unsigned(f)); }
// ABI byte coverage, not a new hardware destination/identity. Invalid or
// reserved-only masks must not turn an unknown packet into a releasable field.
inline uint16_t context480_pause_fields(bool event, unsigned offset,
                                       uint32_t byte_mask) {
  const unsigned bytes=event ? 64u : 192u;
  if (!byte_mask || offset%32 || offset>=bytes) return 0;
  uint16_t fields=0;
  for (unsigned i=0;i<32;++i) if (byte_mask&(1u<<i)) {
    const unsigned b=offset+i;
    uint16_t f=0;
    if (event) {
      if (b<8) f=field_bit(FieldBoundary);
      else if (b<12) f=field_bit(FieldHitT);
      else if (b<20) f=field_bit(FieldSelection);
      else if (b<40) f=field_bit(FieldInstance);
      else if (b<48) f=field_bit(FieldPolicy);
      else f=field_bit(FieldAttributes);
    } else {
      if (b<8) f=field_bit(FieldCheckpoint)|field_bit(FieldStack)|field_bit(FieldPolicy);
      else if (b<48) f=field_bit(FieldRay);
      else if (b<52) f=field_bit(FieldHitT);
      else if (b>=56 && b<64) f=field_bit(FieldAs);
      else if (b>=64 && b<84) f=field_bit(FieldInstance);
      else if (b>=88 && b<148) f=field_bit(FieldStack);
      else if (b>=148 && b<158) f=field_bit(FieldSelection);
      else if (b>=158 && b<168) f=field_bit(FieldParent);
      else if (b>=168 && b<184) f=field_bit(FieldCheckpoint);
      else return 0; // T reserved bytes are never valid transaction payload.
    }
    fields|=f;
  }
  return fields;
}
// Additional consumers of the Shared inverse candidate's formerly reserved bytes.
// The caller supplies the actual aligned byte offset and actual selected mask.
inline uint16_t shared_inverse_fields(unsigned offset, uint32_t mask) {
  uint16_t fields = 0;
  if (offset == 64 && (mask & 0x00f00000u)) fields |= field_bit(FieldParent);
  if (offset == 96) {
    if (mask & 0x00fff000u) fields |= field_bit(FieldRay);
    if (mask & 0xff000000u) fields |= field_bit(FieldParent);
  }
  return fields;
}
enum result_consumer : unsigned { FieldPrivate, FieldMemory, ResultConsumerCount };
using result_fields = field_lifetime<ResultFieldCount,ResultConsumerCount>;
struct field_packet {
  uint16_t fields=0;
  uint8_t consumer=0;
  bool valid=false;
};
class result_field_plan {
 public:
  using packets=std::array<field_packet,28>;
  result_fields lifetime;
  packets mapping{};
  uint32_t required=0, captured=0;
  uint16_t valid_fields=0;
  bool active=false, control_saved=false;
  uint64_t starts=0, captures=0, finishes=0; // O
  protocol_status begin(const packets &plan,uint32_t mask,uint64_t cycle) {
    if (active || mask&~0x0fffffffu) return protocol_status::invalid;
    result_fields::matrix needs{}; uint16_t fields=0;
    for (unsigned bit=0;bit<28;++bit) {
      const auto &packet=plan[bit];
      if (bool(mask&(1u<<bit))!=packet.valid) return protocol_status::invalid;
      if (!packet.valid) continue;
      if (!packet.fields || packet.fields&~((1u<<ResultFieldCount)-1u) ||
          packet.consumer>=ResultConsumerCount) return protocol_status::invalid;
      fields|=packet.fields;
      for (unsigned field=0;field<ResultFieldCount;++field)
        if (packet.fields&(1u<<field)) needs[field][packet.consumer].merge(fragments::bit(bit));
    }
    const auto status=lifetime.begin(needs,cycle,fields);
    if (status!=protocol_status::ok) return status;
    mapping=plan; required=mask; captured=0; valid_fields=fields;
    const auto control=lifetime.capture_control(cycle);
    if (control!=protocol_status::ok) return control;
    active=control_saved=true; ++starts; return protocol_status::ok;
  }
  protocol_status capture(unsigned bit,uint64_t cycle) {
    if (!active || bit>=28 || !(required&(1u<<bit))) return protocol_status::invalid;
    if (captured&(1u<<bit)) return protocol_status::duplicate;
    const auto &packet=mapping[bit];
    std::array<result_fields::capture,ResultFieldCount> events{}; unsigned count=0;
    for (unsigned field=0;field<ResultFieldCount;++field)
      if (packet.fields&(1u<<field)) events[count++]={field,packet.consumer,fragments::bit(bit)};
    const auto status=lifetime.capture_batch(events.data(),count,control_saved,0,cycle);
    if (status!=protocol_status::ok) return status;
    captured|=1u<<bit; ++captures; return protocol_status::ok;
  }
  uint16_t live_fields() const {
    uint16_t mask=0;
    for (unsigned field=0;field<ResultFieldCount;++field)
      if (lifetime.field_live(field)) mask|=1u<<field;
    return mask;
  }
  protocol_status finish(uint64_t cycle) {
    if (!active || captured!=required || live_fields()) return protocol_status::not_ready;
    if (lifetime.live()) {
      const auto status=lifetime.capture_batch(nullptr,0,control_saved,0,cycle);
      if (status!=protocol_status::ok) return status;
    }
    active=false; ++finishes; return protocol_status::ok;
  }
};
}}
#endif
