#ifndef RTCORE_MEMORY_EFFECT_PROBE_H
#define RTCORE_MEMORY_EFFECT_PROBE_H
#include <array>
#include <cstdint>
#include <cstdio>
namespace rtcore { namespace memory_effect {
// M/V/O only. Functional backing reads do not issue modeled memory requests.
// This is not Cache forwarding, a payload array, or an architectural identity.
enum source : unsigned { GlobalBacking, SharedPrivate, Private139, SourceCount };
struct receipt {
  unsigned source=0,owner=0,request=0,operation=0,fragment=0;
  uint16_t field_mask=0;
  uint64_t address=0,cycle=0;
};
struct totals { uint64_t writes=0,selected=0,changed=0; };
class probe {
 public:
  std::array<totals,SourceCount> counts{};
  bool observe(const receipt &r,const uint8_t *before,const uint8_t *payload,
               const uint8_t *after,const uint8_t *selected,unsigned bytes,
               FILE *stream=nullptr) {
    if (r.source>=SourceCount || !bytes || bytes>64 || !before || !payload || !after || !selected) return false;
    unsigned used=0,changed=0;
    for (unsigned i=0;i<bytes;++i) {
      if (selected[i]>1 || after[i]!=(selected[i] ? payload[i] : before[i])) return false;
      used+=selected[i]; changed+=after[i]!=before[i];
    }
    if (!used) return false;
    auto &c=counts[r.source]; ++c.writes; c.selected+=used; c.changed+=changed;
    if (stream) {
      flockfile(stream);
      std::fprintf(stream,"GPGPU-Sim MEMORY_EFFECT_WRITE source=%u owner_hw_sid=%u request_identity=0x%08x operation_seq=%u fragment=%u field_mask=0x%04x address=0x%llx bytes=%u cycle=%llu",
          r.source,r.owner,r.request,r.operation,r.fragment,r.field_mask,(unsigned long long)r.address,bytes,(unsigned long long)r.cycle);
      const uint8_t *data[]={before,payload,after,selected};
      const char *names[]={"before","payload","after","selected"};
      for (unsigned part=0;part<4;++part) {
        std::fprintf(stream," %s=",names[part]);
        for (unsigned i=0;i<bytes;++i) std::fprintf(stream,"%02x",unsigned(data[part][i]));
      }
      std::fputc('\n',stream);
      funlockfile(stream);
    }
    return true;
  }
  void report(FILE *stream) const {
    for (unsigned s=0;s<SourceCount;++s) std::fprintf(stream,
        "GPGPU-Sim MEMORY_EFFECT_FINAL source=%u writes=%llu selected_bytes=%llu changed_bytes=%llu metadata_only=1\n",
        s,(unsigned long long)counts[s].writes,(unsigned long long)counts[s].selected,(unsigned long long)counts[s].changed);
  }
};
}}
#endif
