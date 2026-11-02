#ifndef RTCORE_BACKEND_V1_RETURN_BUS_H
#define RTCORE_BACKEND_V1_RETURN_BUS_H
#include <array>
#include <cstdint>
#include <cstring>
namespace rtcore { namespace backend_v1 {
// H: four lanes, data256 + route18 + mask32 + tag7 + valid1 per lane.
// Descriptor/pointer are model references to original collectors (M/V); cycle
// is M. Neither C++ sizeof(Packet) nor its identity fields are hardware cost.
template<class Descriptor> class return_bus {
 public:
  struct packet {
    Descriptor descriptor{};
    std::array<uint8_t,32> bytes{};
    uint64_t captured_cycle=0;
    bool valid=false;
  };
  bool capture(const Descriptor &descriptor, const uint8_t *bytes,
               unsigned size, uint64_t cycle) {
    if (!bytes || size!=32) return false;
    for (auto &p:lanes_) if (!p.valid) {
      p.descriptor=descriptor;std::memcpy(p.bytes.data(),bytes,32);
      p.captured_cycle=cycle;p.valid=true;return true;
    }
    return false;
  }
  template<class Land> unsigned advance(uint64_t cycle,Land land) {
    unsigned count=0;
    for(auto &p:lanes_) if(p.valid && cycle>p.captured_cycle) {
      land(p.descriptor,p.bytes.data(),cycle);p.valid=false;++count;
    }
    return count;
  }
  unsigned active() const {unsigned n=0;for(const auto &p:lanes_)n+=p.valid;return n;}
 private:
  std::array<packet,4> lanes_{};
};
}}
#endif
