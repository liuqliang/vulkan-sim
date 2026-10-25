#include "rtcore_sm_launch_descriptor.h"
#include <array>
#include <cassert>
#include <cstddef>
#include <cstring>
int main() {
  using rtcore::sm_dispatch::launch_descriptor;
  static_assert(offsetof(launch_descriptor, hit_base) == 0, "hit base");
  static_assert(offsetof(launch_descriptor, hit_byte_stride) == 8, "hit stride");
  static_assert(offsetof(launch_descriptor, miss_base) == 16, "miss base");
  static_assert(offsetof(launch_descriptor, miss_byte_stride) == 24, "miss stride");
  // Independent wire fixture, including addresses and strides above 32 bits.
  const launch_descriptor input{0x0123456789abcdefULL, 0x100000020ULL,
                                0xfedcba9876543210ULL, 0x200000040ULL};
  const std::array<uint8_t, 32> expected{{
      0xef,0xcd,0xab,0x89,0x67,0x45,0x23,0x01,
      0x20,0,0,0,1,0,0,0,
      0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe,
      0x40,0,0,0,2,0,0,0}};
  std::array<uint8_t, 34> guarded{};
  guarded.front()=0x5a; guarded.back()=0xa5;
  rtcore::sm_dispatch::encode(input,guarded.data()+1);
  assert(guarded.front()==0x5a && guarded.back()==0xa5);
  assert(std::memcmp(guarded.data()+1,expected.data(),32)==0);
  using rtcore::sm_dispatch::full_launch_descriptor;
  static_assert(offsetof(full_launch_descriptor, callable_base)==32, "callable base");
  static_assert(offsetof(full_launch_descriptor, callable_byte_stride)==40, "callable stride");
  const full_launch_descriptor full{input,0x8070605040302010ULL,0x400000080ULL};
  std::array<uint8_t,50> full_guarded{};
  full_guarded.front()=0x36;full_guarded.back()=0x63;
  rtcore::sm_dispatch::encode(full,full_guarded.data()+1);
  const uint8_t tail[16]={0x10,0x20,0x30,0x40,0x50,0x60,0x70,0x80,
                          0x80,0,0,0,4,0,0,0};
  assert(full_guarded.front()==0x36 && full_guarded.back()==0x63);
  assert(std::memcmp(full_guarded.data()+1,expected.data(),32)==0);
  assert(std::memcmp(full_guarded.data()+33,tail,16)==0);
}
