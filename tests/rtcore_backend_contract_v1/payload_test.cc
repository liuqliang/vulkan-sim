#include "rtcore_backend_v1_payload.h"
#include <array>
#include <cassert>
#include <cstdio>
using namespace rtcore::backend_v1;
int main() {
  payload_register<std::array<unsigned char,139>, unsigned> reg;
  std::array<unsigned char,139> producer{};
  for (unsigned i=0;i<139;++i) producer[i]=i;
  assert(reg.capture(producer, 17, 0) == protocol_status::ok);
  producer.fill(0xff); // Producer can now release/reuse its own registers.
  assert(!reg.data(0) && reg.release(0) == protocol_status::not_ready);
  assert(!reg.can_capture(1));
  assert(reg.capture(producer,18,1) == protocol_status::backpressure);
  for (unsigned i=0;i<139;++i) assert(reg.data(10)->at(i)==i);
  assert(*reg.route()==17 && reg.release(10)==protocol_status::ok);
  assert(!reg.can_capture(10) && reg.can_capture(11));
  assert(reg.capture(producer,18,11)==protocol_status::ok);
  assert(reg.data(12)->at(50)==0xff && *reg.route()==18);
  assert(reg.release(12)==protocol_status::ok && reg.captures()==reg.releases());
  puts("backend payload PASS: actual 139-byte copy, blocked service, independent source reuse, one slot, next-cycle visibility/reuse");
}
