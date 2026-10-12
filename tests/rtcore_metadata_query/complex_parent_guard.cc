#include "rtcore_simulator_profile.h"
#include <cassert>
#include <cstdio>
#include <cstring>
int main(int argc,char **argv) {
  assert(argc==3);
  const bool requested=std::strcmp(argv[1],"requested")==0;
  const bool valid=std::strcmp(argv[2],"valid")==0;
  assert(rtcore::simulator_profile::complex_parent_memory_enabled()==requested);
  assert(rtcore::simulator_profile::production_configuration_valid()==valid);
  std::printf("COMPLEX_PARENT_GUARD_PASS requested=%u valid=%u\n",unsigned(requested),unsigned(valid));
}
