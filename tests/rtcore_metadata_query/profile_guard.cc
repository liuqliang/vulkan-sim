#include "rtcore_simulator_profile.h"
#include <cassert>
#include <cstdio>
#include <cstring>
int main(int argc,char**argv){
  assert(argc==3);bool requested=std::strcmp(argv[1],"requested")==0;
  bool valid=std::strcmp(argv[2],"valid")==0;
  assert(rtcore::simulator_profile::instance_metadata_memory_enabled()==requested);
  assert(rtcore::simulator_profile::production_configuration_valid()==valid);
  printf("METADATA_RUNTIME_GUARD_PASS requested=%u production_valid=%u\n",unsigned(requested),unsigned(valid));
}
