#include "rtcore_v05_execution_policy.h"
#include <cassert>
#include <cstdlib>
int main(int argc, char **argv) {
  namespace p = rtcore::v05::execution_policy;
  assert(argc == 4);
  assert(p::valid());
  assert(p::legacy_differential_audit() == (std::atoi(argv[1]) != 0));
  assert(p::functional_fast() == (std::atoi(argv[2]) != 0));
  assert(p::detailed_observation() == (std::atoi(argv[3]) != 0));
}
