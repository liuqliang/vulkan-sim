#include "../../src/gpgpu-sim/host_dram_event_profile.h"

int main() {
  using namespace host_dram_event_profile;
  initialize_output();
  if (!enabled()) return 0;
  FILE *output = open_output(stdout);
  fprintf(output, "gate probe\n");
  close_output(output, stdout);
  // Repeated initialization must not erase the existing report.
  initialize_output();
}
