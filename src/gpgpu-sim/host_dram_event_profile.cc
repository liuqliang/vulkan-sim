#include "host_dram_event_profile.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

namespace host_dram_event_profile {
bool enabled() {
  static const bool value = [] {
    const char *v = getenv("VULKAN_SIM_HOST_DRAM_EVENT_PROFILE");
    return v && *v && strcmp(v, "0") && strcasecmp(v, "off") &&
           strcasecmp(v, "false") && strcasecmp(v, "no");
  }();
  return value;
}
static const char *path() {
  static const char *value = getenv("VULKAN_SIM_HOST_DRAM_EVENT_PROFILE_OUTPUT");
  return value && *value ? value : NULL;
}
static FILE *checked_open(const char *mode) {
  FILE *file = fopen(path(), mode);
  if (!file) {
    fprintf(stderr, "HOST_DRAM_EVENT_PROFILE output cannot open %s: %s\n",
            path(), strerror(errno));
    abort();
  }
  return file;
}
void initialize_output() {
  static bool initialized = false;
  if (!enabled() || initialized) return;
  if (path()) fclose(checked_open("w"));
  initialized = true;
}
FILE *open_output(FILE *fallback) {
  return path() ? checked_open("a") : fallback;
}
void close_output(FILE *output, FILE *fallback) {
  fflush(output);
  if (output != fallback) fclose(output);
}
}  // namespace host_dram_event_profile
