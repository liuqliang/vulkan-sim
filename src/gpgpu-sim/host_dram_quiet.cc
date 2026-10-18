#include "host_dram_quiet.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

namespace host_dram_quiet {
mode selected_mode() {
  static const mode value = [] {
    const char *v = getenv("VULKAN_SIM_HOST_DRAM_QUIET_FASTPATH");
    if (!v || !*v || !strcmp(v, "0") || !strcasecmp(v, "off")) return off;
    if (!strcasecmp(v, "shadow")) return shadow;
    if (!strcmp(v, "1") || !strcasecmp(v, "on")) return on;
    fprintf(stderr, "HOST_DRAM_QUIET invalid mode: %s\n", v);
    abort();
  }();
  return value;
}
bool checked() {
  static const bool value = [] {
    const char *v = getenv("VULKAN_SIM_HOST_DRAM_QUIET_CHECK");
    if (!v || !*v || !strcmp(v, "0") || !strcasecmp(v, "off")) return false;
    if (!strcmp(v, "1") || !strcasecmp(v, "on")) return true;
    fprintf(stderr, "HOST_DRAM_QUIET invalid check mode: %s\n", v);
    abort();
  }();
  return value;
}
static const char *path() {
  static const char *value = getenv("VULKAN_SIM_HOST_DRAM_QUIET_OUTPUT");
  return value && *value ? value : NULL;
}
static FILE *checked_open(const char *mode) {
  FILE *file = fopen(path(), mode);
  if (!file) {
    fprintf(stderr, "HOST_DRAM_QUIET output cannot open %s: %s\n", path(), strerror(errno));
    abort();
  }
  return file;
}
void initialize_output() {
  static bool initialized = false;
  if (initialized || selected_mode() == off) return;
  if (path()) fclose(checked_open("w"));
  initialized = true;
}
FILE *open_output(FILE *fallback) { return path() ? checked_open("a") : fallback; }
void close_output(FILE *output, FILE *fallback) {
  const bool failed = fflush(output) != 0;
  const bool closed = output == fallback || fclose(output) == 0;
  if (failed || !closed) {
    fprintf(stderr, "HOST_DRAM_QUIET cannot finish report\n");
    abort();
  }
}
}  // namespace host_dram_quiet
